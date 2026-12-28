import json

import numpy as np
import pandas as pd
import pytest

from cbuae_conformity.access_graph import BASELINES, GROUPS, cases_from_scores, load_snapshots, peer_shares


@pytest.fixture(scope="module")
def snaps(ws, cfg):
    return load_snapshots(ws.rule_inputs, cfg)


def test_candidates_are_the_entitlements_that_need_judgement(snaps):
    s = snaps[-1]
    kind = dict(zip(s.identities.identity, s.identities.kind))
    assert not s.candidates.in_baseline.any() and not s.candidates.conflict.any()
    assert set(s.candidates.identity.map(kind)) <= {"human"}


def test_peer_shares_leave_the_person_out(snaps):
    s = snaps[-1]
    ents = {e: n for n, e in enumerate(sorted(s.holds.entitlement.unique()))}
    held = s.matrix(s.holds, "entitlement", ents)
    share, size = peer_shares(s, held)
    role = s.identities.role.to_numpy()
    n = int(np.flatnonzero(s.identities.kind == "human")[0])
    others = [k for k in range(len(role)) if role[k] == role[n] and k != n]
    assert size[n, GROUPS.index("role")] == len(others)
    assert np.allclose(share[n, :, GROUPS.index("role")], held[others].mean(0) if others else 0)


def test_baseline_scores_in_range(snaps):
    for fn in BASELINES.values():
        v = fn(snaps[-1])
        assert ((v >= 0) & (v <= 1)).all()


def test_case_scope_matches_answer_key(snaps, key):
    s = snaps[-1]
    det = pd.DataFrame(cases_from_scores(s, np.zeros(len(s.candidates)), 0.5, "x"))
    assert set(det.entity) == set(key[(key.criterion == "AC-06") & (key.period == s.period)].entity)


def test_gnn_does_not_see_the_entitlement_it_judges(snaps, cfg):
    """The judged edge and the holder's own use of the asset are hidden: use shows that the entitlement is held."""
    gnn = pytest.importorskip("cbuae_conformity.gnn")
    s = snaps[-1]
    t = gnn.Tensors(s, gnn.Vocab(cfg))
    n = int(np.flatnonzero(s.holds.used_recently & ~s.holds.in_baseline)[0])
    hide = np.zeros(len(s.holds), bool)
    hide[n] = True
    (i, e), g = t.hold[:, n], t.without(hide)
    a = t.asset_of[e]
    for key, dst in ((("identity", "holds", "entitlement"), e), (("identity", "used", "asset"), a)):
        assert (i, dst) in set(map(tuple, t.graph[key].edge_index.T.tolist()))
        assert (i, dst) not in set(map(tuple, g[key].edge_index.T.tolist()))
        rev = (key[2], f"rev_{key[1]}", key[0])
        assert (dst, i) not in set(map(tuple, g[rev].edge_index.T.tolist()))


def test_gnn_same_seed_same_scores(snaps, cfg):
    """Regression test for reproducibility: one seed must give identical scores when training is repeated, and the
    seed must matter. If this fails, results in data/step4/ cannot be reproduced even on the same machine."""
    gnn = pytest.importorskip("cbuae_conformity.gnn")
    a, b, c = (gnn.anomaly(gnn.train(snaps[:3], cfg, epochs=2, seed=sd), snaps[-1]) for sd in (0, 0, 1))
    assert len(a) == len(snaps[-1].candidates) and np.isfinite(a).all()
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert gnn.fingerprint(snaps[:3]) == gnn.fingerprint(snaps[:3]) != gnn.fingerprint(snaps[:2])


def test_saved_models_give_the_recorded_scores(ws, cfg, snaps, need):
    """The scores the engine uses can be recomputed from the five saved networks."""
    gnn = pytest.importorskip("cbuae_conformity.gnn")
    d = pd.read_csv(need(4, "ac06_entitlement_scores.csv"))
    gnn.deterministic()
    models = [gnn.load(p, cfg) for p in sorted(ws.step(4).glob("gnn_seed*.pt"))]
    s = snaps[-1]
    again = np.mean([gnn.anomaly(m, s) for m in models], axis=0)
    assert len(models) == 5 and np.allclose(again, d[d.period == s.period].score, atol=1e-5)


def test_determinations_follow_from_scores_and_threshold(snaps, need):
    threshold = json.loads(need(4, "summary.json").read_text(encoding="utf-8"))["threshold"]
    d, det = (pd.read_csv(need(4, f)) for f in ("ac06_entitlement_scores.csv", "ac06_determinations.csv"))
    s = snaps[-1]
    again = pd.DataFrame(cases_from_scores(s, d[d.period == s.period].score.to_numpy(), threshold, "GNN"))
    m = again.merge(det, on=["criterion", "entity", "period"], suffixes=("", "_file"))
    assert len(m) == len(again) and (m.determination == m.determination_file).all()


def test_amazon_eval_on_kaggle_format(tmp_path):
    pytest.importorskip("torch_geometric")
    from cbuae_conformity import amazon_eval
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(600):  # small file in the Kaggle column layout: approvals follow role family, denials do not
        fam = int(rng.integers(5))
        approved = rng.random() < 0.85
        res = fam * 10 + int(rng.integers(3)) if approved else int(rng.integers(50))
        rows.append({"ACTION": int(approved), "RESOURCE": res, "MGR_ID": fam * 100 + int(rng.integers(4)),
                     "ROLE_ROLLUP_1": 1, "ROLE_ROLLUP_2": fam, "ROLE_DEPTNAME": fam, "ROLE_TITLE": int(rng.integers(3)),
                     "ROLE_FAMILY_DESC": fam, "ROLE_FAMILY": fam, "ROLE_CODE": fam * 10 + int(rng.integers(2))})
    p = tmp_path / "train.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    out = amazon_eval.run(p, folds=3, epochs=3, workers=3)
    assert out.roc_auc.between(0, 1).all() and out.method.str.contains("GNN").any() and len(out) >= 6
