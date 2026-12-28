"""Step 4 command line: access conformity where a rule cannot decide (AC-06, least privilege; RQ2).

  python -m cbuae_conformity.step4 [--data public]

Protocol (time-based, Arp et al. 2022; Pendlebury et al. 2019):
  train weeks       the GNN learns by self-supervised link prediction (no AC-06 labels)
  validation weeks  when to stop training (self-supervised loss), and one decision threshold per method (best F1)
  test weeks        scored once: precision, recall, F1, MCC per case, PR-AUC over entitlements, McNemar's test
Compared: three peer-group baselines, the GNN (five seeds, and the mean of the five, which the engine uses), and the GNN
without the graph and without the peer shares. A nonconformity usually lasts for weeks, so many test cases began in the
validation weeks; `new_cases_found` counts only entities whose first nonconforming week is a test week.

summary.json records the environment and a fingerprint of the graphs the model was given: compare the GNN figures of two
runs only after checking that both match.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .access_graph import BASELINES, cases_from_scores, load_snapshots
from .config import add_data_option, load_config, workspace
from .metrics import CASE, best_threshold, f1_interval, mcnemar, score_cases
from .truth import unjustified_since

SEEDS = (0, 1, 2, 3, 4)
VARIANTS = {"GNN": ("graph", "peers"), "GNN without peer shares": ("graph",), "peer shares without graph": ("peers",)}


def edge_truth(snaps, ends, injections):
    """For every candidate entitlement of every snapshot: is it unjustified at the end of that period?"""
    since = unjustified_since(injections)
    return [np.array([since.get(k, pd.Timestamp.max) <= ends[s.period] for k in zip(s.candidates.identity, s.candidates.entitlement)], bool)
            for s in snaps]


def _fit(job):
    """Train one model and score the candidates of every period (runs in its own process)."""
    from . import gnn
    name, seed, data, epochs = job
    ws, cfg = workspace(data), load_config(data)
    snaps = load_snapshots(ws.rule_inputs, cfg)
    split = pd.read_csv(ws.evidence / "periods.csv").set_index("period").split
    by = {sp: [s for s in snaps if split[s.period] == sp] for sp in ("train", "validation")}
    model = gnn.train(by["train"], cfg, validation=by["validation"], epochs=epochs, seed=seed, use=VARIANTS[name])
    if name == "GNN":
        gnn.save(model, ws.step(4) / f"gnn_seed{seed}.pt")
    return name, seed, [gnn.anomaly(model, s) for s in snaps], {"epochs": model.epochs, "loss": round(model.validation_loss, 4)}


def run(ws, seeds=SEEDS, epochs=60):
    from . import gnn  # torch is only needed here
    cfg, out = load_config(ws.name), ws.step(4)
    out.mkdir(parents=True, exist_ok=True)
    snaps = load_snapshots(ws.rule_inputs, cfg)
    P = pd.read_csv(ws.evidence / "periods.csv", parse_dates=["end"]).set_index("period")
    inj = pd.read_csv(ws.evidence / "truth" / "injections.csv", parse_dates=["time"])
    key_all = pd.read_csv(ws.evidence / "truth" / "answer_key_technical.csv")
    key = key_all.loc[key_all.criterion == "AC-06", CASE + ["truth"]]
    k_val, k_test = (key[key.period.isin(P.index[P.split == s])] for s in ("validation", "test"))
    bad = key[key.truth == "nonconforming"].groupby("entity").period.min()
    new = k_test[k_test.entity.isin(bad.index[bad.isin(k_test.period)])]
    truth = edge_truth(snaps, P.end, inj)
    is_test = [P.split[s.period] == "test" for s in snaps]
    y_test = np.concatenate([t for t, x in zip(truth, is_test) if x])

    with ProcessPoolExecutor(min(len(seeds) * len(VARIANTS), max(1, (os.cpu_count() or 2) - 4))) as ex:
        fits = list(ex.map(_fit, [(n, s, ws.name, epochs) for n in VARIANTS for s in seeds]))
    scores = {(n, None): [fn(s) for s in snaps] for n, fn in BASELINES.items()}
    scores |= {(n, seed): sc for n, seed, sc, _ in fits}
    for n in VARIANTS:                       # the mean log-odds of the seeds: less dependent on one training run
        scores[(n, "mean of seeds")] = [np.mean(x, axis=0) for x in zip(*[sc for m, _, sc, _ in fits if m == n])]

    rows, dets = [], {}
    for (name, seed), sc in scores.items():
        case = pd.DataFrame([c for s, v in zip(snaps, sc) for c in cases_from_scores(s, v, np.inf, name)])
        v = k_val.merge(case, on=CASE, how="left")
        th = best_threshold(v.score.fillna(-np.inf), v.truth.eq("nonconforming"), already=v.determination.eq("nonconforming"))
        det = pd.DataFrame([c for s, x in zip(snaps, sc) for c in cases_from_scores(s, x, th, name)])
        dets[(name, seed)] = det
        lo, hi = f1_interval(det, k_test)
        rows.append({"method": name, "seed": seed, "threshold": th, **score_cases(det, k_test), "f1_low": lo, "f1_high": hi,
                     "edge_pr_auc": average_precision_score(y_test, np.concatenate([x for x, t in zip(sc, is_test) if t])),
                     "f1_validation": score_cases(det, k_val)["f1"],
                     "new_cases": int(new.truth.eq("nonconforming").sum()), "new_cases_found": score_cases(det, new)["tp"]})
    res = pd.DataFrame(rows)
    res.to_csv(out / "ac06_metrics_by_run.csv", index=False)
    engine = dets[("GNN", "mean of seeds")]
    engine.to_csv(out / "ac06_determinations.csv", index=False)
    pd.concat([s.candidates[["identity", "entitlement", "used_recently"]].assign(period=s.period, score=v, unjustified_truth=t)
               for s, v, t in zip(snaps, scores[("GNN", "mean of seeds")], truth)]).to_csv(out / "ac06_entitlement_scores.csv", index=False)
    tests = [{"comparison": f"GNN (seed {s}) vs {b}", **mcnemar(dets[("GNN", s)], dets[k], k_test)}
             for s in ("mean of seeds", *seeds) for b, k in [*((b, (b, None)) for b in BASELINES),
                                                            ("peer shares without graph", ("peer shares without graph", "mean of seeds"))]]
    pd.DataFrame(tests).to_csv(out / "ac06_mcnemar.csv", index=False)

    # the whole access checker on the test weeks: Rego rules for the clear-cut criteria, rule + GNN for AC-06
    ref = pd.read_csv(ws.reference)
    combined = pd.concat([ref[ref.criterion.str.startswith("AC")], engine], ignore_index=True)
    k = key_all[key_all.criterion.str.startswith("AC") & key_all.split.eq("test")]
    per = pd.DataFrame([{"criterion": c, "checker": "rule + GNN" if c == "AC-06" else "rule", **score_cases(combined, g)}
                        for c, g in k.groupby("criterion")])
    per.to_csv(out / "access_checker_test_by_criterion.csv", index=False)
    info = {f"{n}, seed {s}": i for n, s, _, i in fits}
    (out / "summary.json").write_text(json.dumps({
        "seeds": list(seeds), "max_epochs": epochs, "training": info, "weeks": P.split.value_counts().to_dict(),
        "threshold": float(res[(res.method == "GNN") & (res.seed == "mean of seeds")].threshold.iloc[0]),
        "test_entitlement_weeks": len(y_test), "test_unjustified": int(y_test.sum()),
        "input_fingerprint": gnn.fingerprint(snaps), "environment": gnn.environment()}, indent=2), encoding="utf-8")
    return res, pd.DataFrame(tests), per


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_data_option(ap)
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    res, tests, per = run(workspace(a.data), epochs=a.epochs)
    cols = ["precision", "recall", "f1", "mcc", "edge_pr_auc", "f1_validation", "new_cases_found"]
    one = res[~res.seed.isin(SEEDS)].set_index("method")
    seeds = res[res.seed.isin(SEEDS)].groupby("method", sort=False)[cols].agg(["mean", "std"]).round(3)
    print("One row per method (learned models: mean of the seeds' scores)\n", one[cols + ["new_cases", "f1_low", "f1_high"]].round(3).to_string())
    print("\nSingle training runs, mean and standard deviation over the seeds\n", seeds.to_string())
    print("\n", tests[tests.comparison.str.contains("mean")].round(4).to_string(index=False))
    print("\n", per.round(3).to_string(index=False))
