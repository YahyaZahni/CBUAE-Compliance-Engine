"""Step 8, explanations: why did a model call an entitlement unjustified (AC-06) or a flow cleartext (NW-05)?

  traffic classifier   TreeSHAP. The score margin between the application the flow looks like and the encrypted one it comes
                       closest to is split exactly into one contribution per traffic feature.
  access graph model   (1) the shares of the holder's role, function and project peers who hold and use the entitlement, and
                       what the score would be if each group looked as it does for a justified entitlement;
                       (2) the connections of the graph that the score depends on, for the five trained models together,
                       because the engine uses their mean.

An explanation can look convincing and still not describe the model, so both kinds are tested by deletion: take away what
the explanation calls important and see whether the score moves more than when something else is taken away.

Two ways to find the important connections were compared on the validation weeks: GNNExplainer (Ying et al., 2019), which
learns a mask over the edges, and the gradient of the score with respect to each edge, one backward pass. GNNExplainer
leaves an edge it masks in the denominator of the mean over the neighbours, so its mask is not the same thing as deleting
the edge; the gradient found connections that matter more on both institutions. Findings therefore use the gradient, and
name a connection only if deleting it really changes the score (MIN_EFFECT).
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import gnn
from .access_graph import GROUPS, load_snapshots, peer_shares
from .config import load_config
from .flow_model import ENCRYPTED, FlowClassifier, classifiable, evidence_flows, features

WORDS = {"in": "from the client", "out": "from the server"}
MIN_EFFECT = 0.1                  # log-odds: a connection with less effect than this is not named in a finding


# ------------------------------------------------------------------ traffic classifier
def feature_name(c):
    """Readable name of a column of flow_model.features()."""
    side, _, rest = c.partition("_")
    names = {"pkts": "packets", "bytes": "bytes", "mean_size": "average packet size", "iat_avg": "average gap between packets",
             "iat_max": "longest gap between packets", "iat_min": "shortest gap between packets", "iat_cv": "regularity of the gaps between packets",
             "duration_share": "share of the time with packets"}
    if side in WORDS and rest in names:
        return f"{names[rest]} {WORDS[side]}"
    if side == "share":
        return f"share of packets with {rest.split('_')[0]} to {rest.split('_')[2]} bytes" if "_to_" in rest else f"share of packets: {rest}"
    return {"bytes_out_per_in": "bytes sent back per byte received", "pkts_out_per_in": "packets sent back per packet received",
            "longest_pkt": "largest packet", "shortest_pkt": "smallest packet", "duration": "duration (ms)"}.get(c, c)


def shap(model: FlowClassifier, flows):
    """Contribution of every feature to margin(most likely cleartext application) - margin(closest encrypted one). Returns
    (contributions flows x features, constant, cleartext application, encrypted application)."""
    c = model.margins(flows, contributions=True)                          # flows x classes x (features + constant)
    m, names = c.sum(2), np.array(model.classes)
    clear = np.array([a not in ENCRYPTED for a in names])
    a, b = np.where(clear, m, -np.inf).argmax(1), np.where(clear, -np.inf, m).argmax(1)
    d = c[np.arange(len(m)), a] - c[np.arange(len(m)), b]
    return d[:, :-1], d[:, -1], names[a], names[b]


def flow_explanations(ws, flagged, top=4):
    """The strongest reasons for each flagged flow, as text with the value and what encrypted flows usually show."""
    if not len(flagged):
        return {}
    model, f = FlowClassifier.load(ws.step(5)), evidence_flows(ws.evidence / "ocsf" / "4001_network_activity.jsonl.gz")
    x = f[f.uid.isin(set(flagged.uid))].reset_index(drop=True)
    enc = f[classifiable(f)].sample(min(5000, int(classifiable(f).sum())), random_state=0)
    usual = features(enc[model.score(enc) < 0])[model.columns].median()
    phi, _, a, b = shap(model, x)
    v, out = features(x)[model.columns], {}
    for n, uid in enumerate(x.uid):
        best = np.argsort(-phi[n])[:top]
        out[uid] = {"looks_like": a[n], "rather_than": b[n], "reasons": [
            {"feature": feature_name(model.columns[k]), "value": round(float(v.iloc[n, k]), 2), "usual_for_encrypted": round(float(usual.iloc[k]), 2),
             "contribution": round(float(phi[n, k]), 2)} for k in best if phi[n, k] > 0]}
    return out


def flow_faithfulness(ws, n=300, draws=20, seed=0):
    """Deletion test for TreeSHAP on evidence flows that the classifier finds more likely cleartext than encrypted, whatever
    their port. "Deleting" a feature means giving it the value it has in a random encrypted flow (mean over `draws` flows). A
    faithful explanation makes the score fall faster than the same number of features in random order, or in the order of
    their overall importance."""
    rng, model = np.random.default_rng(seed), FlowClassifier.load(ws.step(5))
    f = evidence_flows(ws.evidence / "ocsf" / "4001_network_activity.jsonl.gz")
    f = f[classifiable(f)].reset_index(drop=True)
    s = model.score(f)
    pick = rng.permutation(np.flatnonzero(s > 0))[:n]
    t, back = f.iloc[pick].reset_index(drop=True), f.iloc[rng.permutation(np.flatnonzero(s < 0))[:draws]]
    phi, const, a, b = shap(model, t)
    m = model.margins(t)
    names = list(model.classes)
    exact = np.abs(phi.sum(1) + const - (m[np.arange(len(t)), [names.index(x) for x in a]] - m[np.arange(len(t)), [names.index(x) for x in b]])).max()
    gain = model.booster.get_score(importance_type="total_gain")
    k_all = phi.shape[1]
    orders = {"TreeSHAP, most important first": np.argsort(-phi, 1), "TreeSHAP, least important first": np.argsort(phi, 1),
              "overall importance of the model": np.tile(np.argsort([-gain.get(c, 0) for c in model.columns]), (len(t), 1)),
              "random order": np.argsort(rng.random(phi.shape), 1)}
    x, xb, rows = features(t)[model.columns].to_numpy(), features(back)[model.columns].to_numpy(), []
    for name, order in orders.items():
        rank = np.argsort(order, 1)
        for k in (0, 1, 2, 3, 5, 8, 12, 20, k_all):
            y = np.where((rank < k)[:, None, :], xb[None], x[:, None, :]).reshape(-1, k_all)     # flows x draws, k features replaced
            sc = _score_matrix(model, y).reshape(len(t), len(xb)).mean(1)
            rows.append({"order": name, "features_replaced": k, "mean_score": sc.mean(), "still_cleartext": float((sc > 0).mean())})
    d = pd.DataFrame(rows)
    d.attrs.update(flows=len(t), largest_additivity_error=float(exact))
    return d


def _score_matrix(model, x):
    import xgboost as xgb

    from .flow_model import cleartext_log_odds
    m = model.booster.predict(xgb.DMatrix(pd.DataFrame(x, columns=model.columns)), output_margin=True, iteration_range=(0, model.booster.best_iteration + 1))
    return cleartext_log_odds(m, model.classes)


def model_threshold(ws, step):
    """The score from which the engine reports a case: Step 4 (access graph model) or Step 5 (traffic classifier)."""
    s = json.loads((ws.step(step) / "summary.json").read_text(encoding="utf-8"))
    return s["threshold_log_odds" if step == 5 else "threshold"]


# ------------------------------------------------------------------ access graph model
class Ensemble(nn.Module):
    """The trained GNNs as one function of the edges: the engine's score that an entitlement is not justified."""

    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x, edges, g=None, i=None, e=None, pair=None):
        edges = {t: edges.get(t, g[t].edge_index[:, :0]) for t in g.edge_types}      # GNNExplainer accepts no empty relation
        return -torch.stack([m.score(m.encode(g, edges), i, e, pair) for m in self.models]).mean(0)


class AccessExplainer:
    """Explains entitlements of one period. Every fact of the graph (one connection) has a forward and a reverse edge for
    message passing; the two are one fact here and are deleted together."""

    def __init__(self, ws, cfg, snap, scores, threshold):
        from torch_geometric.explain import Explainer, GNNExplainer, ModelConfig
        gnn.deterministic()
        self.models = [gnn.load(p, cfg) for p in sorted(ws.step(4).glob("gnn_seed*.pt"))]
        self.voc, self.s = self.models[0].voc, snap
        self.t = gnn.Tensors(snap, self.voc)
        self.net = Ensemble(self.models).eval()
        rows, folds = gnn.folds_of(snap)
        self.at = {k: n for n, k in enumerate(zip(snap.candidates.identity, snap.candidates.entitlement))}
        self.rows, self.folds = rows, folds
        self.explainer = Explainer(model=self.net, algorithm=GNNExplainer(epochs=60, lr=0.05), explanation_type="model", node_mask_type=None,
                                   edge_mask_type="object", model_config=ModelConfig(mode="regression", task_level="edge", return_type="raw"))
        ok = rows[np.asarray(scores) < threshold]                          # how the peers of justified entitlements look
        self.usual = self.t.pair[self.t.hold[0, ok], self.t.hold[1, ok]].mean(0) if len(ok) else torch.zeros(len(gnn.FEATURES))
        inverse = {k: {n: name for name, n in d.items()} for k, d in
                   (("role", self.voc.role), ("function", self.voc.function), ("entitlement", self.voc.ent), ("asset", self.voc.asset))}
        teams = dict(enumerate(sorted(set(snap.identities.project) - {""})))
        self.name = {**inverse, "identity": dict(enumerate(snap.identities.identity)), "project": teams}

    def _case(self, identity, ent):
        """The graph as the engine saw it when it scored this entitlement, cut down to the edges the score can depend on."""
        n = self.at[(identity, ent)]
        hide = np.zeros(len(self.s.holds), bool)
        hide[self.rows[self.folds == self.folds[n]]] = True
        g, i, e = self.t.without(hide), *torch.as_tensor(self.t.hold[:, [self.rows[n]]])
        r, f, p = (int(v) for v in g["identity"].groups[i[0]])
        need = {t: np.zeros(g[t].num_nodes, bool) for t in g.node_types}
        need["role"][r] = need["function"][f] = need["entitlement"][e] = True
        if p >= 0:
            need["project"][p] = True
        keep = {t: np.zeros(g[t].edge_index.shape[1], bool) for t in g.edge_types}
        for _ in self.models[0].convs:                                     # as many hops back as the model has layers
            wider = {t: v.copy() for t, v in need.items()}
            for t in g.edge_types:
                src, dst = g[t].edge_index.numpy()
                keep[t] |= need[t[2]][dst]
                wider[t[0]][src[need[t[2]][dst]]] = True
            need = wider
        edges = {t: g[t].edge_index[:, torch.as_tensor(keep[t])] for t in g.edge_types}
        return g, edges, i, e, self.t.pair[i, e]

    @torch.no_grad()
    def _score(self, case, edges=None, pair=None):
        g, own, i, e, own_pair = case
        return float(self.net(None, own if edges is None else edges, g, i, e, own_pair if pair is None else pair))

    @staticmethod
    def _facts(edges, value=None):
        """{(relation, source, destination): importance} over the forward relations; value: one number per edge."""
        out = {}
        for t, ei in edges.items():
            rev = t[1].startswith("rev_")
            for n, (a, b) in enumerate(ei.T.tolist()):
                key = (t[1][4:], b, a) if rev else (t[1], a, b)
                out[key] = max(out.get(key, 0.0), 0.0 if value is None else float(value[t][n]))
        return out

    @staticmethod
    def _delete(edges, facts):
        out = {}
        for t, ei in edges.items():
            rev = t[1].startswith("rev_")
            drop = [((t[1][4:], b, a) if rev else (t[1], a, b)) in facts for a, b in ei.T.tolist()]
            out[t] = ei[:, ~torch.tensor(drop, dtype=torch.bool)]
        return out

    def importance(self, case, method="gradient"):
        """How much the score depends on every fact, for one entitlement."""
        from torch_geometric.explain.algorithm.utils import clear_masks, set_hetero_masks
        g, edges, i, e, pair = case
        some = {t: v for t, v in edges.items() if v.shape[1]}
        if method == "GNNExplainer":
            torch.manual_seed(0)
            x = {t: torch.zeros(g[t].num_nodes, 1) for t in g.node_types}  # the models take their node vectors from g
            return self._facts(some, self.explainer(x, some, g=g, i=i, e=e, pair=pair).edge_mask_dict)
        weight = {t: nn.Parameter(torch.ones(v.shape[1])) for t, v in some.items()}
        set_hetero_masks(self.net, weight, some, apply_sigmoid=False)
        self.net(None, some, g, i, e, pair).sum().backward()
        clear_masks(self.net)
        return self._facts(some, {t: torch.zeros_like(w) if w.grad is None else w.grad.abs() for t, w in weight.items()})

    def _text(self, fact):
        rel, a, b = fact
        kinds = {"has_role": ("identity", "role"), "in_function": ("role", "function"), "on_project": ("identity", "project"),
                 "holds": ("identity", "entitlement"), "used": ("identity", "asset"), "on": ("entitlement", "asset")}[rel]
        words = {"has_role": "has role", "in_function": "belongs to", "on_project": "works on", "holds": "holds", "used": "used", "on": "gives access to"}
        return f"{self.name[kinds[0]].get(a, '?')} {words[rel]} {self.name[kinds[1]].get(b, '?')}"

    def explain(self, identity, ent, top=3):
        """score: the engine's log-odds that the entitlement is not justified. score_if_usual: the same if this peer group held
        and used the entitlement as much as is usual for a justified one. score_without: the same without this connection."""
        case = self._case(identity, ent)
        full, pair = self._score(case), case[4]
        n = self.s.index[identity]
        share, size = peer_shares(self.s, self.t.held)
        using, _ = peer_shares(self.s, self.t.held & self.t.used[:, self.t.asset_of])
        col, peers = self.voc.ent[ent], []
        for k, group in enumerate(GROUPS):
            if size[n, k]:
                usual = pair.clone()
                usual[0, [k, k + 3, k + 6]] = self.usual[[k, k + 3, k + 6]]
                peers.append({"group": group, "name": getattr(self.s.identities, group)[n], "colleagues": int(size[n, k]),
                              "hold_it": round(float(share[n, col, k] * size[n, k])), "use_it": round(float(using[n, col, k] * size[n, k])),
                              "score_if_usual": round(self._score(case, pair=usual), 2)})
        best = sorted(self.importance(case).items(), key=lambda x: (-x[1], x[0]))[:3 * top]
        without = [(f, self._score(case, self._delete(case[1], {f}))) for f, _ in best]
        named = sorted((x for x in without if abs(x[1] - full) >= MIN_EFFECT), key=lambda x: -abs(x[1] - full))[:top]
        return {"score": round(full, 2), "peers": peers,
                "score_if_all_peers_usual": round(self._score(case, pair=self.usual[None]), 2),
                "connections": [{"fact": self._text(f), "score_without": round(v, 2)} for f, v in named]}

    def deletion(self, identity, ent, sizes=(1, 5, 10, 20), repeats=5, seed=0):
        """Change of the score when the k most important facts are deleted, by either method or at random among the facts the
        score can depend on; and, for comparison, when the peer shares become those of a justified entitlement."""
        case, rng = self._case(identity, ent), np.random.default_rng(seed)
        full, rows = self._score(case), []

        def change(facts):
            return abs(self._score(case, self._delete(case[1], facts)) - full)
        for method in ("gradient", "GNNExplainer"):
            imp = self.importance(case, method)
            order = sorted(imp, key=lambda f: (-imp[f], f))
            rows += [{"deleted": method, "facts": k, "change": change(set(order[:k]))} for k in sizes]
        rows += [{"deleted": "random", "facts": k, "change": float(np.mean([change({order[j] for j in rng.permutation(len(order))[:k]}) for _ in range(repeats)]))}
                 for k in sizes]
        rows += [{"deleted": "every connection", "facts": len(order), "change": change(set(order))},
                 {"deleted": "peer shares", "facts": 0, "change": abs(self._score(case, pair=self.usual[None]) - full)}]
        return [{"identity": identity, "entitlement": ent, "score": full, **r} for r in rows]


def _in_period(job):
    """Worker: explain or test the entitlements of one period."""
    ws, period, pairs, what = job
    cfg = load_config(ws.name)
    snap = next(s for s in load_snapshots(ws.rule_inputs, cfg) if s.period == period)
    sc = pd.read_csv(ws.step(4) / "ac06_entitlement_scores.csv")
    x = AccessExplainer(ws, cfg, snap, sc.score[sc.period == period], model_threshold(ws, 4))
    if what == "explain":
        return [((i, e, period), x.explain(i, e)) for i, e in pairs]
    return [r for i, e in pairs for r in x.deletion(i, e)]


def entitlement_explanations(ws, wanted, workers=8):
    """wanted: (identity, entitlement, period) triples. Returns their explanations."""
    jobs = _split(ws, wanted, "explain", workers)
    with ProcessPoolExecutor(workers) as ex:
        return dict(r for part in ex.map(_in_period, jobs) for r in part)


def entitlement_faithfulness(ws, n=60, workers=8, seed=0):
    """Deletion test for the graph explanations on entitlements the engine flagged in the test weeks, one week of each."""
    P = pd.read_csv(ws.evidence / "periods.csv").set_index("period")
    d = pd.read_csv(ws.step(4) / "ac06_entitlement_scores.csv")
    d = d[(d.score >= model_threshold(ws, 4)) & d.period.map(P.split).eq("test")].sample(frac=1, random_state=seed)
    d = d.drop_duplicates(["identity", "entitlement"]).head(n)
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for part in ex.map(_in_period, _split(ws, list(zip(d.identity, d.entitlement, d.period)), "test", workers)) for r in part]
    return pd.DataFrame(rows)


def _split(ws, wanted, what, workers):
    """Jobs of similar size: the pairs of one period, in parts."""
    by, size = {}, max(1, len(wanted) // (2 * workers) + 1)
    for i, e, p in wanted:
        by.setdefault(p, []).append((i, e))
    return [(ws, p, pairs[k:k + size], what) for p, pairs in sorted(by.items()) for k in range(0, len(pairs), size)]
