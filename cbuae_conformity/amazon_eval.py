"""Real-data test of the least-privilege method (RQ2) on the Amazon Employee Access data.

Why: in both institutions, which access is appropriate is defined by the simulator, so a peer-group heuristic is close to
the definition itself. The Amazon data holds real decisions made by people: each row is a request by an employee (role
attributes, manager) for a resource, approved (ACTION=1) or denied (ACTION=0).

Two questions are kept apart:
  without past denials   the Step 4 setting. Peer shares and the GNN learn from approved access only; denied requests are
                         the positives at test time. No label is used for training.
  with past denials      what the same data can give once an institution keeps its rejected requests: the GNN trained on the
                         labels, and gradient-boosted trees on target-encoded attributes, a standard tabular method.

Data: Kaggle "Amazon.com - Employee Access Challenge" train.csv (also on OpenML as dataset 4135; prepare_public.py
downloads that copy), columns ACTION, RESOURCE and the attributes in ATTRS. Rows carry no timestamp, so the protocol is
stratified 5-fold cross-validation over requests; held-out requests are removed from the graph before scoring.

  python -m cbuae_conformity.amazon_eval [path/to/train.csv]
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv

from .config import ROOT, workspace

ATTRS = ["MGR_ID", "ROLE_ROLLUP_1", "ROLE_ROLLUP_2", "ROLE_DEPTNAME", "ROLE_TITLE", "ROLE_FAMILY_DESC", "ROLE_FAMILY", "ROLE_CODE"]
PEERS = ["MGR_ID", "ROLE_DEPTNAME", "ROLE_TITLE", "ROLE_FAMILY"]           # peer groups of the single-group baselines


def load(path):
    df = pd.read_csv(path)
    missing = {"ACTION", "RESOURCE", *ATTRS} - set(df.columns)
    if missing:
        raise ValueError(f"missing columns {missing}")
    df["profile"] = df[ATTRS].astype(str).agg("|".join, axis=1)            # an employee profile = role attributes + manager
    return df


class PeerShares:
    """For a request (person, resource): the share of the approved requests of the person's peers, per attribute, that
    were for the same resource. `own`: the request itself is among the approved ones and is not counted."""

    def __init__(self, approved, columns=ATTRS):
        self.columns = columns
        self.total = {a: approved.groupby(a).size() for a in columns}
        self.hits = {a: approved.groupby([a, "RESOURCE"]).size() for a in columns}

    def __call__(self, x, own=False):
        out = np.zeros((len(x), len(self.columns)), np.float32)
        for k, a in enumerate(self.columns):
            hit = self.hits[a].reindex(pd.MultiIndex.from_arrays([x[a], x.RESOURCE]), fill_value=0).to_numpy() - own
            out[:, k] = hit / np.maximum(self.total[a].reindex(x[a], fill_value=0).to_numpy() - own, 1)
        return out


# ------------------------------------------------------------------ GNN
def _codes(values, known):
    """Position in the sorted array `known` + 1; 0 = never seen in training."""
    i = np.clip(np.searchsorted(known, values), 0, len(known) - 1)
    return torch.as_tensor(np.where(known[i] == values, i + 1, 0), dtype=torch.long)


class Graph:
    """Employee profiles linked to their attribute values and, through approved requests, to resources."""

    def __init__(self, train, test):
        every = pd.concat([train, test]).drop_duplicates("profile")
        self.profiles, self.resources = np.sort(every.profile.to_numpy(object)), np.sort(train.RESOURCE.unique())
        self.base, p = HeteroData(), _codes(every.profile.to_numpy(object), self.profiles)
        self.sizes = {"profile": len(self.profiles) + 1, "resource": len(self.resources) + 1}
        for a in ATTRS:
            v = np.sort(every[a].unique())
            self.sizes[a] = len(v) + 1
            self._add(self.base, ("profile", f"has_{a}", a), torch.stack([p, _codes(every[a].to_numpy(), v)]))
        for t, n in self.sizes.items():
            self.base[t].node_id = torch.arange(n)

    @staticmethod
    def _add(g, key, e):
        g[key].edge_index, g[key[2], f"rev_{key[1]}", key[0]].edge_index = e, e.flip(0)

    def pairs(self, x):
        return torch.stack([_codes(x.profile.to_numpy(object), self.profiles), _codes(x.RESOURCE.to_numpy(), self.resources)])

    def with_edges(self, pairs):
        g = self.base.clone()
        self._add(g, ("profile", "approved", "resource"), pairs)
        return g


class Model(nn.Module):
    def __init__(self, sizes, metadata, dim=32):
        super().__init__()
        self.emb = nn.ModuleDict({t: nn.Embedding(n, dim) for t, n in sizes.items() if t != "profile"})
        self.start = nn.Parameter(torch.zeros(1, dim))                       # profiles are represented by their attributes
        self.convs = nn.ModuleList([HeteroConv({et: SAGEConv((dim, dim), dim) for et in metadata[1]}, aggr="mean") for _ in range(2)])
        self.norms = nn.ModuleList([nn.ModuleDict({t: nn.LayerNorm(dim) for t in metadata[0]}) for _ in range(2)])
        self.dec = nn.Sequential(nn.Linear(3 * dim + len(ATTRS), dim), nn.ReLU(), nn.Dropout(0.2), nn.Linear(dim, 1))

    def forward(self, g, pairs, shares):
        x = {t: e(g[t].node_id) for t, e in self.emb.items()} | {"profile": self.start.expand(g["profile"].node_id.numel(), -1)}
        for conv, norm in zip(self.convs, self.norms):
            out = conv(x, g.edge_index_dict)
            x = {k: norm[k](torch.relu(out[k]) + x[k]) if k in out else x[k] for k in x}
        hp, hr = x["profile"][pairs[0]], x["resource"][pairs[1]]
        return self.dec(torch.cat([hp, hr, hp * hr, shares], 1)).squeeze(1)


def gnn_fold(train, test, supervised, seed=0, epochs=60):
    """Log-odds that a request is NOT justified. Unsupervised: hide 30% of the approved requests and tell them from random
    pairs. Supervised: hide 30% of all training requests and predict the decision people took on them."""
    torch.set_num_threads(1)                                                # same reproducibility settings as in gnn.py
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    stop = rng.random(len(train)) < 0.1                                     # a tenth of the training requests ends the training
    graph, approved = Graph(train, test), train.ACTION.to_numpy() == 1
    pairs, peers = graph.pairs(train), PeerShares(train[approved])
    own = torch.as_tensor(peers(train, own=True) * approved[:, None] + peers(train) * ~approved[:, None], dtype=torch.float32)
    model = Model(graph.sizes, graph.with_edges(pairs[:, approved]).metadata())
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    weight = torch.tensor(float((~approved).sum() / approved.sum())) if supervised else torch.tensor(5.0)

    def loss_on(hidden):
        g = graph.with_edges(pairs[:, approved & ~hidden])
        if supervised:
            y, p, s = torch.as_tensor(approved[hidden], dtype=torch.float32), pairs[:, hidden], own[hidden]
        else:
            k = hidden & approved
            neg = train[k].sample(5 * int(k.sum()), replace=True, random_state=int(rng.integers(2**31)))
            neg = neg.assign(RESOURCE=rng.choice(graph.resources, len(neg)))
            p, s = torch.cat([pairs[:, k], graph.pairs(neg)], 1), torch.cat([own[k], torch.as_tensor(peers(neg))])
            y = torch.cat([torch.ones(int(k.sum())), torch.zeros(len(neg))])
        return nn.functional.binary_cross_entropy_with_logits(model(g, p, s), y, pos_weight=weight)
    best, wait, state = float("inf"), 0, None
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        loss_on(~stop & (rng.random(len(train)) < 0.3)).backward()
        opt.step()
        if epoch % 2:
            model.eval()
            with torch.no_grad():
                now = float(loss_on(stop))
            if now < best:
                best, wait, state = now, 0, {k: v.clone() for k, v in model.state_dict().items()}
            elif (wait := wait + 1) == 6:
                break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        return -model(graph.with_edges(pairs[:, approved]), graph.pairs(test), torch.as_tensor(peers(test))).numpy()


# ------------------------------------------------------------------ gradient-boosted trees with the labels
def trees_fold(train, test, seed=0):
    """Every attribute, and every attribute combined with the resource, becomes its frequency and its smoothed share of
    denials. Shares of training rows come from the other folds, so that no row sees its own label."""
    import xgboost as xgb
    keys = [["RESOURCE"], *([a] for a in ATTRS), *(["RESOURCE", a] for a in ATTRS), ["MGR_ID", "ROLE_DEPTNAME"]]
    y, prior = (train.ACTION == 0).astype(float), float((train.ACTION == 0).mean())

    def encode(source, label, target):
        cols = []
        for k in keys:
            g = label.groupby([source[c] for c in k]).agg(["sum", "size"])
            i = pd.MultiIndex.from_frame(target[k]) if len(k) > 1 else pd.Index(target[k[0]])
            g = g.reindex(i, fill_value=0)
            cols += [((g["sum"] + 5 * prior) / (g["size"] + 5)).to_numpy(), np.log1p(g["size"].to_numpy())]
        return np.column_stack(cols)
    x = np.zeros((len(train), 2 * len(keys)))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(train, y):
        x[b] = encode(train.iloc[a], y.iloc[a], train.iloc[b])
    m = xgb.train({"objective": "binary:logistic", "eta": 0.05, "max_depth": 5, "subsample": 0.8, "colsample_bytree": 0.6,
                   "min_child_weight": 3, "seed": seed, "nthread": 1}, xgb.DMatrix(x, label=y), 200)
    return m.predict(xgb.DMatrix(encode(train, y, test)))


def baselines_fold(train, test):
    approved = train[train.ACTION == 1]
    s = PeerShares(approved)(test)
    popular = approved.RESOURCE.value_counts()
    return {"resource popularity": -test.RESOURCE.map(popular).fillna(0).to_numpy(float),
            **{f"{a} peers": 1 - s[:, ATTRS.index(a)] for a in PEERS}, "best peer group": 1 - s.max(1)}


def _job(a):
    path, folds, seed, k, method, epochs = a
    df = load(path)
    tr, te = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(df, df.ACTION))[k]
    train, test = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
    if method == "baselines":
        return k, te, baselines_fold(train, test)
    if method == "trees":
        return k, te, {"trees on target encoding": trees_fold(train, test, seed)}
    return k, te, {method: gnn_fold(train, test, supervised=method.endswith("with denials"), seed=seed, epochs=epochs)}


LABELLED = {"GNN with denials", "trees on target encoding"}


def run(path, folds=5, seed=0, epochs=60, workers=None):
    df = load(path)
    denied = (df.ACTION == 0).to_numpy()                                    # positive = denied = not justified
    jobs = [(path, folds, seed, k, m, epochs) for m in ("GNN", "GNN with denials", "trees", "baselines") for k in range(folds)]
    with ProcessPoolExecutor(workers or max(1, (os.cpu_count() or 2) - 4)) as ex:
        parts = list(ex.map(_job, jobs))
    rows = []
    for m in dict.fromkeys(name for _, _, s in parts for name in s):
        auc, ap = zip(*[(roc_auc_score(denied[te], s[m]), average_precision_score(denied[te], s[m])) for _, te, s in parts if m in s])
        rows.append({"method": m, "past_denials_used": m in LABELLED, "roc_auc": np.mean(auc), "roc_auc_sd": np.std(auc, ddof=1),
                     "pr_auc": np.mean(ap), "pr_auc_sd": np.std(ap, ddof=1), "share_denied": denied.mean()})
    return pd.DataFrame(rows).sort_values(["past_denials_used", "roc_auc"], ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("path", nargs="?", type=Path, default=ROOT / "data" / "downloads" / "amazon" / "train.csv")
    out = run(ap.parse_args().path)
    folder = workspace("public").step(4)
    folder.mkdir(parents=True, exist_ok=True)
    out.to_csv(folder / "amazon_real_decisions.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))
