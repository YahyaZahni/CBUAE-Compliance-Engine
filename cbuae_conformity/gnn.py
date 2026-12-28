"""Heterogeneous GNN for least privilege (AC-06), trained without AC-06 labels.

Graph: identity -has_role-> role -in_function-> function; identity -on_project-> project; identity -holds->
entitlement -on-> asset; identity -used-> asset (within the review window); reverse edges for message passing.
Node inputs: learnable embeddings for roles, functions, entitlements and assets (a fixed vocabulary from the institution
configuration). Identities get only their kind and projects one shared vector, so both are represented by what they are
connected to and the model applies to people and projects it has not seen (inductive). A person is judged as a member of
their role, function and project team: the pair is scored with the vectors of those three groups, not with the person's
own, because access somebody has already collected must not justify more of it (privilege creep).

The decoder that judges a pair (identity, entitlement) also receives which share of the identity's role, function and
project peers hold the entitlement, and which share use it. Message passing alone cannot count such common neighbours
reliably, a known limit of GNNs in link prediction; giving the counts to the decoder is the usual remedy (Zhang and Chen,
2018; Chamberlain et al., 2023). What the graph and the shares contribute is measured by leaving each out (step4.py).

Training is self-supervised link prediction on the training periods: hide part of the entitlements that people hold
outside their role baseline, and learn to tell them from pairs nobody was granted. A held entitlement the model finds
implausible for its holder gets a high anomaly score. Training stops when the same loss, on the validation periods, no
longer falls. Labels from the answer key are used only to choose the decision threshold on the validation periods.
Scoring is leakage-free: each entitlement is scored by a model pass in which that edge is hidden (K folds). The holder's
own use of the entitlement's asset is hidden with it: only a holder can use an entitlement, so own use would tell the
model that the entitlement is held, not that it is justified. (Step 6 uses missing use as a separate indicator.)

Reproducibility: a seed fixes the initial weights, the hidden edges and the negative samples. Training also runs on
one CPU thread with PyTorch's deterministic algorithms (see deterministic()), so the same seed on the same machine and
library versions gives the same scores; tests/test_step4.py checks this. Other library versions round differently, so
figures are comparable only within one environment (step4 records it in summary.json).
"""
import hashlib
import platform

import numpy as np
import torch
from torch import nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv

from .access_graph import GROUPS, Snapshot, peer_shares
from .config import Config

KINDS = ["human", "service_account", "ai_agent"]
FEATURES = [f"share of {g} peers who {what} it" for what in ("hold", "use") for g in GROUPS] + [f"number of {g} peers" for g in GROUPS]


def deterministic():
    """One CPU thread and deterministic kernels: the order in which floating-point sums are taken no longer depends
    on how many cores the machine has. The graphs are small (about a thousand nodes), so little is lost in speed."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)


def environment():
    """Where a result was produced. GNN numbers from two different environments are not expected to match."""
    import pandas
    import torch_geometric
    return {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
            "torch": torch.__version__, "torch_geometric": torch_geometric.__version__, "numpy": np.__version__,
            "pandas": pandas.__version__, "torch_threads": torch.get_num_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}


def fingerprint(snaps) -> str:
    """Hash of exactly what the model is given, row order included (the hidden-edge mask depends on row order).
    Two runs with the same fingerprint trained on the same graphs; any difference then comes from the environment."""
    h = hashlib.sha256()
    for s in snaps:
        h.update(f"period={s.period}\n".encode())
        for name, cols in (("identities", ["identity", "kind", "role", "function", "project"]), ("holds", ["identity", "entitlement"]),
                           ("used", ["identity", "asset_id"]), ("candidates", ["identity", "entitlement"])):
            h.update(name.encode())
            h.update(getattr(s, name)[cols].to_csv(index=False, lineterminator="\n").encode())
    return h.hexdigest()


class Vocab:
    def __init__(self, cfg: Config):
        self.role = {r: i for i, r in enumerate(sorted(cfg.roles) + [""])}
        self.function = {f: i for i, f in enumerate(sorted(set(cfg.role_function.values())) + ["none"])}
        self.ent = {e: i for i, e in enumerate(cfg.entitlements.entitlement)}
        self.asset = {a: i for i, a in enumerate(cfg.assets.asset_id)}
        self.role_function = dict(cfg.role_function)   # role -> business function
        self.ent_asset = dict(cfg.ent_asset)           # entitlement -> asset
        self.baseline = np.zeros((len(self.role), len(self.ent)), bool)
        self.conflict = self.baseline.copy()           # entitlements that conflict with a role's baseline
        for r, es in cfg.roles.items():
            self.baseline[self.role[r], [self.ent[e] for e in es]] = True
            self.conflict[self.role[r], [self.ent[c] for e in es for c in cfg.conflicts(e)]] = True


class Tensors:
    """One snapshot as arrays: everything that does not change while edges are hidden is computed once."""

    def __init__(self, s: Snapshot, voc: Vocab):
        self.s, self.voc, ids = s, voc, s.identities
        self.role = ids.role.map(lambda r: voc.role.get(r, voc.role[""])).to_numpy(int)
        self.hold = np.stack([s.holds.identity.map(s.index).to_numpy(int), s.holds.entitlement.map(voc.ent).to_numpy(int)])
        self.held = s.matrix(s.holds, "entitlement", voc.ent) > 0
        human = ids.kind.eq("human").to_numpy()
        self.free = human[:, None] & ~self.held & ~voc.baseline[self.role] & ~voc.conflict[self.role]    # pairs nobody was granted
        self.asset_of = np.array([voc.asset[voc.ent_asset[e]] for e in voc.ent])
        self.used = s.matrix(s.used, "asset_id", voc.asset) > 0
        share, size = peer_shares(s, self.held)
        share_using, _ = peer_shares(s, self.held & self.used[:, self.asset_of])
        n = np.broadcast_to(np.log1p(size)[:, None, :] / 5, share.shape)
        self.pair = torch.tensor(np.concatenate([share, share_using, n], axis=2), dtype=torch.float32)
        self.judged = np.flatnonzero(~(s.holds.in_baseline | s.holds.conflict).to_numpy() & human[self.hold[0]])   # rows of holds to learn from
        self.graph = self._graph()

    def _graph(self):
        s, voc, ids = self.s, self.voc, self.s.identities
        g = HeteroData()
        g["identity"].x = torch.tensor([[float(k == kind) for kind in KINDS] for k in ids.kind])
        for t, v in (("role", voc.role), ("function", voc.function), ("entitlement", voc.ent), ("asset", voc.asset)):
            g[t].node_id = torch.arange(len(v))
        teams = {p: n for n, p in enumerate(sorted(set(ids.project) - {""}))}
        g["project"].node_id = torch.zeros(max(1, len(teams)), dtype=torch.long)       # one shared start vector
        every, on = np.arange(len(ids)), np.flatnonzero(ids.project.ne(""))
        team = ids.project.map(teams).fillna(-1).to_numpy(int)
        function = ids.function.map(lambda f: voc.function.get(f, voc.function["none"])).to_numpy(int)
        g["identity"].groups = torch.as_tensor(np.stack([self.role, function, team], axis=1))
        roles = [r for r in voc.role if r]
        for key, src, dst in (
                (("identity", "has_role", "role"), every, self.role),
                (("role", "in_function", "function"), [voc.role[r] for r in roles], [voc.function[voc.role_function[r]] for r in roles]),
                (("identity", "on_project", "project"), on, team[on]),
                (("entitlement", "on", "asset"), list(voc.ent.values()), [voc.asset[voc.ent_asset[e]] for e in voc.ent]),
                (("identity", "used", "asset"), *np.nonzero(self.used)), (("identity", "holds", "entitlement"), *self.hold)):
            self._add(g, key, np.stack([np.asarray(src, int), np.asarray(dst, int)]))
        return g

    @staticmethod
    def _add(g, key, edges):
        e = torch.as_tensor(edges, dtype=torch.long)
        g[key].edge_index, g[key[2], f"rev_{key[1]}", key[0]].edge_index = e, e.flip(0)

    def without(self, hide):
        """The graph with the entitlement edges in `hide` (a mask over s.holds), and their holders' use of them, left out."""
        g, used = self.graph.clone(), self.used.copy()
        used[self.hold[0, hide], self.asset_of[self.hold[1, hide]]] = False
        self._add(g, ("identity", "holds", "entitlement"), self.hold[:, ~hide])
        self._add(g, ("identity", "used", "asset"), np.stack(np.nonzero(used)))
        return g


class Model(nn.Module):
    def __init__(self, voc: Vocab, metadata, dim=64, layers=2, use=("graph", "peers")):
        super().__init__()
        self.voc, self.use, self.metadata = voc, use, metadata
        self.args = {"dim": dim, "layers": layers, "use": list(use)}
        sizes = {"role": len(voc.role), "function": len(voc.function), "entitlement": len(voc.ent), "asset": len(voc.asset), "project": 1}
        self.emb = nn.ModuleDict({t: nn.Embedding(n, dim) for t, n in sizes.items()})
        self.id_in = nn.Linear(len(KINDS), dim)
        layers = layers if "graph" in use else 0
        self.convs = nn.ModuleList([HeteroConv({et: SAGEConv((dim, dim), dim) for et in metadata[1]}, aggr="mean")
                                    for _ in range(layers)])
        self.norms = nn.ModuleList([nn.ModuleDict({t: nn.LayerNorm(dim) for t in metadata[0]}) for _ in range(layers)])
        self.dec = nn.Sequential(nn.Linear(3 * dim + len(FEATURES), dim), nn.ReLU(), nn.Dropout(0.1), nn.Linear(dim, 1))

    def encode(self, g, edges=None):
        """edges: other edges than those of g, by type (used by explain.py)."""
        edges = g.edge_index_dict if edges is None else edges
        x = {"identity": self.id_in(g["identity"].x), **{t: e(g[t].node_id) for t, e in self.emb.items()}}
        for conv, norm in zip(self.convs, self.norms):
            out = conv(x, edges)
            x = {k: norm[k](torch.relu(out[k]) + x[k]) if k in out else x[k] for k in x}     # residual keeps isolated nodes
        r, f, p = g["identity"].groups.T
        x["identity"] = x["role"][r] + x["function"][f] + x["project"][p.clamp(min=0)] * (p >= 0).unsqueeze(1)
        return x

    def score(self, x, ids, ents, pair):
        """Log-odds that the identity would be given the entitlement. pair: features of each pair (FEATURES)."""
        hi, he = x["identity"][ids], x["entitlement"][ents]
        if "graph" not in self.use:
            hi = torch.zeros_like(hi)
        if "peers" not in self.use:
            pair = torch.zeros_like(pair)
        return self.dec(torch.cat([hi, he, hi * he, pair], 1)).squeeze(1)


def _batch(t: Tensors, rng, hide_frac, negatives):
    """Hidden entitlements (positives) and `negatives` times as many pairs nobody was granted."""
    hide = np.zeros(t.hold.shape[1], bool)
    hide[t.judged[rng.random(len(t.judged)) < hide_frac]] = True
    free = np.flatnonzero(t.free)
    neg = np.stack(np.unravel_index(rng.choice(free, negatives * int(hide.sum())), t.free.shape))
    pairs = np.concatenate([t.hold[:, hide], neg], axis=1)
    return hide, torch.as_tensor(pairs), torch.cat([torch.ones(int(hide.sum())), torch.zeros(neg.shape[1])])


def _loss(model, t, batch, negatives):
    hide, (i, e), y = batch
    logits = model.score(model.encode(t.without(hide)), i, e, t.pair[i, e])
    return nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor(float(negatives)))


def train(snaps, cfg: Config, validation=(), epochs=60, seed=0, dim=64, layers=2, lr=0.005, hide_frac=0.3, negatives=5,
          use=("graph", "peers"), patience=5):
    """Defaults chosen on the validation weeks; see README. Without `validation` snapshots all epochs are run."""
    deterministic()
    torch.manual_seed(seed)
    rng, voc = np.random.default_rng(seed), Vocab(cfg)
    data = [Tensors(s, voc) for s in snaps]
    model = Model(voc, data[0].graph.metadata(), dim, layers, use)
    fixed = np.random.default_rng(12345)          # the validation loss is measured on the same hidden edges every time
    held_out = [(t, _batch(t, fixed, hide_frac, negatives)) for t in (Tensors(s, voc) for s in validation)]
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best, wait, state = float("inf"), 0, None
    for epoch in range(epochs):
        model.train()
        for k in rng.permutation(len(data)):
            opt.zero_grad()
            loss = _loss(model, data[k], _batch(data[k], rng, hide_frac, negatives), negatives)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if held_out and epoch % 2 == 1:
            model.eval()
            with torch.no_grad():
                now = float(np.mean([_loss(model, t, b, negatives) for t, b in held_out]))
            if now < best - 1e-4:
                best, wait, state = now, 0, {k: v.clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait == patience:
                    break
    if state:
        model.load_state_dict(state)
    model.epochs, model.validation_loss = epoch + 1, best
    return model.eval()


def folds_of(s: Snapshot, k=5, seed=0):
    """For every candidate: its row in s.holds, and the fold in which its edge is hidden and it is scored."""
    row = {key: n for n, key in enumerate(zip(s.holds.identity, s.holds.entitlement))}
    rows = np.array([row[key] for key in zip(s.candidates.identity, s.candidates.entitlement)], int)
    return rows, np.random.default_rng(seed).integers(0, k, len(rows))


@torch.no_grad()
def anomaly(model, s: Snapshot, k=5, seed=0):
    """Log-odds that each candidate entitlement is NOT justified, with that edge hidden from the graph (K folds)."""
    model.eval()
    t, out = Tensors(s, model.voc), np.zeros(len(s.candidates))
    if not len(out):
        return out
    rows, folds = folds_of(s, k, seed)
    for f in range(k):
        sel = folds == f
        if sel.any():
            hide = np.zeros(len(s.holds), bool)
            hide[rows[sel]] = True
            i, e = torch.as_tensor(t.hold[:, rows[sel]])
            out[sel] = -model.score(model.encode(t.without(hide)), i, e, t.pair[i, e]).numpy()
    return out


def save(model, path):
    torch.save({"args": model.args, "metadata": model.metadata, "state": model.state_dict()}, path)


def load(path, cfg: Config):
    deterministic()
    d = torch.load(path, weights_only=True)
    model = Model(Vocab(cfg), d["metadata"], **{**d["args"], "use": tuple(d["args"]["use"])})
    model.load_state_dict(d["state"])
    return model.eval()
