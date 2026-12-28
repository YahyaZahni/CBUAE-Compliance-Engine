"""Step 4: the access graph for the judgement-based least-privilege criterion (AC-06), and non-GNN baselines.

One snapshot per period, built ONLY from the rule inputs (processed evidence): identities with their role, business
function and project team, entitlements held at the end of the period, the asset of each entitlement, and assets actually
used within the review window. Clear-cut access criteria (AC-01..AC-05, AC-07, AC-08) are handled by the Rego rules; this
graph is used where a rule cannot decide: is an APPROVED entitlement justified by the holder's role, peers and use?

Two kinds of entitlement need no judgement, and every method compared here treats them alike: one inside the holder's role
baseline is justified by definition (POL-AC-01), and one that conflicts with that baseline is not (POL-AC-02). Candidate
edges, the ones that are scored, are all other entitlements held by enabled humans.
"""
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config

GROUPS = ("role", "function", "project")          # the peer groups an entitlement can be compared with


@dataclass
class Snapshot:
    period: int
    identities: pd.DataFrame          # identity, kind, role, function, project ("" = none)
    holds: pd.DataFrame               # identity, entitlement, asset_id, in_baseline, conflict, used_recently
    used: pd.DataFrame                # identity, asset_id (used within review window)
    candidates: pd.DataFrame          # holds rows to score: human, outside the baseline, no conflict with it

    @cached_property
    def index(self):
        return {i: n for n, i in enumerate(self.identities.identity)}

    def matrix(self, frame, column, vocabulary):
        """Dense 0/1 matrix identity x vocabulary of the pairs listed in `frame`."""
        f = frame[frame.identity.isin(self.index) & frame[column].isin(vocabulary)]
        m = np.zeros((len(self.identities), len(vocabulary)), np.float32)
        m[f.identity.map(self.index).to_numpy(int), f[column].map(vocabulary).to_numpy(int)] = 1
        return m


def load_snapshots(input_dir: Path, cfg: Config):
    snaps = []
    for p in sorted(input_dir.glob("period_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        end, window = d["period"]["end"], d["params"]["review_window_ms"]
        base = {r: set(v) for r, v in d["params"]["role_baselines"].items()}
        conflicts = {(a, b) for x in d["params"]["sod_pairs"] for a, b in (x, x[::-1])}
        ent_asset = {e: v["asset_id"] for e, v in d["params"]["entitlements"].items()}
        ids = pd.DataFrame([i for i in d["identities"] if i["created_at"] <= end and (i["disabled_at"] is None or i["disabled_at"] > end)])
        ids = ids[["identity", "kind", "role", "function", "project"]].fillna("")
        ids["function"] = ids.function.replace("", "none")
        enabled = set(ids.identity)
        held = pd.DataFrame([e for e in d["entitlements"] if e["granted_at"] <= end < e["revoked_at"] and e["identity"] in enabled])
        held = held[["identity", "entitlement"]].drop_duplicates()
        held["asset_id"] = held.entitlement.map(ent_asset)
        role = dict(zip(ids.identity, ids.role))
        held["in_baseline"] = [e in base.get(role.get(i, ""), set()) for i, e in zip(held.identity, held.entitlement)]
        held["conflict"] = [not b and any((e, x) in conflicts for x in base.get(role.get(i, ""), set()))
                            for i, e, b in zip(held.identity, held.entitlement, held.in_baseline)]
        lu = pd.DataFrame(d["last_use"]) if d["last_use"] else pd.DataFrame(columns=["identity", "asset_id", "t"])
        used = lu[lu.t >= end - window][["identity", "asset_id"]].drop_duplicates()
        held = held.merge(used.assign(used_recently=True), on=["identity", "asset_id"], how="left")
        held["used_recently"] = held.used_recently.fillna(False).astype(bool)
        kind = dict(zip(ids.identity, ids.kind))
        cand = held[~held.in_baseline & ~held.conflict & held.identity.map(kind).eq("human")].reset_index(drop=True)
        snaps.append(Snapshot(d["period"]["id"], ids.reset_index(drop=True), held.reset_index(drop=True), used, cand))
    return snaps


# ------------------------------------------------------------------ baselines (anomaly score: higher = less justified)
def peer_shares(s: Snapshot, held: np.ndarray):
    """held: 0/1 matrix identity x entitlement. Returns (share, size), of shape identity x entitlement x group and identity x
    group. share: the part of the identity's OTHER group members with a 1; size: how many others there are (0 = no group)."""
    held = held.astype(np.float32)
    share, size = np.zeros((*held.shape, len(GROUPS)), np.float32), np.zeros((len(held), len(GROUPS)), np.float32)
    for g, col in enumerate(GROUPS):
        code = s.identities[col].astype("category").cat.codes.to_numpy()
        member = ~s.identities[col].isin(["", "none"]).to_numpy()
        total = np.zeros((code.max() + 1, held.shape[1]), np.float32)
        np.add.at(total, code[member], held[member])
        others = np.bincount(code[member], minlength=code.max() + 1)[code] - 1
        size[:, g] = np.where(member, others, 0)
        share[:, :, g] = np.where((size[:, g] > 0)[:, None], (total[code] - held) / np.maximum(others, 1)[:, None], 0)
    return share, size


def peer_score(s: Snapshot, level: str) -> np.ndarray:
    """1 - share of the holder's peers who also hold the entitlement. `level`: role, function, project, or best (the
    largest of the three shares: justified if ANY peer group justifies it)."""
    ents = {e: n for n, e in enumerate(sorted(s.holds.entitlement.unique()))}
    share, _ = peer_shares(s, s.matrix(s.holds, "entitlement", ents))
    x = share[s.candidates.identity.map(s.index).to_numpy(int), s.candidates.entitlement.map(ents).to_numpy(int)]
    return 1.0 - (x.max(1) if level == "best" else x[:, GROUPS.index(level)])


BASELINES = {"role peers": lambda s: peer_score(s, "role"), "function peers": lambda s: peer_score(s, "function"),
             "best peer group": lambda s: peer_score(s, "best")}


def in_scope(s: Snapshot):
    """Identities AC-06 applies to: enabled humans who hold entitlements."""
    return sorted(set(s.identities.identity[s.identities.kind == "human"]) & set(s.holds.identity))


def cases_from_scores(s: Snapshot, scores: np.ndarray, threshold: float, method: str):
    """Identity-level determinations (AC-06 case unit). An identity is nonconforming if an entitlement conflicts with its
    role baseline or reaches the threshold; its score is that of the least justified candidate (-inf if it has none)."""
    x = s.holds[s.holds.conflict & s.holds.identity.str.startswith("U:")]
    flagged, top = {}, {}
    for i, e in zip(x.identity, x.entitlement):
        flagged.setdefault(i, []).append(f"{e}:conflicts with the holder's role")
    for i, e, v in zip(s.candidates.identity, s.candidates.entitlement, scores):
        top[i] = max(top.get(i, -np.inf), float(v))
        if v >= threshold:
            flagged.setdefault(i, []).append(f"{e}:{v:.2f}")
    return [{"criterion": "AC-06", "entity": i, "period": s.period, "method": method,
             "determination": "nonconforming" if i in flagged else "conforming",
             "score": top.get(i, -np.inf), "detail": ";".join(flagged.get(i, []))} for i in in_scope(s)]
