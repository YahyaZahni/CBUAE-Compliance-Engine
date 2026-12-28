"""Step 8, governance: versions, re-verification of past determinations, change impact, and drift of the models.

  python -m cbuae_conformity.governance verify  [--data public]    # do the recorded inputs still give the recorded verdicts?
  python -m cbuae_conformity.governance impact                     # which rules rest on a text or table that has changed?
  python -m cbuae_conformity.governance approve AC-05 --by NAME    # the rule was reviewed against the changed basis
  python -m cbuae_conformity.governance drift   [--data public]    # do the models still see the kind of data they were set on?

rules/basis.json holds, for every technical criterion, the fingerprint of everything its rule was written from: the CBUAE
articles, the policy clauses, the pass condition and the institution tables. When the Rulebook or the policy changes, the
fingerprints no longer match, and `impact` names the rules a person has to update and approve again.
"""
import argparse
import hashlib
import json
import platform
import subprocess
from datetime import date
from importlib.metadata import version

import numpy as np
import pandas as pd
from scipy.stats import chi2

from . import rules
from .config import CONFIG, ROOT, add_data_option, load_config, workspace
from .metrics import CASE

BASIS = ROOT / "rules" / "basis.json"
TABLES = {"AC-01": ["sod_matrix.csv"], "AC-02": ["leaver_grace_days"], "AC-03": [], "AC-04": ["role_entitlements.csv"],
          "AC-05": ["review_window_days", "entitlements.csv", "directory_assets"],
          "AC-06": ["role_entitlements.csv", "entitlements.csv", "sod_matrix.csv", "review_window_days"],
          "AC-07": ["entitlements.csv", "assets.csv"], "AC-08": ["entitlements.csv", "assets.csv", "directory_assets"],
          "NW-01": ["services.csv"], "NW-02": [], "NW-03": ["zone_matrix.csv"], "NW-04": ["zone_matrix.csv", "services.csv"],
          "NW-05": ["services.csv", "assets.csv"]}


def sha(x) -> str:
    """Fingerprint of a file, a text or a JSON value (line endings of text files do not count)."""
    if hasattr(x, "read_bytes"):
        x = x.read_bytes()
        x = x if b"\0" in x[:1000] else x.replace(b"\r\n", b"\n")
    elif not isinstance(x, bytes):
        x = (x if isinstance(x, str) else json.dumps(x, sort_keys=True)).encode()
    return hashlib.sha256(x).hexdigest()[:16]


def rule_files(cid):
    """The files that decide a criterion by rule."""
    return [ROOT / "rules" / "cbuae" / f"{rules.LAYOUT[cid][0]}.rego", ROOT / "rules" / "cbuae" / "lib.rego"] if cid in rules.LAYOUT else []


def rule_version(cid):
    return sha("".join(sha(f) for f in rule_files(cid)))


def basis(cid):
    """Fingerprint of every text and table the rule of a criterion rests on."""
    from .policy_reader import flatten, load_catalogue
    reqs, crit = load_catalogue()
    clauses = {c["id"]: c["text"] for c in flatten(json.loads((ROOT / "catalogue" / "sample_policy.json").read_text(encoding="utf-8")))}
    settings, c = load_config().settings, crit[cid]
    return {**{f"CBUAE Art. {a}": sha(reqs[a]["text"]) for a in c["cbuae"]}, **{p: sha(clauses[p]) for p in c["policy_clauses"]},
            "pass condition": sha(c["pass_condition"]),
            **{t: sha(CONFIG / t) if t.endswith(".csv") else sha(settings[t]) for t in TABLES[cid]}}


def impact():
    """Rules whose basis, or whose own text, is not what was approved."""
    known = json.loads(BASIS.read_text(encoding="utf-8")) if BASIS.exists() else {}
    rows = []
    for cid in TABLES:
        old, now = known.get(cid, {}), basis(cid)
        changed = [k for k in now if old.get("basis", {}).get(k) != now[k]] + [k for k in old.get("basis", {}) if k not in now]
        if cid in rules.LAYOUT and old.get("rule") != rule_version(cid):
            changed.append("the rule itself")
        if changed:
            rows.append({"criterion": cid, "changed": "; ".join(changed), "last_approved": f"{old.get('date', 'never')} by {old.get('by', 'nobody')}"})
    return pd.DataFrame(rows, columns=["criterion", "changed", "last_approved"])


def matrix():
    """Which rules rest on which text or table: what has to be reviewed when one of them changes."""
    b = {c: set(basis(c)) for c in TABLES}
    items = sorted(set().union(*b.values()) - {"pass condition"}, key=lambda x: (not x.startswith("CBUAE"), not x.startswith("POL"), x))
    return pd.DataFrame([{"text_or_table": i, "rules_to_review": ", ".join(c for c in b if i in b[c])} for i in items])


def approve(cids, by, on=None):
    known = json.loads(BASIS.read_text(encoding="utf-8")) if BASIS.exists() else {}
    for cid in cids:
        known[cid] = {"basis": basis(cid), "rule": rule_version(cid) if cid in rules.LAYOUT else None, "by": by, "date": on or str(date.today())}
    BASIS.write_text(json.dumps(dict(sorted(known.items())), indent=2) + "\n", encoding="utf-8", newline="\n")


# ------------------------------------------------------------------ versions and re-verification
def manifest(ws) -> dict:
    """Everything a determination depends on, by fingerprint."""
    def folder(p, pattern):
        return {str(f.relative_to(p).as_posix()): sha(f) for f in sorted(p.glob(pattern)) if f.is_file()}
    git, changes = (subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
                    for a in (("rev-parse", "HEAD"), ("status", "--porcelain", "cbuae_conformity")))
    ev, code = ws.evidence, folder(ROOT / "cbuae_conformity", "*.py")
    return {"institution": ws.name,
            "evidence": {**folder(ev, "ocsf/*"), **folder(ev, "state/*"), "periods.csv": sha(ev / "periods.csv"),
                         "policy_clauses.json": sha(ev / "policy" / "policy_clauses.json")},
            "rules": {c: rule_version(c) for c in rules.LAYOUT}, "rule_library": sha(ROOT / "rules" / "cbuae" / "lib.rego"),
            "models": {**folder(ws.step(4), "gnn_seed*.pt"), "ac06_threshold": json.loads((ws.step(4) / "summary.json").read_text(encoding="utf-8"))["threshold"],
                       **folder(ws.step(5), "flow_model.json"),
                       "nw05_threshold": json.loads((ws.step(5) / "summary.json").read_text(encoding="utf-8"))["threshold_log_odds"]},
            "configuration": folder(CONFIG, "*"), "catalogue": folder(ROOT / "catalogue", "*.json"),
            "code": {"fingerprint": sha(code), "git_commit": git + (" with uncommitted changes" if changes else ""), **code},
            "environment": {"python": platform.python_version(), **{p: version(p) for p in ("pandas", "numpy", "torch", "torch_geometric", "xgboost")}},
            "determinations": sha(ws.step(6) / "determinations.csv")}


def verify(ws):
    """Recompute every determination from the stored evidence, rules and models and compare with the record. Returns
    (inputs that changed since, determinations that came out differently, determinations compared)."""
    from . import engine
    from .rule_input import EvidenceView
    recorded = json.loads((ws.step(8) / "manifest.json").read_text(encoding="utf-8"))
    now = manifest(ws)
    changed = [f"{part}: {k}" for part in ("evidence", "rules", "models", "configuration", "catalogue", "environment") for k in recorded[part]
               if recorded[part][k] != now[part].get(k)]
    folder = ws.step(8) / "verification_inputs"
    cfg = load_config(ws.name)
    redo = rules.determinations(ROOT / "rules" / "cbuae", EvidenceView(ws.evidence, cfg).write_all(folder))      # from the events, not the cache
    c = engine.check(ws)
    c.by_rule = redo.assign(detail=redo.detail.fillna(""))
    c.scores, _ = engine.ac06(ws, cfg, folder, c.snapshots)
    again = engine.assess(c).determinations
    old = pd.read_csv(ws.step(6) / "determinations.csv")
    old = old[~old.criterion.str.startswith("DOC")]
    m = old.merge(again, on=CASE, how="outer", suffixes=("", "_again"), indicator=True)
    same = (m._merge == "both") & (m.determination == m.determination_again) & (m.confidence.fillna("") == m.confidence_again.fillna(""))
    return changed, m[~same], len(m)


# ------------------------------------------------------------------ drift
def psi(base, now, bins=10):
    """Population stability index of `now` against `base`, and the value it exceeds by chance once in 1,000 comparisons
    of samples this small. Above 0.2 is the usual sign of a shift that matters."""
    cuts = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)[1:-1]))
    a, b = (np.bincount(np.searchsorted(cuts, x, side="right"), minlength=len(cuts) + 1) for x in (base, now))
    p, q = (a + 0.5) / (a + 0.5).sum(), (b + 0.5) / (b + 0.5).sum()
    return float(((q - p) * np.log(q / p)).sum()), float(chi2.ppf(0.999, len(cuts)) * (1 / len(base) + 1 / len(now)))


def drift(ws):
    """Weekly PSI of what each model sees and says, against the weeks its threshold was set on."""
    from .flow_model import FlowClassifier, classifiable, features
    from .step5 import nw05_flows
    P = pd.read_csv(ws.evidence / "periods.csv").set_index("period")
    cfg = load_config(ws.name)
    f, _ = nw05_flows(ws, cfg)
    f = f[classifiable(f)].reset_index(drop=True)
    model = FlowClassifier.load(ws.step(5))
    x = features(f)[["in_mean_size", "out_mean_size", "in_pkts", "duration"]].assign(score=model.score(f), period=f.period)
    g = pd.read_csv(ws.step(4) / "ac06_entitlement_scores.csv")
    rows = []
    for name, d, cols in (("traffic classifier", x, list(x.columns[:-1])), ("access graph model", g, ["score"])):
        base = d[d.period.map(P.split) == "validation"]
        for w, now in d[d.period.map(P.split) == "test"].groupby("period"):
            for c in cols:
                v, chance = psi(base[c].to_numpy(float), now[c].to_numpy(float))
                rows.append({"model": name, "quantity": c, "week": w, "psi": v, "chance_limit": chance, "alarm": v > max(0.2, chance)})
    return pd.DataFrame(rows)


def network_change(ws):
    """Would the monitor notice if the traffic came from another network, where the classifier is known to fail? The same
    application captured in the two networks: SSH, the only encrypted one with hundreds of test flows from both."""
    from .flow_model import features, load_corpus
    p = ws.raw / "netflow_test" / "test.csv"
    if not p.exists():
        return pd.DataFrame()
    t = load_corpus(p)
    x = features(t).assign(corpus=t.corpus)[t.app == "SSH"]
    a, b = (x[x.corpus == c] for c in ("cic-ids2018", "unsw-nb15"))
    rows = []
    for c in ("in_mean_size", "out_mean_size", "in_pkts", "duration"):
        v, chance = psi(a[c].to_numpy(), b[c].to_numpy())
        rows.append({"quantity": c, "psi": v, "chance_limit": chance, "alarm": v > max(0.2, chance)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["verify", "impact", "approve", "drift"])
    ap.add_argument("criteria", nargs="*", help="approve: criterion ids")
    ap.add_argument("--by", help="approve: name of the person who approved the rule")
    add_data_option(ap)
    a = ap.parse_args()
    ws = workspace(a.data)
    if a.cmd == "verify":
        changed, different, n = verify(ws)
        print("inputs changed since the record:", changed or "none")
        print(f"{n - len(different):,} of {n:,} determinations reproduced")
        if len(different):
            print(different.head(20).to_string())
    elif a.cmd == "impact":
        d = impact()
        print(d.to_string(index=False) if len(d) else "every rule matches the basis it was approved on")
    elif a.cmd == "approve":
        if not a.by or not a.criteria:
            ap.error("approve needs criterion ids and --by")
        approve(a.criteria, a.by)
    else:
        print(drift(ws).round(3).to_string(index=False))
