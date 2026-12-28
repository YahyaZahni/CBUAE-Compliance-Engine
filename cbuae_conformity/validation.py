"""Step 8, checks by people: two blind workbooks, and the agreement once they are filled in.

  python -m cbuae_conformity.validation pack              # writes both workbooks to data/step8/validation/
  python -m cbuae_conformity.validation score auditor FILE.xlsx
  python -m cbuae_conformity.validation score annotator FILE.xlsx

auditor     An auditor decides a sample of cases from the same evidence as the engine, without seeing what the engine said.
            Agreement: Cohen's kappa with the engine. The sample is balanced: as many cases the engine calls nonconforming as
            conforming for every criterion, and more of the judgement-based AC-06.
annotator   A second person labels the topics of the 21 test versions of the policy (Step 3), without seeing the first
            annotator's labels. Agreement: Cohen's kappa with the answer key, which so far rests on one annotator.

The engine's answers and the key stay in key_*.csv; do not send those files along. Every workbook carries the id of its
key, made from its content. A later run with other results writes a new workbook and a new key next to the old ones, so a
workbook that a person is working on is never overwritten and can always be scored. Flows that only the traffic classifier
flags (NW-05) are left out: a person cannot tell cleartext from a NetFlow record, that takes a packet capture.
"""
import argparse
import hashlib
import json
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .access_graph import GROUPS, load_snapshots, peer_shares
from .config import ROOT, load_config, workspace
from .engine import CONFORMING, INSUFFICIENT, NONCONFORMING
from .policy_reader import flatten, load_catalogue
from .record import day, describe

ANSWERS = {"auditor": [CONFORMING, NONCONFORMING, INSUFFICIENT], "annotator": ["addressed", "not addressed"]}
FAR = 9_000_000_000_000


class CaseFiles:
    """What the evidence shows about one entity in one week, for a person to judge. The text does not depend on the engine."""

    def __init__(self, ws, cfg):
        self.cfg, self.snaps = cfg, {s.period: s for s in load_snapshots(ws.rule_inputs, cfg)}
        self.inputs = {p: json.loads((ws.rule_inputs / f"period_{p:03d}.json").read_text(encoding="utf-8")) for p in self.snaps}
        self.shares = {}

    def _held(self, x, entity):
        return [e for e in x["entitlements"] if e["identity"] == entity and e["revoked_at"] > x["period"]["end"]]

    def _approval(self, e):
        a = e["approval"]
        return "no access request" if a is None else f"request {a['status']}" + (f" on {day(a['approved_at'])} by {', '.join(a['approvers'])}" if a["approved_at"] else "")

    def _last_use(self, x, entity, ent):
        t = next((u["t"] for u in x["last_use"] if u["identity"] == entity and u["asset_id"] == self.cfg.ent_asset[ent]), None)
        return f"last logon to {self.cfg.ent_asset[ent]} on {day(t)}" if t else f"no logon to {self.cfg.ent_asset[ent]} on record"

    def text(self, criterion, entity, p):
        x, cfg = self.inputs[p], self.cfg
        i = next((i for i in x["identities"] if i["identity"] == entity), None)
        base = cfg.roles.get(i["role"], set()) if i else set()
        head = [f"{entity}: {describe(entity, x)}"]
        if criterion == "AC-01":
            return head + ["Entitlements held at the end of the week: " + ", ".join(sorted(e["entitlement"] for e in self._held(x, entity)))]
        if criterion == "AC-02":
            late = [a["t"] for a in x["authentications"] if a["identity"] == entity and i["disable_deadline"] and a["t"] > i["disable_deadline"]]
            return head + [f"HR termination: {day(i['hr_termination']) or 'none'}", f"Account disabled: {day(i['disabled_at']) or 'not disabled'}",
                           f"Successful logons this week after the deadline of one business day: {len(late)}" + (f", first on {day(min(late))}" if late else "")]
        if criterion == "AC-03":
            o = next((h for h in x["identities"] if h["identity"] == i["owner"]), None)
            return head + ["Owner on record: " + (i["owner"] or "none")] + \
                ([f"HR record of the owner: {describe(o['identity'], x)}, " + (f"left on {day(o['hr_termination'])}" if o["hr_termination"] else "employed")] if o else [])
        if criterion in ("AC-04", "AC-05", "AC-06", "AC-07"):
            rows = sorted(self._held(x, entity), key=lambda e: e["entitlement"])
            if criterion in ("AC-04", "AC-06"):
                head.append(f"In the role baseline of {i['role']}: " + (", ".join(e["entitlement"] for e in rows if e["entitlement"] in base) or "none"))
                rows = [e for e in rows if e["entitlement"] not in base]
            if criterion == "AC-07":
                rows = [e for e in rows if cfg.ent_privileged[e["entitlement"]] and cfg.ent_asset[e["entitlement"]] in cfg.cia_assets]
            for e in rows:
                line = f"{e['entitlement']}: granted {day(e['granted_at'])}"
                line += "; " + self._last_use(x, entity, e["entitlement"]) if criterion in ("AC-05", "AC-06") else ""
                line += "; " + self._approval(e) if criterion != "AC-05" else ""
                head.append(line + ("; held by " + self._peers(p, entity, e["entitlement"]) if criterion == "AC-06" else ""))
            return head + ([] if rows else ["No entitlement of this kind is held"])
        if criterion == "AC-08":
            use = Counter((a["dst_asset"], day(a["t"])) for a in x["authentications"] if a["identity"] == entity and a["server"] and a["dst_asset"] in cfg.cia_assets)
            for (asset, d), n in sorted(use.items()):
                held = [f"{e['entitlement']} from {day(e['granted_at'])}" + (f" to {day(e['revoked_at'])}" if e["revoked_at"] < FAR else "")
                        for e in x["entitlements"] if e["identity"] == entity and cfg.ent_asset[e["entitlement"]] == asset]
                head.append(f"{d}: {n} logon(s) to {asset}; entitlements for it: {', '.join(held) or 'none on record'}")
            return head
        if criterion in ("NW-01", "NW-02", "NW-03"):
            return head
        flows = [f for f in x["flows"] if f["dst_asset"] == entity]
        name = {tuple(k.split("/")): v for k, v in x["params"]["port_service"].items()}
        return head + [f"{f['src_zone']} -> {f['dst_zone']} {f['proto']}/{f['port']} ({name.get((f['proto'], str(f['port'])), 'unknown service')}): {f['count']} flow(s)"
                       for f in sorted(flows, key=lambda f: (f["src_zone"], f["port"]))]

    def _peers(self, p, entity, ent):
        s = self.snaps[p]
        ents = {e: n for n, e in enumerate(sorted(s.holds.entitlement.unique()))}
        if p not in self.shares:
            self.shares[p] = peer_shares(s, s.matrix(s.holds, "entitlement", ents))
        share, size = self.shares[p]
        n = s.index[entity]
        return ", ".join(f"{share[n, ents[ent], k] * size[n, k]:.0f} of {size[n, k]:.0f} {g} colleagues" for k, g in enumerate(GROUPS) if size[n, k]) or "no colleagues"


def sample(ws, per_cell=2, ac06=8, seed=0):
    """Cases of the test weeks: `per_cell` nonconforming and as many conforming ones per criterion, `ac06` of each for AC-06."""
    d = pd.read_csv(ws.step(6) / "determinations.csv", keep_default_na=False)
    P = pd.read_csv(ws.evidence / "periods.csv").set_index("period")
    d = d[d.period.map(P.split).eq("test") & ~d.criterion.str.startswith("DOC") & d.determination.ne(INSUFFICIENT) & ~d.detail.str.contains("classifier")]
    outside = pd.read_csv(ws.step(4) / "ac06_entitlement_scores.csv")[["identity", "period"]]
    asked = pd.MultiIndex.from_frame(d[["entity", "period"]]).isin(pd.MultiIndex.from_frame(outside))
    d = d[(d.criterion != "AC-06") | asked | d.determination.eq(NONCONFORMING)]           # without extra access AC-06 is trivial
    d = d.sample(frac=1, random_state=seed).drop_duplicates(["criterion", "entity", "determination"])
    n = d.criterion.map(lambda c: ac06 if c == "AC-06" else per_cell)
    d = d[d.groupby(["criterion", "determination"]).cumcount() < n]
    return d.sample(frac=1, random_state=seed + 1).reset_index(drop=True)


def _workbook(out, name, key, instructions, sheets, choices, column, more=()):
    """Write a workbook and its key, and return the workbook's name; an existing one is left alone.
    sheets: (title, headers, rows, widths); the first gets a drop-down with `choices` in `column`."""
    pack = hashlib.sha256(json.dumps([instructions, sheets, list(more), key.astype(str).values.tolist()], default=str).encode()).hexdigest()[:8]
    path = out / f"{name}_{pack}.xlsx"
    if path.exists():
        return path.name
    key.to_csv(out / f"key_{pack}.csv", index=False)
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    ws = wb.active
    ws.title = "Instructions"
    ws.column_dimensions["A"].width = 120
    for line in [*instructions, "", f"Pack {pack}"]:
        ws.append([line])
        ws.cell(ws.max_row, 1).alignment = Alignment(wrap_text=True, vertical="top")
    for n, (title, headers, rows, widths) in enumerate([*sheets, *more]):
        s = wb.create_sheet(title)
        s.append(headers)
        for r in rows:
            s.append(r)
        for k, w in enumerate(widths, 1):
            s.column_dimensions[get_column_letter(k)].width = w
        for row in s.iter_rows():
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        for c in s[1]:
            c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="14213D")
        s.freeze_panes = "A2"
        if n == 0:
            v = DataValidation(type="list", formula1='"' + ",".join(choices) + '"', allow_blank=True)
            s.add_data_validation(v)
            letter = get_column_letter(headers.index(column) + 1)
            v.add(f"{letter}2:{letter}{len(rows) + 1}")
    wb.save(path)
    return path.name


def auditor_pack(ws, out):
    cfg, (_, crit) = load_config(ws.name), load_catalogue()
    clauses = {c["id"]: c["text"] for c in flatten(json.loads((ROOT / "catalogue" / "sample_policy.json").read_text(encoding="utf-8")))}
    P = pd.read_csv(ws.evidence / "periods.csv", parse_dates=["start", "end"]).set_index("period")
    d, files = sample(ws), CaseFiles(ws, cfg)
    rows = []
    for n, r in enumerate(d.itertuples(), 1):
        c = crit[r.criterion]
        rows.append([n, f"{c['title']}. {c['pass_condition']}", "\n".join(f"{p}: {clauses[p]}" for p in c["policy_clauses"]),
                     f"{P.start[r.period]:%Y-%m-%d} to {P.end[r.period]:%Y-%m-%d}", "\n".join(files.text(r.criterion, r.entity, r.period)), "", ""])
    annex = [(name, list(t.columns), t.astype(str).values.tolist(), [28] * len(t.columns)) for name, t in
             ((n, pd.read_csv(ROOT / "config" / f, keep_default_na=False)) for n, f in
              (("Segregation of duties", "sod_matrix.csv"), ("Role baselines", "role_entitlements.csv"), ("Services", "services.csv"),
               ("Zone matrix", "zone_matrix.csv"), ("Entitlements", "entitlements.csv"), ("Assets", "assets.csv")))]
    key = d.assign(case=range(1, len(d) + 1))[["case", "criterion", "entity", "period", "determination", "confidence"]]
    return _workbook(out, "auditor_cases", key, [
        "Validation of conformity determinations: blind review", "",
        f"The sheet 'Cases' holds {len(rows)} cases. Each is one criterion, one person, account, firewall rule or server, and one week of a fictional institution.",
        "Read the requirement and the evidence and choose your determination from the list: conforming, nonconforming, or insufficient_evidence if the evidence "
        "shown does not allow a decision. Use only what is on the sheet and the annexes. There are no trick cases, and the number of each answer is not given.",
        "For 'Access is justified by role', use your professional judgement: would you accept this access for this person?",
        "The institution, its people and its logs are synthetic. The other sheets are the annexes the policy refers to.",
        "Please do not discuss single cases with the author before you have finished. Return the file with the columns 'Your determination' and 'Comment' filled in."],
        [("Cases", ["Case", "Requirement", "Policy clause", "Week", "Evidence", "Your determination", "Comment"], rows, [7, 55, 50, 14, 95, 20, 40])],
        ANSWERS["auditor"], "Your determination", annex)


def annotator_pack(ws, out, seed=0):
    reqs, crit = load_catalogue()
    topics = [c for c in crit.values() if c["id"].startswith("DOC")]
    pred = pd.read_csv(workspace().step(3) / "coverage_predictions.csv")
    names = np.random.default_rng(seed).permutation(sorted(pred[pred.split == "test"].entity.unique()))
    rows, key, texts = [], [], []
    for n, v in enumerate(names, 1):
        policy = json.loads((ws.evidence / "policy" / "variants" / f"{v}.json").read_text(encoding="utf-8"))
        texts.append((f"Policy {n:02d}", ["Section", "Clause", "Text"], [[c["section"], c["id"], c["text"]] for c in flatten(policy)], [40, 14, 130]))
        for c in topics:
            rows.append([f"Policy {n:02d}", c["id"], f"{c['title']}. {reqs[c['cbuae'][0]]['text']}", "", "", ""])
            key.append({"policy": f"Policy {n:02d}", "criterion": c["id"], "entity": v})
    truth = pred.drop_duplicates(["entity", "criterion"])[["entity", "criterion", "truth", "edit"]]
    llm = pred[pred.method.str.startswith("llm")][["entity", "criterion", "pred"]].rename(columns={"pred": "llm"})
    key = pd.DataFrame(key).merge(truth, on=["entity", "criterion"]).merge(llm, on=["entity", "criterion"], how="left")
    return _workbook(out, "annotator_policy_topics", key, [
        "Does the policy address each topic? Second annotation", "",
        f"The sheets 'Policy 01' to 'Policy {len(names):02d}' hold {len(names)} versions of the ICT and cybersecurity policy of a fictional bank. "
        f"For every version, decide for each of the {len(topics)} topics of CBUAE Art. 8.6 whether the policy addresses it.",
        "addressed: at least one clause, anywhere in the policy and in whatever words, sets a concrete obligation on the topic.",
        "not addressed: no clause does. A clause that only mentions the topic, or says that it is important, sets no obligation.",
        "Name the clause you rely on. Please do not discuss single topics with the author before you have finished."],
        [("Answers", ["Policy", "Topic", "Requirement (CBUAE Art. 8.6)", "Your answer", "Clause", "Comment"], rows, [12, 16, 90, 18, 14, 40])],
        ANSWERS["annotator"], "Your answer", texts)


def agreement(a, b, n=1000, seed=0):
    """Share of equal answers and Cohen's kappa with a 95% bootstrap interval."""
    a, b = np.asarray(a, object), np.asarray(b, object)
    rng, ks = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))
        k = cohen_kappa_score(a[i], b[i]) if len({*a[i], *b[i]}) > 1 else 1.0
        ks.append(k)
    return {"cases": len(a), "agreement": float((a == b).mean()), "kappa": float(cohen_kappa_score(a, b)) if len({*a, *b}) > 1 else 1.0,
            "kappa_low": float(np.quantile(ks, 0.025)), "kappa_high": float(np.quantile(ks, 0.975))}


def score(kind, filled, folder):
    """Compare a filled-in workbook with the key it was made with. Rows left empty are not counted."""
    notes = pd.read_excel(filled, sheet_name="Instructions", header=None)[0].dropna().astype(str)
    pack = next((x.split()[1] for x in notes if re.fullmatch(r"Pack [0-9a-f]{8}", x.strip())), None)
    if pack is None or not (folder / f"key_{pack}.csv").exists():
        raise SystemExit(f"the key of this workbook (pack {pack}) is not in {folder}")
    key = pd.read_csv(folder / f"key_{pack}.csv")
    if kind == "auditor":
        a = pd.read_excel(filled, sheet_name="Cases").rename(columns={"Case": "case", "Your determination": "answer"})[["case", "answer"]]
        m = key.merge(a, on="case")
        pairs = {"auditor and engine": ("answer", "determination")}
        by = "criterion"
    else:
        a = pd.read_excel(filled, sheet_name="Answers").rename(columns={"Policy": "policy", "Topic": "criterion", "Your answer": "answer"})[["policy", "criterion", "answer"]]
        m = key.merge(a, on=["policy", "criterion"])
        m["answer"] = m.answer.map({"addressed": CONFORMING, "not addressed": NONCONFORMING})
        pairs = {"second annotator and answer key": ("answer", "truth"), **({"second annotator and LLM": ("answer", "llm")} if m.llm.notna().all() else {})}
        by = "edit"
    empty = int(m.answer.isna().sum())
    m = m[m.answer.notna()]
    if not len(m):
        raise SystemExit("the workbook has no answers yet")
    rows = [{"between": n, "on": "all", **agreement(m[x], m[y])} for n, (x, y) in pairs.items()]
    rows += [{"between": n, "on": k, "cases": len(g), "agreement": float((g[x] == g[y]).mean())} for n, (x, y) in pairs.items() for k, g in m.groupby(by)]
    return pd.DataFrame(rows), empty


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["pack", "score"])
    ap.add_argument("kind", nargs="?", choices=["auditor", "annotator"])
    ap.add_argument("file", nargs="?")
    a = ap.parse_args()
    ws = workspace("sample")
    folder = ws.step(8) / "validation"
    folder.mkdir(parents=True, exist_ok=True)
    if a.cmd == "pack":
        print("\n".join(str((folder / n).relative_to(ROOT)) for n in (auditor_pack(ws, folder), annotator_pack(ws, folder))))
    else:
        if not a.kind or not a.file:
            ap.error("score needs auditor or annotator, and the filled-in workbook")
        t, empty = score(a.kind, a.file, folder)
        print(t.round(3).to_string(index=False) + (f"\n{empty} rows without an answer were left out" if empty else ""))
