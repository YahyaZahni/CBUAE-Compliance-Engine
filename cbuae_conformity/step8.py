"""Step 8 command line: findings an auditor can check, and models that stay accountable.

  python -m cbuae_conformity.step8 [--data public] [--llm]

1. Findings: a full record of each (records.json) and an OSCAL assessment-results document, valid against NIST's schema.
   For the sample, the report and the open findings are also written to outputs/step8/.
2. Explanations are tested by deletion: explanation_test_flows.csv (TreeSHAP), explanation_test_access.csv (access graph).
3. Summaries: summary_check.csv measures how many falsified summaries the automatic fact check catches. With --llm, an LLM
   (llm_client.py) writes the summaries of two findings per criterion, sample only: llm_summaries.csv.
4. Governance: manifest.json with the version of everything a determination rests on, a recomputation of all determinations
   from it, the rules each text or table affects, and the drift of both models.
5. Blind workbooks for the auditor and the second annotator (sample only; validation.py).
"""
import argparse
import json
import time

import pandas as pd

from . import explain, governance, oscal, record, report, summary, validation
from .config import ROOT, add_data_option, workspace
from .llm_client import LLM, LLMError

TITLE = {"sample": "Conformity assessment of the synthetic sample institution", "public": "Conformity assessment of the institution composed from public datasets"}


def summaries(records, llm):
    """The template for every finding; the LLM's text for two findings per criterion, the longest open ones first."""
    for r in records:
        r["summary"] = summary.template(r)
    rows, count = [], {}
    if llm is None:
        return pd.DataFrame(rows)
    pick = []
    for r in sorted(records, key=lambda r: (not r["open"], -r["days_open"], r["finding_id"])):
        count[r["criterion"]] = count.get(r["criterion"], 0) + 1
        if count[r["criterion"]] <= 2:
            pick.append(r)
    pick = sorted(pick, key=lambda r: r["criterion"])
    llm.prefetch([(summary.SYSTEM, summary.facts(r)) for r in pick])
    try:
        written = [summary.write(llm, r) for r in pick]
    except LLMError as e:                      # an incomplete run is not reported
        print("LLM summaries left out, answers are missing:", e)
        return pd.DataFrame(rows)
    for r, (text, author, problems) in zip(pick, written):
        r["summary"] = text
        rows.append({"finding_id": r["finding_id"], "author": author, "problems": "; ".join(problems), "summary": text})
    return pd.DataFrame(rows)


def run(ws, llm=None):
    out, t0 = ws.step(8), time.time()
    (out / "oscal").mkdir(parents=True, exist_ok=True)

    def done(what):
        print(f"[{time.time() - t0:5.0f}s] {what}", flush=True)
    # ---- findings
    records, versions = record.build(ws)
    written = summaries(records, llm if ws.name == "sample" else None)
    if len(written):
        written.to_csv(out / "llm_summaries.csv", index=False)
    authors = dict(zip(written.finding_id, written.author)) if len(written) else {}
    (out / "records.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    P = pd.read_csv(ws.evidence / "periods.csv", parse_dates=["start", "end"])
    first, last = (f"{t:%Y-%m-%d}" for t in (P.start.min(), P.end.max()))
    documents = {out / "oscal" / "assessment_results.json": oscal.document(records, versions, first, last, TITLE[ws.name])}
    if ws.name == "sample":
        public = ROOT / "outputs" / "step8"
        (public / "oscal").mkdir(parents=True, exist_ok=True)
        still = [r for r in records if r["open"]]
        documents[public / "oscal" / "assessment_results.json"] = oscal.document(still, versions, first, last, TITLE["sample"] + ", findings open on the last day")
        board = pd.read_csv(ws.step(6) / "scoreboard.csv")
        thresholds = {"AC-06": explain.model_threshold(ws, 4), "NW-05": explain.model_threshold(ws, 5)}
        d = pd.read_csv(ws.step(6) / "determinations.csv", usecols=["criterion", "checker"])
        reader = next(iter(d.checker[d.criterion.str.startswith("DOC")]), "")
        (public / "findings_report.md").write_text(report.markdown(records, board, versions, last, thresholds, authors, reader), encoding="utf-8", newline="\n")
    wrong = {str(p): oscal.problems(d) for p, d in documents.items()}
    if any(wrong.values()):
        raise SystemExit("OSCAL document not valid: " + json.dumps(wrong, indent=1)[:3000])
    for p, d in documents.items():
        p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    done(f"{len(records)} findings, OSCAL valid")
    # ---- explanations
    flows = explain.flow_faithfulness(ws)
    flows.to_csv(out / "explanation_test_flows.csv", index=False)
    access = explain.entitlement_faithfulness(ws)
    access.to_csv(out / "explanation_test_access.csv", index=False)
    done("explanations tested by deletion")
    # ---- summaries
    check = summary.test(records)
    llm_texts = {r.finding_id: r.summary for r in written.itertuples() if r.author != "template"} if len(written) else {}
    check["written_by"] = "template"
    if llm_texts:
        check = pd.concat([check, summary.test(records, llm_texts).assign(written_by="LLM")])
    check.to_csv(out / "summary_check.csv", index=False)
    # ---- governance
    (out / "manifest.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")
    changed, different, n = governance.verify(ws)
    different.to_csv(out / "not_reproduced.csv", index=False)
    done(f"{n - len(different):,} of {n:,} determinations reproduced")
    governance.matrix().to_csv(out / "change_impact.csv", index=False)
    drift = governance.drift(ws)
    drift.to_csv(out / "drift.csv", index=False)
    other = governance.network_change(ws)
    if len(other):                             # the sample has no second network
        other.to_csv(out / "drift_other_network.csv", index=False)
    packs = {}
    if ws.name == "sample":
        folder = out / "validation"
        folder.mkdir(exist_ok=True)
        packs = {"auditor_pack": validation.auditor_pack(ws, folder), "annotator_pack": validation.annotator_pack(ws, folder)}
    done("governance checks and validation packs")
    s = {"findings": len(records), "open_findings": sum(r["open"] for r in records), "oscal_problems": 0,
         "observations": len(next(iter(documents.values()))["assessment-results"]["results"][0]["observations"]),
         "flows_explained": flows.attrs["flows"], "largest_shap_additivity_error": flows.attrs["largest_additivity_error"],
         "entitlements_explained": int(access[["identity", "entitlement"]].drop_duplicates().shape[0]),
         "llm_summaries": len(written), "llm_summaries_accepted": int((written.author != "template").sum()) if len(written) else 0,
         "determinations_recomputed": n, "determinations_different": len(different), "inputs_changed": changed,
         "drift_alarms": int(drift.alarm.sum()), "drift_comparisons": len(drift), "rules_to_review_now": governance.impact().criterion.tolist(), **packs}
    (out / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    return s, flows, access, check, drift, other


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_data_option(ap)
    ap.add_argument("--llm", action="store_true", help="let the LLM set in LLM_PROVIDER / LLM_MODEL write 26 summaries (sample only)")
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    s, flows, access, check, drift, other = run(workspace(a.data), LLM() if a.llm else None)
    print(json.dumps(s, indent=2))
    print("\nTreeSHAP: score after replacing the k most important features\n",
          flows.pivot(index="features_replaced", columns="order", values="mean_score").round(2).to_string())
    access["facts"] = access.facts.where(access.deleted != "every connection", "all")
    print("\naccess graph: change of the score when facts are deleted\n", access.groupby(["deleted", "facts"]).change.mean().unstack().round(3).to_string())
    print("\nfact check: share of summaries rejected\n", check.pivot(index="summary", columns="written_by", values="rejected").round(3).to_string())
    print("\ndrift\n", drift.groupby(["model", "quantity"]).psi.max().round(3).to_string())
    if len(other):
        print("\ndrift if the traffic came from another network\n", other.round(3).to_string(index=False))
