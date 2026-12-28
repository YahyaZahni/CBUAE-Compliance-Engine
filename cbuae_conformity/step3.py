"""Step 3 command line: LLM policy reader experiments (RQ1).

  python -m cbuae_conformity.step3 inputs       # per-period rule inputs + reference (OPA) rule results
  python -m cbuae_conformity.step3 coverage     # Art. 8.6 coverage on every policy variant: LLM vs keyword baseline
  python -m cbuae_conformity.step3 translate    # clause -> Rego for each technical criterion, validated
  python -m cbuae_conformity.step3 evaluate     # behaviour of validated/approved rules on the evidence
  python -m cbuae_conformity.step3 review       # start the reviewer UI (http://127.0.0.1:5000)

`inputs` and `evaluate` take --data public to work on the composed public datasets. The policy is the same for both
institutions, so coverage and translation are run once and their results stay in data/step3/.
The LLM is configured with environment variables (see llm_client.py).
"""
import argparse
import json
import shutil

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from . import rules
from .config import ROOT, add_data_option, load_config, workspace
from .llm_client import LLM, LLMError
from .metrics import f1_interval, mcnemar, rates
from .policy_reader import (COVERAGE_SYSTEM, TRANSLATE_SYSTEM, KeywordBaseline, check_coverage, coverage_prompt, flatten,
                            load_catalogue, package_for, translate, translate_prompt)

EV = ROOT / "data" / "processed" / "evidence"
OUT = ROOT / "data" / "step3"
CAND = OUT / "rule_candidates"
APPROVED = ROOT / "rules" / "approved"
RULE_CRITERIA = ["AC-01", "AC-02", "AC-03", "AC-04", "AC-05", "AC-07", "AC-08", "NW-01", "NW-02", "NW-03", "NW-04", "NW-05"]


def load_variants():
    vdir = EV / "policy" / "variants"
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(vdir.glob("POLICY-V*.json"))}


def metrics(df, pred_col="pred", truth_col="truth"):
    """Positive class = nonconforming (topic not addressed). A malformed answer (no_answer) is never correct: it is a miss
    on a nonconforming topic and an error on a conforming one, so accuracy compares the labels themselves."""
    y = df[truth_col].eq("nonconforming")
    p = df[pred_col].eq("nonconforming")
    n = {"tp": int((y & p).sum()), "fp": int((~y & p).sum()), "fn": int((y & ~p).sum()),
         "tn": int((~y & df[pred_col].eq("conforming")).sum())}
    return {"n": len(df), **n, "no_answer": int(df[pred_col].eq("no_answer").sum()), **{k: float(v) for k, v in rates(**n).items()},
            "accuracy": float((df[pred_col] == df[truth_col]).mean()),
            "kappa": float(cohen_kappa_score(df[truth_col], df[pred_col])) if y.nunique() > 1 else float("nan")}


def coverage(llm, workers=1):
    reqs, crit = load_catalogue()
    variants = load_variants()
    if llm is not None and workers > 1:
        topics = [c for c in crit.values() if c["level"] == "document"]
        llm.prefetch([(COVERAGE_SYSTEM, coverage_prompt(v, topics, reqs)) for v in variants.values()], workers)
    key = pd.read_csv(EV / "truth" / "answer_key_policy.csv")
    names = sorted(variants)
    train = [n for n in names if n != "POLICY-V00"][: (len(names) - 1) // 2]
    test = [n for n in names if n not in train]
    kb = KeywordBaseline(reqs, crit).fit({n: variants[n] for n in train}, key)
    rows = []
    for n in names:
        for r in kb.check(variants[n]):
            rows.append({"method": "keyword_tfidf", "entity": n, "criterion": r["criterion"],
                         "pred": "conforming" if r["addressed"] else "nonconforming", "clause_ids": r["clause_ids"]})
        if llm is not None:
            try:
                for r in check_coverage(llm, variants[n], reqs, crit):
                    rows.append({"method": f"llm:{llm.model or llm.provider}", "entity": n, "criterion": r["criterion"],
                                 "pred": "no_answer" if not r["answered"] else "conforming" if r["addressed"] else "nonconforming",
                                 "clause_ids": r["clause_ids"],
                                 "invalid_citations": r["invalid_citations"], "ungrounded": r["model_said_addressed"] and not r["addressed"]})
            except LLMError as e:              # an incomplete run is not reported: the versions answered so far are no fair sample
                print("LLM results left out, answers are missing:", e)
                llm, rows = None, [r for r in rows if not r["method"].startswith("llm")]
    res = pd.DataFrame(rows).merge(key, on=["entity", "criterion"])
    res["split"] = res.entity.map(lambda n: "train" if n in train else "test")
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "coverage_predictions.csv", index=False)
    summary = []
    for (m, sp), g in res.groupby(["method", "split"]):
        summary.append({"method": m, "split": sp, "edit": "all", **metrics(g)})
        for e, ge in g.groupby("edit"):
            summary.append({"method": m, "split": sp, "edit": e, "n": len(ge),
                            "accuracy": float((ge.pred == ge.truth).mean())})
    s = pd.DataFrame(summary)
    s.to_csv(OUT / "coverage_metrics.csv", index=False)
    if res.method.nunique() == 2:                    # LLM against the keyword baseline, on the test versions only
        cases = res[res.split == "test"].assign(period=0, determination=lambda x: x.pred)
        a, b = (cases[cases.method.str.startswith(m)] for m in ("llm", "keyword"))
        k = a[["criterion", "entity", "period", "truth"]].reset_index(drop=True)
        # one vote per policy version: the topics of one version were judged in one answer
        by_version = [x.assign(criterion="8.6", entity=x.entity, period=x.criterion) for x in (a, b, k)]
        test = {**mcnemar(*by_version), **{f"f1_interval_{n}": f1_interval(x, by_version[2]) for n, x in zip(("llm", "keyword"), by_version)}}
        (OUT / "coverage_test.json").write_text(json.dumps(test, indent=2), encoding="utf-8")
        wrong = res[res.method.str.startswith("llm") & (res.pred != res.truth)]
        wrong.groupby(["criterion", "edit", "split"]).size().rename("wrong_answers").reset_index() \
            .to_csv(OUT / "coverage_llm_errors_by_topic.csv", index=False)
        print("LLM vs keyword baseline on the test versions:", test)
    print(f"keyword threshold (fit on {len(train)} training variants): {kb.threshold:.2f}")
    return s


def translate_all(llm, criteria, workers=1):
    reqs, crit = load_catalogue()
    policy = json.loads((ROOT / "catalogue" / "sample_policy.json").read_text(encoding="utf-8"))
    clauses = {c["id"]: c["text"] for c in flatten(policy)}
    if workers > 1:
        llm.prefetch([(TRANSLATE_SYSTEM, translate_prompt(c, crit, reqs, clauses)) for c in criteria], workers)
    CAND.mkdir(parents=True, exist_ok=True)
    rows = []
    for cid in criteria:
        try:
            rep, rego, raw = translate(llm, cid, reqs, crit, clauses)
        except LLMError as e:
            print("LLM unavailable:", e)
            break
        stem = cid.lower().replace("-", "")
        (CAND / f"{stem}.json").write_text(json.dumps({"report": rep, "raw_response": raw}, indent=2), encoding="utf-8")
        if rego:
            (CAND / f"{stem}.rego").write_text(rego, encoding="utf-8")
        rows.append({"criterion": cid, "status": rep["status"], **{k: v for k, v in rep["checks"].items()}})
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(OUT / "translation_validation.csv", index=False)
    return df


def evaluate(rule_source, ws=workspace()):
    """Run generated rules (candidates that passed the validator, or reviewer-approved ones) on every period and
    compare with the answer key and with the reference rules."""
    src = CAND if rule_source == "candidates" else APPROVED
    out = ws.step(3)
    work = out / "eval_rules"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    shutil.copy(ROOT / "rules" / "cbuae" / "lib.rego", work / "lib.rego")
    layout = {}
    for cid in RULE_CRITERIA:
        stem = cid.lower().replace("-", "")
        rego, meta = src / f"{stem}.rego", CAND / f"{stem}.json"
        ok = rego.exists() and (rule_source == "approved" or
                                json.loads(meta.read_text(encoding="utf-8"))["report"]["status"] == "pending_review")
        if ok:
            shutil.copy(rego, work / f"{stem}.rego")
            layout[cid] = (package_for(cid).replace("cbuae.", ""), "scope", "violations")
    inputs = sorted(ws.rule_inputs.glob("period_*.json"))
    key = pd.read_csv(ws.evidence / "truth" / "answer_key_technical.csv")
    if not layout:
        print("no rules to evaluate")
        return None
    det = rules.determinations(work, inputs, layout)
    ref = pd.read_csv(ws.reference)
    sc = rules.score(det, key[key.criterion.isin(layout)])
    agree = det.merge(ref, on=["criterion", "entity", "period"], how="outer", suffixes=("_gen", "_ref")).fillna("not_assessed")
    sc["agreement_with_reference"] = sc.criterion.map(
        agree.groupby("criterion").apply(lambda g: float((g.determination_gen == g.determination_ref).mean())))
    sc.to_csv(out / f"translation_behaviour_{rule_source}.csv", index=False)
    return sc


def build_inputs(ws=workspace()):
    from .rule_input import EvidenceView
    if ws.rule_inputs.exists():
        shutil.rmtree(ws.rule_inputs)
    paths = EvidenceView(ws.evidence, load_config(ws.name)).write_all(ws.rule_inputs)
    det = rules.determinations(ROOT / "rules" / "cbuae", paths)
    det.to_csv(ws.reference, index=False)
    key = pd.read_csv(ws.evidence / "truth" / "answer_key_technical.csv")
    sc = rules.score(det, key[key.criterion.isin(rules.LAYOUT)])   # AC-06 is judgement-based: no rule, see Step 4
    ws.step(3).mkdir(parents=True, exist_ok=True)
    sc.to_csv(ws.step(3) / "reference_rules_vs_answer_key.csv", index=False)
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inputs", "coverage", "translate", "evaluate", "review"])
    ap.add_argument("--criteria", default=",".join(RULE_CRITERIA))
    ap.add_argument("--rules", choices=["candidates", "approved"], default="candidates")
    ap.add_argument("--no-llm", action="store_true", help="coverage: keyword baseline only")
    ap.add_argument("--workers", type=int, default=4, help="LLM calls sent at the same time (coverage, translate)")
    add_data_option(ap)
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    if a.cmd == "inputs":
        print(build_inputs(workspace(a.data)).to_string(index=False))
    elif a.cmd == "coverage":
        print(coverage(None if a.no_llm else LLM(), a.workers).to_string(index=False))
    elif a.cmd == "translate":
        print(translate_all(LLM(), a.criteria.split(","), a.workers).to_string(index=False))
    elif a.cmd == "evaluate":
        r = evaluate(a.rules, workspace(a.data))
        if r is not None:
            print(r.to_string(index=False))
    else:
        from .review_app import app
        app.run(host="127.0.0.1", port=5000)


if __name__ == "__main__":
    main()
