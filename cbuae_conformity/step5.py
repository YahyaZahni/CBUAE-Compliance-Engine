"""Step 5 command line: network conformity where a port rule cannot decide (NW-05, cleartext on an encrypted port).

  python -m cbuae_conformity.step5 [--data public]

NW-05 asks whether connections to Critical Information Assets are encrypted. The Rego rule answers it from the port; a
cleartext application on the port of an encrypted service passes unseen. Those flows, and only those, go to the traffic
classifier (flow_model.py). An asset-week is nonconforming if the rule or the classifier says so.

Protocol
  training     labelled NetFlow v3 flows of earlier capture days than any flow of the evidence
  threshold    one number, chosen on the validation weeks (best F1 of rule + classifier on NW-05)
  test 1       labelled flows of later days, never used in the evidence (public data only): AUC, recall by application
  test 2       another network: train on one of the two networks, test on the other, then add a few labelled flows of it
  test 3       NW-05 determinations of the test weeks against the answer key: rule alone, and with each classifier
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import add_data_option, load_config, workspace
from .flow_model import APPS, ENCRYPTED, TIMING, FlowClassifier, LinearClassifier, classifiable, evidence_flows, features, load_corpus
from .metrics import align, best_threshold, f1_interval, mcnemar, score_cases

SEEDS = (0, 1, 2, 3, 4)
FEW = (0, 10, 30, 100, 300)                    # labelled flows per application of the new network
WORKERS = max(1, min(8, (os.cpu_count() or 2) - 4))      # models trained at the same time, each on one thread


def nw05_flows(ws, cfg):
    """Flows the classifier is asked about: TCP to a Critical Information Asset, on the port of an encrypted service.
    SMB is left out, because a NetFlow record does not show whether SMB 3 encryption was on."""
    f = evidence_flows(ws.evidence / "ocsf" / "4001_network_activity.jsonl.gz")
    enc = {int(r.port) for r in cfg.services.itertuples() if r.encrypted and r.protocol == "tcp" and APPS.get(int(r.ndpi_id)) in ENCRYPTED}
    f = f[f.dst_asset.isin(cfg.cia_assets) & f.L4_DST_PORT.isin(enc)]
    P = pd.read_csv(ws.evidence / "periods.csv", parse_dates=["start"])
    f = f.assign(period=np.searchsorted(P.start.to_numpy(), pd.to_datetime(f.time_ms, unit="ms").to_numpy(), side="right") - 1)
    f["split"] = f.period.map(P.set_index("period").split)
    return f[f.period >= 0], int((~classifiable(f)).sum())


def flow_metrics(clear, score, fpr=0.001):
    """Flow-level scores. Recall is given at a false-positive rate of `fpr` (threshold taken on the same flows)."""
    neg = np.sort(score[~clear])
    cut = neg[int(np.ceil((1 - fpr) * len(neg))) - 1]
    return {"flows": len(clear), "cleartext": int(clear.sum()), "roc_auc": roc_auc_score(clear, score),
            "pr_auc": average_precision_score(clear, score), f"recall_at_fpr_{fpr:g}": float((score[clear] > cut).mean())}


def flow_level(corpus, test, model, linear, small):
    """Later days of the same two networks, pooled and per network. Within one network no property of the network itself
    can give the application away, so these rows show what the traffic shape alone is worth."""
    rows, clear = [], ~test.app.isin(ENCRYPTED).to_numpy()
    for name, m in (("XGBoost", model), ("XGBoost without timing", small), ("logistic regression", linear)):
        s = m.score(test)
        for scope in ["both networks", *sorted(test.corpus.unique())]:
            k = np.ones(len(test), bool) if scope == "both networks" else test.corpus.eq(scope).to_numpy()
            rows.append({"model": name, "test_flows_from": scope, **flow_metrics(clear[k], s[k]),
                         "application_named_correctly": float((m.application(test[k]) == test.app[k]).mean())})
    return pd.DataFrame(rows)


def other_network(corpus, test):
    """Train on one network and classify another one, with 0 to 300 labelled flows per application of the new network."""
    jobs = [(a, b, n) for a, b in (("cic-ids2018", "unsw-nb15"), ("unsw-nb15", "cic-ids2018")) for n in FEW]

    def one(job):
        a, b, n = job
        extra = corpus[corpus.corpus == b]
        extra = extra[extra.sample(frac=1, random_state=0).groupby("app").cumcount().reindex(extra.index) < n]
        m = FlowClassifier().fit(pd.concat([corpus[corpus.corpus == a], extra], ignore_index=True))
        t = test[test.corpus == b]
        return {"trained_on": a, "tested_on": b, "labelled_flows_per_application": n,
                **flow_metrics(~t.app.isin(ENCRYPTED).to_numpy(), m.score(t), 0.01)}
    with ThreadPoolExecutor(WORKERS) as ex:
        return pd.DataFrame(ex.map(one, jobs))


def nw05_cases(rule, f, score, threshold):
    """Rule determinations of NW-05 plus the classifier's flags. `score` is aligned with the rows of f."""
    n = f[score >= threshold].groupby(["dst_asset", "period"]).size().to_dict()
    out = rule[["criterion", "entity", "period", "determination", "detail"]].copy()
    hits = np.array([n.get(k, 0) for k in zip(out.entity, out.period)])
    out["rule_flags"], out["model_flags"] = out.determination.eq("nonconforming"), hits > 0
    out["determination"] = np.where(out.rule_flags | out.model_flags, "nonconforming", "conforming")
    out["detail"] = [";".join(x for x in (d if isinstance(d, str) else "", f"classifier: {h} flows look like cleartext" if h else "") if x)
                     for d, h in zip(out.detail, hits)]
    return out


def run(ws, seeds=SEEDS):
    cfg = load_config(ws.name)
    out = ws.step(5)
    out.mkdir(parents=True, exist_ok=True)
    corpus = load_corpus(ws.raw / "netflow_corpus" / "corpus.csv")
    f, unclear = nw05_flows(ws, cfg)
    P = pd.read_csv(ws.evidence / "periods.csv")
    weeks = {s: set(P.period[P.split == s]) for s in ("train", "validation", "test")}
    key = pd.read_csv(ws.evidence / "truth" / "answer_key_technical.csv")
    key = key[key.criterion == "NW-05"][["criterion", "entity", "period", "truth"]]
    ref = pd.read_csv(ws.reference)
    rule = ref[ref.criterion == "NW-05"]
    inj = pd.read_csv(ws.evidence / "truth" / "injections.csv", parse_dates=["time"])
    inj = inj[inj.variant == "cleartext_disguised_port"]
    start = pd.read_csv(ws.evidence / "periods.csv", parse_dates=["start"]).start.min()
    disguised = pd.MultiIndex.from_arrays([inj.entity, (inj.time - start).dt.days // 7])
    k_val, k_test = (key[key.period.isin(weeks[s])] for s in ("validation", "test"))
    ok = classifiable(f).to_numpy()

    def threshold(score):
        """Best F1 of rule + classifier on the validation weeks."""
        top = f.assign(score=score).groupby(["dst_asset", "period"]).score.max().to_dict()
        v = align(rule, k_val)
        return best_threshold([top.get(k, -np.inf) for k in zip(v.entity, v.period)], v.truth.eq("nonconforming"),
                              already=v.determination.eq("nonconforming"))

    with ThreadPoolExecutor(WORKERS) as ex:
        models = list(ex.map(lambda s: FlowClassifier(seed=s).fit(corpus), seeds))
    linear = LinearClassifier().fit(corpus)
    rows, dets = [], {"rule": rule}
    for name, seed, m in [("rule", None, None), ("rule + logistic regression", 0, linear),
                          *[("rule + XGBoost", s, m) for s, m in zip(seeds, models)]]:
        th = None
        if m is not None:
            score = np.full(len(f), -np.inf)
            score[ok] = m.score(f[ok])
            th = threshold(score)
            dets[(name, seed)] = nw05_cases(rule, f, score, th)
        d = dets["rule"] if m is None else dets[(name, seed)]
        for split, k in (("validation", k_val), ("test", k_test)):
            hidden = k[pd.MultiIndex.from_arrays([k.entity, k.period]).isin(disguised)]
            r = score_cases(d, k)
            rows.append({"method": name, "seed": seed, "split": split, "threshold": th, **r,
                         "disguised_cases": len(hidden), "disguised_found": score_cases(d, hidden)["tp"]})
        if m is models[0]:
            f["score"], f["flagged"] = score, score >= th
            f["looks_like"] = ""
            f.loc[f.flagged, "looks_like"] = m.application(f[f.flagged]) if f.flagged.any() else []
    res = pd.DataFrame(rows)
    res.to_csv(out / "nw05_metrics_by_run.csv", index=False)
    engine = dets[("rule + XGBoost", seeds[0])]
    engine.to_csv(out / "nw05_determinations.csv", index=False)
    f.loc[f.flagged, ["uid", "period", "src_asset", "dst_asset", "L4_DST_PORT", "score", "looks_like"]] \
        .to_csv(out / "flagged_flows.csv", index=False)
    models[0].booster.save_model(out / "flow_model.json")
    tests = {f"rule + XGBoost vs {b}": mcnemar(engine, dets[k], k_test) for b, k in
             (("rule", "rule"), ("rule + logistic regression", ("rule + logistic regression", 0)))}
    summary = {"training_flows": len(corpus), "training_flows_by_application": corpus.app.value_counts().to_dict(),
               "classified_flows": len(f), "flows_without_enough_data": unclear, "classes": models[0].classes,
               "features": models[0].columns, "rounds": [int(m.booster.best_iteration) + 1 for m in models],
               "threshold_log_odds": float(res[(res.method == "rule + XGBoost")].threshold.iloc[0]),
               "f1_interval_test": f1_interval(engine, k_test), "mcnemar_test_weeks": tests}
    tp = ws.raw / "netflow_test" / "test.csv"
    if tp.exists():
        test = load_corpus(tp)
        small = FlowClassifier([c for c in features(corpus.head(2)).columns if c not in TIMING]).fit(corpus)
        flow_level(corpus, test, models[0], linear, small).to_csv(out / "flow_test_metrics.csv", index=False)
        s = models[0].score(test) >= summary["threshold_log_odds"]
        by = test.assign(flagged=s, named=models[0].application(test) == test.app).groupby(["corpus", "app"])
        by.agg(flows=("app", "size"), flagged_as_cleartext=("flagged", "mean"), named_correctly=("named", "mean")) \
            .reset_index().to_csv(out / "flow_test_by_application.csv", index=False)
        other_network(corpus, test).to_csv(out / "other_network.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return res, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_data_option(ap)
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    res, out = run(workspace(a.data))
    cols = ["precision", "recall", "f1", "mcc", "disguised_cases", "disguised_found"]
    print(res.groupby(["split", "method"], sort=False)[cols].agg("mean").round(3).to_string())
    for n in ("flow_test_metrics", "flow_test_by_application", "other_network"):
        if (out / f"{n}.csv").exists():
            print("\n" + n + "\n" + pd.read_csv(out / f"{n}.csv").round(4).to_string(index=False))
