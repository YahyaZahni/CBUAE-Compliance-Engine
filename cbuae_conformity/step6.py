"""Step 6 command line: one determination per requirement, entity and period, with insufficient evidence where it belongs.

  python -m cbuae_conformity.step6 [--data public]

1. Assesses the institution on its complete evidence: determinations.csv, findings.csv, observations.jsonl.gz and
   scoreboard.csv (per requirement: share of in-scope entities in conformity, days open).
2. Tests the insufficient-evidence logic. Six collection failures (settings.yaml, outages) are planted by deleting events
   from the evidence; the answer key still holds the truth. A naive engine that trusts its logs is compared with the engine
   that checks them: how often does each declare conformity that is not there, or report a violation that is not one?
3. Checks the confidence levels: are high-confidence findings right more often than low-confidence ones?
"""
import argparse
import json

import pandas as pd

from . import engine
from .config import ROOT, add_data_option, workspace
from .engine import CONFORMING, INSUFFICIENT, NONCONFORMING
from .metrics import CASE
from .ocsf import gz_writer
from .rule_input import lost_in

LOG = {"AC-05": "server", "AC-08": "server", "NW-04": "flow", "NW-05": "flow"}      # criteria judged from a log


def expected_determinations(ws, full, left, key):
    """The right verdict for every answer-key case when only the evidence left by the outages is available: the truth where
    the evidence still shows it, insufficient evidence where a verdict would rest on deleted records. Uses what was really
    deleted, not what the engine detected."""
    cfg, start = full.cfg, full.view.data_start
    zone, outages = cfg.asset_zone, cfg.settings["outages"]
    use = full.view.auth[(full.view.auth.type == 3) & full.view.auth.ok]
    events = {"server": pd.DataFrame({"t": use.t, "zone": use.dst.map(zone)}),
              "flow": full.view.flows[full.view.flows.dst != "EXTERNAL"][["t", "dst_zone"]].rename(columns={"dst_zone": "zone"})}
    for log, e in events.items():
        e["lost"] = lost_in(log, e.t, e.zone, outages, start)
    ends = {i["period"]["id"]: i["period"]["end"] for i in full.inputs}
    memo = {}

    def broken(log, z, p, days):
        if (log, z, p, days) not in memo:
            e = events[log]
            w = e[(e.zone == z) & (e.t <= ends[p]) & (e.t > ends[p] - days * engine.DAY)]
            memo[(log, z, p, days)] = len(w) > 0 and w.lost.mean() > 1 - cfg.settings["evidence"]["min_log_coverage"]
        return memo[(log, z, p, days)]
    label = pd.read_csv(ws.evidence / "truth" / "flow_application_labels.csv").set_index("uid")
    f = left.view.flows[left.view.flows.dst.isin(cfg.cia_assets)]
    f = f[f.uid.map(label.cleartext).astype(bool)]
    week = pd.Timedelta(weeks=1)
    seen = {("NW-05", a, int((pd.Timestamp(t, unit="ms") - start) // week)) for a, t in zip(f.dst, f.t)}
    r = left.by_rule[left.by_rule.determination == NONCONFORMING]
    seen |= {(c, e, p) for c, e, p in zip(r.criterion, r.entity, r.period) if c in ("AC-05", "AC-08", "NW-04")}
    cia = sorted({zone[a] for a in cfg.cia_assets})

    def verdict(c, e, p, truth, detail):
        if c not in LOG:
            return truth
        if c == "AC-05":                                  # the finding is an absence: what is seen speaks for conformity
            if (c, e, p) not in seen:
                return CONFORMING
            ents = [x for x in str(detail).split(";") if x in cfg.ent_asset] if truth == NONCONFORMING else []
            if any(not broken("server", zone[cfg.ent_asset[x]], p, 90) for x in ents):
                return NONCONFORMING
            return INSUFFICIENT if ents or any(broken("server", z, p, 90) for z in set(zone.values())) else truth
        if (c, e, p) in seen:
            return NONCONFORMING
        return INSUFFICIENT if any(broken(LOG[c], z, p, 7) for z in (cia if c == "AC-08" else [zone[e]])) else truth
    return key.assign(expected=[verdict(*x) for x in zip(key.criterion, key.entity, key.period, key.truth, key.detail)])


def outage_test(expected, engines):
    rows = []
    for name, a in engines.items():
        m = expected.merge(a.determinations[CASE + ["determination"]], on=CASE, how="left")
        m["determination"] = m.determination.fillna("not assessed")
        for c, g in [("all four", m), *m.groupby("criterion")]:
            t, x, d = g.truth, g.expected, g.determination
            rows.append({"engine": name, "criterion": c, "cases": len(g), "right": float((d == x).mean()),
                         "conforming_although_violated": int(((t == NONCONFORMING) & (d == CONFORMING)).sum()),
                         "violated_although_conforming": int(((t == CONFORMING) & (d == NONCONFORMING)).sum()),
                         "conforming_without_evidence": int(((x == INSUFFICIENT) & (d == CONFORMING)).sum()),
                         "should_be_insufficient": int((x == INSUFFICIENT).sum()), "said_insufficient": int((d == INSUFFICIENT).sum()),
                         "both": int(((x == INSUFFICIENT) & (d == INSUFFICIENT)).sum()), "silent": int((d == "not assessed").sum())})
    return pd.DataFrame(rows)


def confidence_test(det, key):
    """Share of findings that are right, by confidence level (test weeks)."""
    m = det[det.determination == NONCONFORMING].merge(key[CASE + ["truth"]], on=CASE)
    m["right"] = m.truth == NONCONFORMING
    g = m.groupby("confidence").agg(findings=("right", "size"), entities=("entity", "nunique"), right=("right", "mean"),
                                    criteria=("criterion", lambda s: ", ".join(sorted(set(s)))))
    return g.reindex([x for x in engine.LEVELS if x in g.index]).reset_index()


def run(ws):
    out = ws.step(6)
    out.mkdir(parents=True, exist_ok=True)
    P = pd.read_csv(ws.evidence / "periods.csv", parse_dates=["start", "end"]).set_index("period")
    key = pd.read_csv(ws.evidence / "truth" / "answer_key_technical.csv")
    criteria = {c["id"]: c for c in json.loads((ROOT / "catalogue" / "criteria.json").read_text(encoding="utf-8"))["criteria"]}

    full = engine.check(ws)
    a = engine.assess(full)
    policy, policy_obs = engine.policy_determinations(P.index)
    det = pd.concat([a.determinations, policy], ignore_index=True)
    found = engine.findings(det, P)
    det.to_csv(out / "determinations.csv", index=False)
    found.to_csv(out / "findings.csv", index=False)
    with gz_writer(out / "observations.jsonl.gz") as fh:
        for (c, e, p), obs in {**a.observations, **policy_obs}.items():
            fh.write(json.dumps({"criterion": c, "entity": e, "period": int(p), "observations": obs}) + "\n")
    board = engine.scoreboard(det, found, criteria, P.index.max())
    board.to_csv(out / "scoreboard.csv", index=False)
    calibration = confidence_test(a.determinations, key[key.split == "test"])
    calibration.to_csv(out / "confidence_levels.csv", index=False)
    in_key = a.determinations.merge(key[CASE], on=CASE)
    false_alarms = int((in_key.determination == INSUFFICIENT).sum())

    left = engine.check(ws, full.cfg.settings["outages"])
    gaps = left.coverage.gaps()
    gaps.to_csv(out / "detected_gaps.csv", index=False)
    logged = key[key.criterion.isin(LOG)]
    expected = expected_determinations(ws, full, left, logged)
    expected.to_csv(ws.evidence / "truth" / "expected_determinations_with_outages.csv", index=False)
    test = outage_test(expected, {"trusts its logs": engine.assess(left, sufficiency=False), "checks its logs": engine.assess(left)})
    test.to_csv(out / "outage_test.csv", index=False)
    summary = {"determinations": det.determination.value_counts().to_dict(), "findings": len(found), "open_findings": int(found.open.sum()),
               "gaps_reported_on_complete_evidence": len(full.coverage.gaps()), "insufficient_on_complete_evidence_answer_key_cases": false_alarms,
               "gaps_reported_with_outages": len(gaps)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary, board, calibration, gaps, test


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_data_option(ap)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    summary, board, calibration, gaps, test = run(workspace(ap.parse_args().data))
    print(json.dumps(summary, indent=2))
    print(board.drop(columns=["title"]).round(3).to_string(index=False))
    print("\n", calibration.round(3).to_string(index=False))
    print("\n", gaps.to_string(index=False))
    print("\n", test.round(3).to_string(index=False))
