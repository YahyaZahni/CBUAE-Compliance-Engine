"""Step 7 command line: is continuous assessment more accurate and faster than a periodic audit? (main question, RQ4)

  python -m cbuae_conformity.step7 [--data public]

The same evidence is replayed week by week through four systems:
  engine            Steps 3 to 6: Rego rules, GNN, traffic classifier, insufficient-evidence logic, every week
  rules only        the same Rego rules every week, without the graph and network models. An approved entitlement passes,
                    and a flow is judged by its port
  quarterly audit   the same rules on a snapshot at the end of each quarter (weeks 13 and 26). Until the next audit its
                    findings are what the institution knows
  audit, look-back  a stronger audit that replays all weeks of the quarter at its end: it finds what the weekly rules find,
                    but only then

Two views of the result
  accuracy          what does each system say about every entity in every test week? Precision, recall, F1, MCC per
                    criterion; McNemar's test against the engine
  time              every nonconformity in the answer key is one episode (consecutive weeks). When did each system first
                    report it? Median time, share found within 7, 30 and 90 days, and the days on which a nonconformity
                    existed without the system knowing. Every episode sees at least one audit, because the last audit is
                    at the end of the window. Criteria decided by rules use all 26 weeks; AC-06 and NW-05 use episodes that
                    began in the test weeks, because model thresholds were set on earlier weeks.
"""
import argparse
import json

import numpy as np
import pandas as pd

from .config import add_data_option, load_config, workspace
from .engine import NONCONFORMING, findings
from .metrics import CASE, f1_interval, mcnemar, rates, score_cases

SYSTEMS = ["engine", "rules only", "quarterly audit", "audit, look-back"]
MODEL_BASED = ["AC-06", "NW-05"]


def rule_only(ws, key):
    """Rego determinations. AC-06 has no rule of its own: an approved entitlement is accepted."""
    ref = pd.read_csv(ws.reference)[CASE + ["determination"]]
    ac06 = key.loc[key.criterion == "AC-06", CASE].assign(determination="conforming")
    return pd.concat([ref, ac06], ignore_index=True)


def audit(weekly, key, every, look_back):
    """What the institution knows each week if the rules are only run every `every` weeks. A snapshot audit carries its
    verdicts forward until the next one; before the first audit nothing is known. The look-back audit also reports
    violations of the past quarter that have ended, so an entity stays flagged until the next audit."""
    last = key.period.max()
    dates = list(range(every - 1, last + 1, every))
    parts = []
    for n, d in enumerate(dates):
        until = dates[n + 1] - 1 if n + 1 < len(dates) else last
        w = weekly[(weekly.period > d - every) & (weekly.period <= d)] if look_back else weekly[weekly.period == d]
        bad = w[w.determination == NONCONFORMING].groupby(["criterion", "entity"]).size()
        k = key[(key.period >= d) & (key.period <= until)]
        hit = pd.MultiIndex.from_frame(k[["criterion", "entity"]]).isin(bad.index)
        parts.append(k[CASE].assign(determination=np.where(hit, NONCONFORMING, "conforming")))
    return pd.concat(parts, ignore_index=True), dates


def episodes(key, injections, P):
    """Consecutive nonconforming weeks of one entity are one episode. It starts when the violation was planted, or, for a
    side effect, at the start of its first week; it ends with its last week."""
    e = findings(key.rename(columns={"truth": "determination"}).assign(confidence="", checker=""), P)
    e = e.rename(columns={"finding_id": "episode"})[["episode", "criterion", "entity", "first_week", "last_week", "weeks"]]
    e["start"], e["end"] = e.first_week.map(P.start), e.last_week.map(P.end)
    t = injections[["criterion", "entity", "time"]].merge(e, on=["criterion", "entity"])
    t = t[(t.time >= t.start) & (t.time < t.start + pd.Timedelta(days=7))].groupby("episode").time.min()
    e["start"] = e.episode.map(t).fillna(e.start)
    return e


def reported(e, weekly_bad, P, audits=None, every=None, look_back=False):
    """End of the week in which a system first reported the episode (NaT = never)."""
    out = []
    for r in e.itertuples():
        weeks = weekly_bad.get((r.criterion, r.entity), ())
        if audits is None:
            hit = [w for w in weeks if r.first_week <= w <= r.last_week]
        elif look_back:
            hit = [d for d in audits if any(max(r.first_week, d - every + 1) <= w <= min(r.last_week, d) for w in weeks)]
        else:
            hit = [d for d in audits if r.first_week <= d <= r.last_week and d in weeks]
        out.append(P.end[min(hit)] if hit else pd.NaT)
    return pd.Series(out, index=e.index, dtype="datetime64[ns]")


def strict_ac06(ws):
    """The other rule one could write for AC-06: every entitlement outside the role baseline is a violation, approved or not."""
    outside = pd.read_csv(ws.step(4) / "ac06_entitlement_scores.csv")[["identity", "period"]].drop_duplicates()
    outside = pd.MultiIndex.from_frame(outside)
    d = pd.read_csv(ws.step(4) / "ac06_determinations.csv")
    bad = pd.MultiIndex.from_frame(d[["entity", "period"]]).isin(outside) | d.detail.fillna("").str.contains("conflicts")
    return d[CASE].assign(determination=np.where(bad, NONCONFORMING, "conforming"))


def run(ws):
    out = ws.step(7)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ws.name)
    every = cfg.settings["audit_every_weeks"]
    P = pd.read_csv(ws.evidence / "periods.csv", parse_dates=["start", "end"]).set_index("period")
    key = pd.read_csv(ws.evidence / "truth" / "answer_key_technical.csv")
    inj = pd.read_csv(ws.evidence / "truth" / "injections.csv", parse_dates=["time"])
    eng = pd.read_csv(ws.step(6) / "determinations.csv")
    eng = eng[eng.criterion.isin(key.criterion.unique())]
    weekly = rule_only(ws, key)
    snapshot, dates = audit(weekly, key, every, False)
    replay, _ = audit(weekly, key, every, True)
    says = dict(zip(SYSTEMS, (eng, weekly, snapshot, replay)))

    # ---- accuracy on the test weeks
    test = key[key.split == "test"]
    k = test[CASE + ["truth"]]
    rows = []
    for name, d in says.items():
        per = [{"system": name, "criterion": c, **score_cases(d, g)} for c, g in k.groupby("criterion")]
        total = {x: sum(r[x] for r in per) for x in ("tp", "fp", "fn", "tn", "cases", "cases_not_assessed")}
        lo, hi = f1_interval(d, k)
        fp = findings(d[d.period.isin(k.period.unique())].merge(k[k.truth == "conforming"][CASE], on=CASE).assign(confidence="", checker="", detail=""), P)
        rows += per + [{"system": name, "criterion": "all", **total, **{a: float(b) for a, b in rates(*(total[x] for x in ("tp", "fp", "fn", "tn"))).items()},
                        "f1_low": lo, "f1_high": hi, "mean_f1_over_criteria": float(np.mean([r["f1"] for r in per])),
                        "incorrect_findings_to_clear": len(fp)}]
    rows.append({"system": "rules only, strict", "criterion": "AC-06", **score_cases(strict_ac06(ws), k[k.criterion == "AC-06"])})
    acc = pd.DataFrame(rows)
    acc.to_csv(out / "accuracy_test_weeks.csv", index=False)
    tests = pd.DataFrame([{"comparison": f"engine vs {s}", "criteria": c, **mcnemar(eng, says[s], g)} for s in SYSTEMS[1:]
                          for c, g in (("all", k), *((c, k[k.criterion == c]) for c in MODEL_BASED))])
    tests.to_csv(out / "mcnemar.csv", index=False)

    # ---- time to identify
    e = episodes(key, inj, P)
    first_test = P.index[P.split == "test"].min()
    e = e[~e.criterion.isin(MODEL_BASED) | (e.first_week >= first_test)].reset_index(drop=True)
    grid, curve, time_rows = (7, 30, 90), [], []
    for name in SYSTEMS:
        d = says[name] if name in SYSTEMS[:2] else weekly
        bad = d[d.determination == NONCONFORMING].groupby(["criterion", "entity"]).period.agg(set).to_dict()
        t = reported(e, bad, P, None if name in SYSTEMS[:2] else dates, every, name == "audit, look-back")
        days = (t - e.start) / pd.Timedelta(days=1)
        # days on which the violation existed and the system had not reported it yet
        blind = (np.minimum(t.fillna(pd.Timestamp.max), e.end) - e.start) / pd.Timedelta(days=1)
        e[f"{name}: days to report"], e[f"{name}: blind days"] = days.round(2), blind.round(2)
        for scope, m in (("all", np.ones(len(e), bool)), ("rules decide", ~e.criterion.isin(MODEL_BASED)), ("models needed", e.criterion.isin(MODEL_BASED))):
            m = np.asarray(m, bool)
            time_rows.append({"system": name, "criteria": scope, "nonconformities": int(m.sum()), "reported": int(days[m].notna().sum()),
                              "median_days_to_report": days[m].median(), **{f"found_within_{g}_days": float((days[m] <= g).mean()) for g in grid},
                              "nonconformity_days": float(((e.end - e.start) / pd.Timedelta(days=1))[m].sum()), "blind_days": float(blind[m].sum())})
            curve += [{"system": name, "criteria": scope, "day": g, "share_found": float((days[m] <= g).mean())} for g in range(0, 121)]
    timing = pd.DataFrame(time_rows)
    timing["blind_share"] = timing.blind_days / timing.nonconformity_days
    timing.to_csv(out / "time_to_identify.csv", index=False)
    pd.DataFrame(curve).to_csv(out / "time_to_identify_curve.csv", index=False)
    e.to_csv(out / "episodes.csv", index=False)
    by = e.groupby("criterion")[[f"{s}: blind days" for s in SYSTEMS]].sum().round(0)
    by.insert(0, "nonconformities", e.groupby("criterion").size())
    by.to_csv(out / "blind_days_by_criterion.csv")
    # open nonconformities per week: what exists, and what each system knows
    rows = []
    for w in P.index:
        now = key[(key.period == w) & (key.truth == NONCONFORMING)]
        rows.append({"week": w, "exist": len(now), **{s: int(now.merge(d[(d.period == w) & (d.determination == NONCONFORMING)], on=CASE).shape[0])
                                                     for s, d in says.items()}})
    pd.DataFrame(rows).to_csv(out / "open_nonconformities_per_week.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"audit_weeks": [int(d) + 1 for d in dates], "test_weeks": [int(first_test) + 1, int(P.index.max()) + 1],
                                                  "episodes": len(e)}, indent=2), encoding="utf-8")
    return acc, tests, timing, by


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_data_option(ap)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    acc, tests, timing, by = run(workspace(ap.parse_args().data))
    c = acc[acc.criterion != "all"].pivot(index="criterion", columns="system", values="f1")
    print("F1 by criterion, test weeks\n", c.round(3).to_string())
    print("\n", acc[acc.criterion == "all"].drop(columns=["criterion"]).round(3).to_string(index=False))
    print("\n", tests.round(5).to_string(index=False))
    print("\n", timing.round(2).to_string(index=False))
    print("\n", by.to_string())
