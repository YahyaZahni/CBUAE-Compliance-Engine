import gzip
import json

import numpy as np
import pandas as pd
import pytest

from cbuae_conformity.engine import CONFORMING, INSUFFICIENT, NONCONFORMING, findings
from cbuae_conformity.evidence import Coverage


def volumes(weeks=16, per_day=60, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2026-01-05", periods=7 * weeks, freq="D")
    busy = np.where(days.weekday < 5, 1.0, 0.1)
    v = pd.DataFrame({("reference", "workstation"): rng.poisson(200 * busy), ("server", "DATABASE"): rng.poisson(per_day * busy)}, index=days)
    v.columns = pd.MultiIndex.from_tuples(v.columns)
    return v


def test_complete_log_has_no_gap():
    c = Coverage(volumes())
    assert len(c.gaps()) == 0 and c.share("server", "DATABASE", 10) == 1


def test_silent_collector_is_found_and_a_holiday_is_not():
    v = volumes()
    broken, holiday = v.copy(), v.copy()
    broken.iloc[77:82, 1] = 0                                     # Monday to Friday of week 11: only the server log is silent
    holiday.iloc[77:82] = 0                                       # the staff is away: both logs are silent
    c = Coverage(broken)
    marked = np.flatnonzero(c.gap[:, 0])
    assert set(range(77, 82)) <= set(marked)                      # all five days; next to them at most a thin weekend day
    assert all(c.days[d].weekday() >= 5 and 70 <= d < 84 for d in set(marked) - set(range(77, 82)))
    assert c.share("server", "DATABASE", 11) < 0.2 and c.share("server", "DATABASE", 9) == 1
    assert len(Coverage(holiday).gaps()) == 0


def test_gap_detection_does_not_look_ahead():
    """What is known at the end of a week does not change when later weeks are added."""
    v = volumes()
    v.iloc[60:75, 1] = 0
    full, cut = Coverage(v), Coverage(v.iloc[:70])
    assert np.array_equal(full.known[9][:70], cut.known[9])


def test_consecutive_weeks_are_one_finding():
    P = pd.DataFrame({"start": pd.date_range("2026-01-05", periods=6, freq="7D")})
    P["end"] = P.start + pd.Timedelta(days=7) - pd.Timedelta(milliseconds=1)
    det = pd.DataFrame({"criterion": "AC-01", "entity": "U:A", "period": range(6), "confidence": "medium", "checker": "rule", "detail": "x",
                        "determination": [NONCONFORMING, NONCONFORMING, CONFORMING, CONFORMING, NONCONFORMING, NONCONFORMING]})
    f = findings(det, P)
    assert f.weeks.tolist() == [2, 2] and f.open.tolist() == [False, True] and f.days_open.tolist() == [14, 14]
    assert f.finding_id.tolist() == ["AC-01/U:A/2026-01-05", "AC-01/U:A/2026-02-02"]
    assert findings(det[det.period < 5], P.iloc[:5]).finding_id.tolist() == f.finding_id.tolist()     # ids do not depend on later weeks


@pytest.fixture(scope="module")
def determinations(need):
    return pd.read_csv(need(6, "determinations.csv"), keep_default_na=False)


def test_one_determination_per_case(determinations, key):
    assert not determinations.duplicated(["criterion", "entity", "period"]).any()
    assert set(determinations.determination) <= {CONFORMING, NONCONFORMING, INSUFFICIENT}
    m = key.merge(determinations, on=["criterion", "entity", "period"], how="left")
    assert m.determination.notna().all()                          # nothing in the answer key was left out


def test_every_nonconformity_rests_on_records(determinations, need):
    with gzip.open(need(6, "observations.jsonl.gz"), "rt", encoding="utf-8") as fh:
        obs = {(o["criterion"], o["entity"], o["period"]): o["observations"] for o in map(json.loads, fh)}
    bad = determinations[determinations.determination == NONCONFORMING]
    assert all(obs.get(k) for k in zip(bad.criterion, bad.entity, bad.period))
    assert set(bad.confidence) <= {"low", "medium", "high"}
    said = determinations[determinations.determination == INSUFFICIENT]
    assert said.reason.ne("").all() and said.confidence.eq("").all()


def test_engine_does_not_declare_conformity_without_evidence(need):
    t = pd.read_csv(need(6, "outage_test.csv"))
    t = t[t.criterion == "all four"].set_index("engine")
    assert t.conforming_without_evidence["checks its logs"] == 0 < t.conforming_without_evidence["trusts its logs"]
    assert t.right["checks its logs"] > 0.99
