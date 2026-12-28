import pandas as pd

from cbuae_conformity.step7 import audit, episodes, reported

P = pd.DataFrame({"start": pd.date_range("2026-01-05", periods=8, freq="7D")})
P["end"] = P.start + pd.Timedelta(days=7) - pd.Timedelta(milliseconds=1)


def table(weeks, column):
    """Entity A is nonconforming in `weeks`, entity B never."""
    return pd.DataFrame([{"criterion": "X", "entity": e, "period": p, "detail": "", column: "nonconforming" if e == "A" and p in weeks else "conforming"}
                         for e in "AB" for p in range(8)])


def says(det):
    return det[(det.entity == "A") & (det.determination == "nonconforming")].period.tolist()


def test_snapshot_audit_sees_only_the_audit_date():
    key = table([1, 2, 3], "truth").assign(split="test")
    d, dates = audit(table([1, 2, 3], "determination"), key, 4, False)
    assert dates == [3, 7] and says(d) == [3, 4, 5, 6]            # reported in week 3, carried forward until the next audit
    d, _ = audit(table([1, 2], "determination"), key, 4, False)
    assert says(d) == []                                          # over before the audit: never seen
    d, _ = audit(table([1, 2], "determination"), key, 4, True)
    assert says(d) == [3, 4, 5, 6]                                # the look-back audit finds it, but only then


def test_time_to_identify():
    key = table([1, 2, 5, 6, 7], "truth")
    inj = pd.DataFrame({"criterion": ["X"], "entity": ["A"], "time": [pd.Timestamp("2026-01-14 12:00")]})
    e = episodes(key, inj, P)
    assert e[["first_week", "last_week"]].values.tolist() == [[1, 2], [5, 7]]
    assert e.start.tolist() == [pd.Timestamp("2026-01-14 12:00"), P.start[5]]     # planted time if known, else start of the week
    bad = {("X", "A"): {1, 2, 5, 6, 7}}
    weekly = reported(e, bad, P)
    snapshot, replay = (reported(e, bad, P, [3, 7], 4, b) for b in (False, True))
    assert weekly.tolist() == [P.end[1], P.end[5]]
    assert snapshot.isna().tolist() == [True, False] and snapshot[1] == P.end[7]
    assert replay.tolist() == [P.end[3], P.end[7]]
