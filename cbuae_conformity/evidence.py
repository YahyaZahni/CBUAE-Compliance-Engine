"""Step 6: is the evidence complete enough for a verdict?

A verdict that rests on something SEEN (a logon without entitlement, a Telnet flow) stands even if part of the log is
missing. A verdict that rests on something NOT seen (no such logon this week, no use for 90 days) is only worth as much as
the log is complete. This module finds the days on which a log failed to deliver and turns them into a coverage figure for
any window.

A failed collector does not announce itself; the log just goes quiet. But a log is also quiet on a holiday. The two are
told apart with an independent log: on a holiday the workstation logons drop as well, after a collector failure they do
not. Expected volumes come from the same weekday of the preceding weeks, so nothing later than the assessed week is used.
"""
import numpy as np
import pandas as pd
from scipy.stats import poisson

HISTORY = 8                       # weeks of the same weekday that give a day's expected volume
CALIBRATION = 4                   # the first weeks have no history: they are compared with each other
WINDOWS = (1, 2, 3, 5, 7, 14)     # a thin log needs several quiet days before the silence means anything
QUIET, CHANCE = 0.25, 1e-4        # a gap: under a quarter of the expected volume, and that improbable by chance


def daily_volumes(view, cfg):
    """Events per day: one column per (log, destination zone), and the workstation logons as the independent reference."""
    days = pd.date_range(view.P.start.min(), view.P.end.max().normalize(), freq="D")
    use = view.auth[(view.auth.type == 3) & view.auth.ok]
    parts = {("reference", "workstation"): view.auth.t[view.auth.type != 3]}
    zones = sorted(set(cfg.assets.zone))
    of = use.dst.map(cfg.asset_zone)
    for z in zones:
        parts[("server", z)] = use.t[of == z]
        if view.flows is not None:
            parts[("flow", z)] = view.flows.t[(view.flows.dst_zone == z) & (view.flows.dst != "EXTERNAL")]
    n = {k: pd.to_datetime(t, unit="ms").dt.normalize().value_counts().reindex(days, fill_value=0) for k, t in parts.items()}
    return pd.DataFrame(n)


class Coverage:
    """Which days each log failed to deliver, as known at the end of each week."""

    def __init__(self, volumes: pd.DataFrame):
        self.volumes, self.days = volumes, volumes.index
        self.streams = [c for c in volumes.columns if c[0] != "reference"]
        v = volumes[self.streams].to_numpy(float)
        ref = volumes[("reference", "workstation")].to_numpy(float)
        n, weeks = len(v), len(v) // 7
        self.expected, self.gap = np.zeros_like(v), np.zeros_like(v, bool)
        self.known = []                                                    # state of self.gap at the end of each week
        for w in range(weeks):
            for d in range(7 * w, 7 * w + 7):
                past = range(d % 7, 7 * CALIBRATION, 7) if w < CALIBRATION else range(d - 7 * min(HISTORY, w), d, 7)
                past = np.array([p for p in past if p < n])
                normal = np.median(ref[past])
                busy = min(ref[d] / normal, 1.5) if normal >= 20 else 1.0   # holidays and other quiet days of the staff
                for s in range(v.shape[1]):
                    ok = past[~self.gap[past, s]]
                    self.expected[d, s] = np.median(v[ok if len(ok) else past, s]) * busy
            for length in WINDOWS:
                for last in range(7 * w, 7 * w + 7):
                    first = last - length + 1
                    if first >= 0:
                        seen, due = v[first:last + 1].sum(0), self.expected[first:last + 1].sum(0)
                        quiet = (seen < QUIET * due) & (poisson.cdf(seen, 0.6 * due) < CHANCE)
                        silent = v[first:last + 1] <= 0.5 * self.expected[first:last + 1]     # not the good days at its edges
                        self.gap[first:last + 1] |= quiet & silent
            self.known.append(self.gap.copy())

    def share(self, log, zone, period, days=7):
        """Share of the expected volume of the last `days` days, up to the end of the period, that the log delivered."""
        s = self.streams.index((log, zone))
        end = 7 * (period + 1)
        a = slice(max(0, end - days), end)
        due = self.expected[a, s]
        return 1.0 if due.sum() == 0 else float(1 - (due * self.known[period][a, s]).sum() / due.sum())

    def gaps(self):
        """Every gap as (log, zone, first day, last day)."""
        rows = []
        for s, (log, zone) in enumerate(self.streams):
            g = np.flatnonzero(self.gap[:, s])
            for run in np.split(g, np.flatnonzero(np.diff(g) > 1) + 1):
                run = run[np.cumsum(self.expected[run, s]) > 0]             # days without expected events do not open or
                run = run[np.cumsum(self.expected[run, s][::-1])[::-1] > 0]  # close a gap
                if len(run):
                    rows.append({"log": log, "zone": zone, "first_day": self.days[run[0]].date(), "last_day": self.days[run[-1]].date(),
                                 "days": len(run)})
        return pd.DataFrame(rows, columns=["log", "zone", "first_day", "last_day", "days"])
