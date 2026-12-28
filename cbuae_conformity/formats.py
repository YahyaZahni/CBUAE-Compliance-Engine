"""Loaders for the public datasets, in their published file formats.

Expected layout under a raw directory (see README for download links):
  cert/LDAP/YYYY-MM.csv      CERT Insider Threat Test Dataset r6.2 (Lindauer, 2020): monthly directory snapshots
  cert/logon.csv             CERT r6.2 workstation logon/logoff events
  lanl/auth.txt              LANL "Comprehensive, multi-source cyber-security events" (Kent, 2015), auth.txt
  netflow/*.csv              UQ NetFlow v3 datasets (Sarhan et al.; v3 adds flow timestamps)
  netflow_donors/*.csv       labelled NetFlow v3 flows whose statistics planted flows take over (inject.py)
  netflow_corpus/*.csv       labelled NetFlow v3 flows that train the traffic classifier (Step 5)
  iam/                       Institution state not published in any public dataset (simulated, see simulate_state.py)

Only the columns listed in REQUIRED are used; extra columns are ignored, so minor version differences load.
"""
from pathlib import Path

import pandas as pd

REQUIRED = {
    "cert_ldap": ["user_id", "role"],
    "cert_logon": ["id", "date", "user", "pc", "activity"],
    "netflow_v3": ["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "IPV4_SRC_ADDR", "L4_SRC_PORT",
                   "IPV4_DST_ADDR", "L4_DST_PORT", "PROTOCOL", "L7_PROTO", "IN_BYTES", "IN_PKTS",
                   "OUT_BYTES", "OUT_PKTS", "TCP_FLAGS", "FLOW_DURATION_MILLISECONDS"],
}
# NetFlow v3 statistics with no OCSF attribute. They are carried along unchanged (OCSF `unmapped`) for Step 5.
# L7_PROTO, Label and Attack are ground truth and are never among them.
FLOW_STATS = ["DURATION_IN", "DURATION_OUT", "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
              "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES", "NUM_PKTS_256_TO_512_BYTES",
              "NUM_PKTS_512_TO_1024_BYTES", "NUM_PKTS_1024_TO_1514_BYTES",
              "SRC_TO_DST_IAT_MIN", "SRC_TO_DST_IAT_MAX", "SRC_TO_DST_IAT_AVG", "SRC_TO_DST_IAT_STDDEV",
              "DST_TO_SRC_IAT_MIN", "DST_TO_SRC_IAT_MAX", "DST_TO_SRC_IAT_AVG", "DST_TO_SRC_IAT_STDDEV"]
LANL_AUTH_COLS = ["time", "src_user", "dst_user", "src_computer", "dst_computer", "auth_type", "logon_type",
                  "auth_orientation", "outcome"]


def _need(df, kind, path):
    missing = [c for c in REQUIRED[kind] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing} for {kind}")


def load_cert_ldap(ldap_dir: Path) -> pd.DataFrame:
    """Monthly LDAP snapshots -> one row per (month, user). Month taken from the file name YYYY-MM.csv."""
    frames = []
    for p in sorted(Path(ldap_dir).glob("*.csv")):
        df = pd.read_csv(p, dtype=str)
        _need(df, "cert_ldap", p)
        df["month"] = pd.Period(p.stem, freq="M")
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no LDAP files in {ldap_dir}")
    return pd.concat(frames, ignore_index=True)


def people_timeline(ldap: pd.DataFrame) -> pd.DataFrame:
    """Joiners and leavers from monthly snapshots.

    start = first day of the first month the user appears; termination = last day of the last month the user
    appears, if that month is not the final snapshot. The role is the most recent one. The snapshots only date a
    departure to within a month: see departures() for the published CERT data."""
    last_month = ldap.month.max()
    g = ldap.sort_values("month").groupby("user_id")
    out = pd.DataFrame({"first": g.month.min(), "last": g.month.max(), "role": g.role.last()})
    for col in ("employee_name", "department", "functional_unit", "supervisor"):
        if col in ldap.columns:
            out[col] = g[col].last()
    out["start"] = out["first"].dt.start_time
    out["termination"] = out["last"].dt.end_time.dt.normalize().where(out["last"] < last_month)
    return out.drop(columns=["first", "last"]).reset_index()


def departures(people: pd.DataFrame, last_logon: pd.Series) -> pd.Series:
    """Termination dates for the published CERT data. A CERT snapshot shows the directory at the END of its month: a person missing
    from the February file left during February and logs on until then. The departure is therefore dated to the day of
    the last workstation logon, when that falls in the month after the last snapshot that lists the person."""
    last = people.user_id.map(last_logon).dt.normalize()
    within = (last > people.termination) & (last <= people.termination + pd.offsets.MonthEnd(1))
    return people.termination.where(~within, last)


def project_timeline(ldap: pd.DataFrame) -> pd.DataFrame:
    """Project team membership as intervals (identity, project, start, end), from the monthly snapshots. `end` is the last
    day on the team, or empty if the person is still on it in the final snapshot."""
    rows = []
    if "projects" in ldap.columns:
        x = ldap[ldap.projects.fillna("").ne("")].sort_values(["user_id", "month"])
        for u, pr, m in zip(x.user_id, x.projects, x.month):
            if rows and rows[-1][:2] == [u, pr] and rows[-1][3] == m - 1:
                rows[-1][3] = m
            else:
                rows.append([u, pr, m, m])
    last = ldap.month.max()
    return pd.DataFrame([{"identity": f"U:{u}", "project": pr, "start": a.start_time,
                          "end": pd.NaT if b == last else b.end_time.normalize()} for u, pr, a, b in rows],
                        columns=["identity", "project", "start", "end"])


def load_cert_logon(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    _need(df, "cert_logon", path)
    df["time"] = pd.to_datetime(df["date"], format="%m/%d/%Y %H:%M:%S")
    return df


def load_lanl_auth(path: Path, epoch: pd.Timestamp) -> pd.DataFrame:
    """LANL auth.txt has no header; time is seconds from the start of the collection, re-based onto `epoch`."""
    df = pd.read_csv(path, header=None, names=LANL_AUTH_COLS, dtype=str)
    df["time"] = epoch + pd.to_timedelta(df["time"].astype(int), unit="s")
    return df


def load_netflow_v3(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    _need(df, "netflow_v3", path)
    # L7_PROTO is "master.app" in nDPI notation (e.g. 91.126 = TLS.Google); the master protocol is the integer part
    df["ndpi_master"] = df["L7_PROTO"].astype(float).astype(int)
    return df
