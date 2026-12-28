"""The built-in SAMPLE institution: small, fully synthetic, in the exact file formats of the public datasets.

Purpose: exercise every step end to end without downloading anything, and give a test fixture with fully known ground
truth. Its people, workdays and flow statistics are invented, so results on it show that the engine works, not how
well its models perform; performance is measured on the public composition (prepare_public.py).

Writes, under the target raw directory:
  cert/LDAP/YYYY-MM.csv, cert/logon.csv   CERT r6.2 formats
  lanl/auth.txt                           LANL auth.txt format, server authentications
  netflow/, netflow_donors/, netflow_corpus/   UQ NetFlow v3 column names: evidence, flows for planting, training corpus
  iam/*.csv, crosswalk/*.csv              simulated institution state and entity resolution tables
"""
import string
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from .compose import STAT_COLS, write_institution
from .config import Config, renew
from .formats import people_timeline, project_timeline

ROLE_WEIGHTS = {"Teller": 14, "PaymentsOfficer": 12, "PaymentsSupervisor": 5, "Accountant": 12, "FinanceManager": 4,
                "LoanOfficer": 12, "CreditManager": 4, "Trader": 8, "SettlementOfficer": 6, "RelationshipManager": 20,
                "HRSpecialist": 5, "ITAdmin": 6, "DBAdmin": 3, "NetworkEngineer": 3, "Developer": 10,
                "ChangeManager": 2, "Auditor": 4, "ComplianceOfficer": 5}
# Rough traffic shape per nDPI application: median packets sent and received, median duration in ms, and the share of
# packets per size class (up to 128, 256, 512, 1024, 1514 bytes) sent and received. Invented, but with the character
# of the protocol: TLS sends large records, Telnet and FTP control short lines, SMTP pushes data one way.
PROFILES = {91: (13, 14, 6000, (.58, .12, .20, .06, .04), (.34, .05, .10, .08, .43)),   # TLS
            92: (23, 22, 400, (.60, .20, .12, .06, .02), (.50, .22, .14, .08, .06)),    # SSH
            88: (12, 10, 2800, (.55, .15, .20, .08, .02), (.45, .15, .20, .12, .08)),   # RDP
            41: (9, 8, 1000, (.40, .35, .20, .03, .02), (.40, .30, .20, .05, .05)),     # SMB 2/3
            7: (7, 8, 900, (.62, .02, .28, .06, .02), (.42, .02, .06, .08, .42)),       # HTTP
            1: (22, 24, 350, (.98, .02, 0, 0, 0), (.93, .06, .01, 0, 0)),               # FTP control
            3: (50, 42, 260, (.24, .02, .02, .04, .68), (.98, .02, 0, 0, 0)),           # SMTP
            4: (60, 62, 800, (.98, .01, .01, 0, 0), (.76, .10, .08, .04, .02)),         # IMAP
            77: (30, 28, 20000, (1, 0, 0, 0, 0), (.96, .03, .01, 0, 0)),                # Telnet
            5: (1, 1, 5, (1, 0, 0, 0, 0), (.5, .5, 0, 0, 0)), 17: (2, 0, 1, (.2, .5, .3, 0, 0), (1, 0, 0, 0, 0))}  # DNS, syslog
UDP = {5, 17}
BINS = np.array([[52, 128], [129, 256], [257, 512], [513, 1024], [1025, 1500]])
CLASSIFIED = [91, 92, 88, 7, 1, 3, 4, 77]     # applications in the synthetic training corpus


def synthetic_flows(ndpi, n, rng):
    """n flows of one application with NetFlow v3 statistics (columns compose.STAT_COLS)."""
    pk_out, pk_in, dur, p_out, p_in = PROFILES[ndpi]
    f, sizes = pd.DataFrame(index=range(n)), []
    for name, med, p in (("IN", pk_out, p_out), ("OUT", pk_in, p_in)):       # NetFlow "IN" = client to server
        k = np.maximum(med if ndpi in UDP else 4, np.rint(rng.lognormal(np.log(max(med, 1)), 0 if ndpi in UDP else 0.5, n))).astype(int) \
            if med else np.zeros(n, int)
        counts = rng.multinomial(k, np.array(p) / sum(p))
        mean = rng.uniform(BINS[:, 0], BINS[:, 1], (n, 5))                    # mean size of this flow's packets per class
        f[f"{name}_PKTS"], f[f"{name}_BYTES"] = k, np.rint((counts * mean).sum(1)).astype(int)
        sizes.append((counts, mean))
    counts = sizes[0][0] + sizes[1][0]
    biggest = np.maximum(np.where(sizes[0][0] > 0, sizes[0][1], 0).max(1), np.where(sizes[1][0] > 0, sizes[1][1], 0).max(1))
    f["LONGEST_FLOW_PKT"] = f["MAX_IP_PKT_LEN"] = np.rint(biggest).astype(int)
    f["SHORTEST_FLOW_PKT"] = f["MIN_IP_PKT_LEN"] = rng.integers(40, 61, n)
    for i, c in enumerate(["UP_TO_128", "128_TO_256", "256_TO_512", "512_TO_1024", "1024_TO_1514"]):
        f[f"NUM_PKTS_{c}_BYTES"] = counts[:, i]
    d = np.maximum(1, rng.gamma(2.0, dur / 2, n)).astype(int)
    f["FLOW_DURATION_MILLISECONDS"] = f["DURATION_IN"] = d
    f["DURATION_OUT"] = np.where(f.OUT_PKTS > 0, np.maximum(0, d - rng.integers(0, 5, n)), 0)
    for side, k in (("SRC_TO_DST", f.IN_PKTS), ("DST_TO_SRC", f.OUT_PKTS)):
        avg = d / np.maximum(k - 1, 1) * (k > 1)
        f[f"{side}_IAT_AVG"], f[f"{side}_IAT_MIN"] = np.rint(avg).astype(int), np.rint(avg * rng.uniform(0, 0.1, n)).astype(int)
        f[f"{side}_IAT_MAX"] = np.rint(np.minimum(avg * rng.uniform(1, 5, n), d)).astype(int)
        f[f"{side}_IAT_STDDEV"] = np.rint(avg * rng.uniform(0.3, 1.5, n)).astype(int)
    f["TCP_FLAGS"] = 0 if ndpi in UDP else 27
    f["L4_SRC_PORT"] = rng.integers(49152, 65535, n)
    return f[STAT_COLS]


def labelled(ndpis, n, rng, day):
    """Labelled synthetic flows in the NetFlow v3 layout, for planting and for training."""
    parts = []
    for a in ndpis:
        port = {91: 443, 92: 22, 88: 3389, 7: 80, 1: 21, 3: 25, 4: 143, 77: 23}[a]
        f = synthetic_flows(a, n, rng).assign(IPV4_SRC_ADDR="192.0.2.1", IPV4_DST_ADDR="192.0.2.2", L4_DST_PORT=port,
                                              PROTOCOL=6, L7_PROTO=float(a), corpus="synthetic")
        f["FLOW_START_MILLISECONDS"] = int(day.value // 10**6) + rng.integers(0, 86_400_000, n)
        f["FLOW_END_MILLISECONDS"] = f.FLOW_START_MILLISECONDS + f.FLOW_DURATION_MILLISECONDS
        parts.append(f)
    return pd.concat(parts, ignore_index=True)


def sample_people(cfg: Config, rng, start, end):
    """One row per person: role, first and last month employed, and the project team in each month (if any)."""
    n = cfg.institution["people"]
    roles = list(ROLE_WEIGHTS)
    w = np.array(list(ROLE_WEIGHTS.values()), float)
    months = pd.period_range(start, end - pd.Timedelta(days=1), freq="M")
    ids, rows = set(), []
    while len(ids) < n:
        ids.add("".join(rng.choice(list(string.ascii_uppercase), 3)) + f"{int(rng.integers(0, 10000)):04d}")
    for i, uid in enumerate(sorted(ids)):
        role = roles[i % len(roles)] if i < len(roles) else rng.choice(roles, p=w / w.sum())
        first, last = months[0], months[-1]
        r = rng.random()
        if r < 0.08:
            first = months[int(rng.integers(1, len(months) - 1))]          # joiner
        elif r < 0.20:
            last = months[int(rng.integers(0, len(months) - 1))]           # leaver
        team = [""] * len(months)
        if rng.random() < 0.25:                                            # on a cross-functional project for some months
            a = int(rng.integers(0, len(months) - 1))
            b = int(rng.integers(a + 2, len(months) + 1))
            team[a:b] = [f"Project {int(rng.integers(cfg.institution['projects']))}"] * (b - a)
        rows.append({"user_id": uid, "employee_name": f"Employee {uid}", "role": role, "first": first, "last": last,
                     "functional_unit": cfg.role_function[role], "department": cfg.role_function[role], "team_by_month": team})
    return pd.DataFrame(rows), months


def write_sample(raw: Path, cfg: Config):
    renew(raw, "Synthetic sample in public-dataset formats for a fictional institution. For pipeline verification only; "
               "do not report model performance on it.")
    s = cfg.institution
    rng = np.random.default_rng(s["seed"])
    start = pd.Timestamp(s["start"])
    end = start + pd.Timedelta(weeks=s["weeks"])
    who, months = sample_people(cfg, rng, start, end)
    who["pc"] = [f"PC-{int(x):04d}" for x in rng.choice(9000, len(who), replace=False) + 1000]
    (raw / "cert" / "LDAP").mkdir(parents=True)                            # monthly directory snapshots
    ldap = []
    for k, m in enumerate(months):
        cur = who[(who["first"] <= m) & (who["last"] >= m)]
        out = cur.assign(email=cur.user_id + "@example-lfi.test", projects=cur.team_by_month.str[k], business_unit="1", team="1",
                         supervisor="")[["employee_name", "user_id", "email", "role", "projects", "business_unit",
                                         "functional_unit", "department", "team", "supervisor"]]
        out.to_csv(raw / "cert" / "LDAP" / f"{m}.csv", index=False)
        ldap.append(out.assign(month=m))
    ldap = pd.concat(ldap, ignore_index=True)
    people = people_timeline(ldap)

    rows = []                                                              # weekday workstation sessions until termination
    pcs = dict(zip(who.user_id, who.pc))
    for p in people.itertuples():
        for d in pd.date_range(start, end - pd.Timedelta(days=1), freq="D"):
            if d.weekday() >= 5 or d < p.start or (pd.notna(p.termination) and d > p.termination) or rng.random() > 0.9:
                continue
            on, off = d + pd.Timedelta(minutes=int(rng.integers(450, 570))), d + pd.Timedelta(minutes=int(rng.integers(960, 1110)))
            for t, act in ((on, "Logon"), (off, "Logoff")):
                rows.append({"id": "{" + str(uuid.UUID(int=int(rng.integers(2**63)))).upper()[:23] + "}", "time": t,
                             "date": t.strftime("%m/%d/%Y %H:%M:%S"), "user": f"DTAA/{p.user_id}", "user_id": p.user_id,
                             "pc": pcs[p.user_id], "activity": act})
    logon = pd.DataFrame(rows)
    logon[["id", "date", "user", "pc", "activity"]].to_csv(raw / "cert" / "logon.csv", index=False)
    cleartext = [a for a in CLASSIFIED if a in cfg.cleartext_ndpi]
    return write_institution(
        raw, cfg, people, project_timeline(ldap), logon, {f"U:{u}": f"WS:{pc}" for u, pc in pcs.items()},
        draw=lambda ndpi, n: synthetic_flows(ndpi, n, rng), donors=labelled(cleartext + [91, 92], 80, rng, start),
        corpus=labelled(CLASSIFIED, 1200, rng, start - pd.Timedelta(days=30)), server_log="simulated server logons (LANL auth.txt format)")
