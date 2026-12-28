"""Write one institution's raw data in the public datasets' file formats (used by sample_data.py and prepare_public.py).

The caller supplies the people, their project teams, their workstation sessions and a source of flow statistics:
generated ones for the sample, CERT r6.2 records and labelled NetFlow v3 flows for the public composition.
What no public dataset contains is simulated here in the same way for both institutions:
  - the IAM state (simulate_state.py): entitlements, approvals, owners, firewall rules;
  - the use of entitlements: a server logon is placed inside a workstation session of the person who holds the
    entitlement, so it follows that person's working days, hours and departure;
  - which host talks to which: every server logon causes the connections the zone matrix prescribes for it.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .formats import FLOW_STATS
from .simulate_state import simulate_state

FRONT = {"CORE-DB": "GL-APP", "CUST-DB": "PAY-APP", "HR-DB": "REPORT-SRV"}  # app tier in front of each database
RHYTHM = ([1, 2, 4], [0.70, 0.15, 0.15])    # an entitlement is used every week, every second or every fourth week
STAT_COLS = ["L4_SRC_PORT", "IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS", "TCP_FLAGS", "FLOW_DURATION_MILLISECONDS", *FLOW_STATS]


def sessions_of(logon, start):
    """(user, week) -> [(first logon, last logoff)] per working day, from CERT-format workstation logons."""
    g = logon.assign(day=logon.time.dt.normalize()).groupby(["user_id", "day"]).time.agg(["min", "max"]).reset_index()
    g["week"] = (g.day - start).dt.days // 7
    out = {}
    for r in g.itertuples():
        out.setdefault((r.user_id, r.week), []).append((r.min, r.max))
    return out


def server_use(state, cfg: Config, sessions, start, weeks, rng):
    """One row per use of an entitlement: (time, identity, entitlement)."""
    ev = state["iam_events"]
    disabled = ev[ev.event == "account_disable"].groupby("identity").time.max().to_dict()
    end_of, grants = {}, []
    for r in ev[ev.event.isin(["grant", "revoke"])].itertuples():
        if r.event == "grant":
            grants.append((r.identity, r.entitlement, r.time))
        else:
            end_of[(r.identity, r.entitlement)] = r.time
    rows = []
    for ident, ent, t0 in grants:
        human = ident.startswith("U:")
        t1 = min(end_of.get((ident, ent), pd.Timestamp.max), disabled.get(ident, pd.Timestamp.max))
        every = int(rng.choice(RHYTHM[0], p=RHYTHM[1])) if human else 1
        first = max(0, (t0 - start).days // 7)
        for w in range(first + int(rng.integers(every)), weeks, every):
            if human:
                days = sessions.get((ident[2:], w))
                if not days:
                    continue                            # absent that week
                on, off = days[int(rng.integers(len(days)))]
                t = on + (off - on) * float(rng.random())
            else:
                t = start + pd.Timedelta(days=7 * w + int(rng.integers(0, 5)), minutes=int(rng.integers(480, 1080)))
            if t0 < t < t1:
                rows.append((t.floor("s"), ident, ent))
    return pd.DataFrame(rows, columns=["time", "identity", "entitlement"]).sort_values("time", kind="stable")


def connections(uses, sessions, pc_of, cfg: Config, start, weeks, rng):
    """Every connection of the institution as (time, source host, destination host, service)."""
    rows = []
    for r in uses.itertuples():
        src = pc_of.get(r.identity) or ("REPORT-SRV" if r.identity.startswith("A:") else "FILE-SRV")
        asset = cfg.ent_asset[r.entitlement]
        zone = cfg.asset_zone[asset]
        if cfg.ent_privileged[r.entitlement]:           # administrators go through the jump host
            rows += [(r.time - pd.Timedelta(seconds=30), src, "JUMP-HOST", "rdp"),
                     (r.time, "JUMP-HOST", asset, "ssh" if zone in ("DATABASE", "MANAGEMENT") else "rdp")]
        elif zone == "DATABASE":
            rows += [(r.time, src, FRONT[asset], "https"), (r.time + pd.Timedelta(seconds=1), FRONT[asset], asset, "db-tls")]
        else:
            rows.append((r.time, src, asset, "smb3" if asset == "FILE-SRV" else "https"))
    for (user, w), days in sessions.items():            # name lookup, directory logon and web access of each person
        ws = pc_of.get(f"U:{user}")
        if ws and 0 <= w < weeks:
            on, off = days[int(rng.integers(len(days)))]
            t = on + (off - on) * float(rng.random())
            rows += [(t, ws, "DNS-SRV", "dns"), (t + pd.Timedelta(seconds=2), ws, "AD-DC", "ldaps"),
                     (t + pd.Timedelta(seconds=5), ws, f"203.0.113.{int(rng.integers(1, 250))}", "https")]
    for w in range(weeks):
        t = start + pd.Timedelta(weeks=w)
        rows += [(t + pd.Timedelta(minutes=float(rng.uniform(0, 7 * 1440))), f"198.51.100.{int(rng.integers(1, 250))}",
                  "WEB-PORTAL", "https") for _ in range(40)]
        rows += [(t + pd.Timedelta(minutes=float(rng.uniform(0, 7 * 1440))), srv, "LOG-SRV", "syslog")
                 for srv in ("PAY-APP", "GL-APP", "LOAN-APP", "TRADE-APP", "FILE-SRV", "REPORT-SRV") for _ in range(5)]
    return pd.DataFrame(rows, columns=["time", "src", "dst", "service"])


def netflow(conn, ip_of, cfg: Config, draw, rng):
    """Connections as NetFlow v3 rows. `draw(ndpi, n)` returns n flows of that application (columns STAT_COLS)."""
    svc = cfg.services.set_index("service")
    parts = []
    for service, c in conn.groupby("service"):
        s = svc.loc[service]
        f = draw(int(s.ndpi_id), len(c)).reset_index(drop=True)
        t = (c.time.astype("int64") // (10**6 if c.time.dt.unit == "ns" else 10**3 if c.time.dt.unit == "us" else 1)).to_numpy()
        f["FLOW_START_MILLISECONDS"] = t + rng.integers(0, 1000, len(c))
        f["FLOW_END_MILLISECONDS"] = f.FLOW_START_MILLISECONDS + f.FLOW_DURATION_MILLISECONDS
        f["IPV4_SRC_ADDR"], f["IPV4_DST_ADDR"] = c.src.map(lambda h: ip_of.get(h, h)).to_numpy(), c.dst.map(lambda h: ip_of.get(h, h)).to_numpy()
        f["L4_DST_PORT"], f["PROTOCOL"], f["L7_PROTO"] = int(s.port), 6 if s.protocol == "tcp" else 17, float(s.ndpi_id)
        parts.append(f)
    return pd.concat(parts, ignore_index=True).sort_values("FLOW_START_MILLISECONDS", kind="stable")


def write_institution(raw: Path, cfg: Config, people, projects, logon, pc_of, draw, donors, corpus, server_log):
    """people: user_id, role, start, termination. projects: identity, project, start, end. logon: user_id, time.
    pc_of: identity -> workstation asset. donors/corpus: labelled NetFlow v3 flows for planting (inject.py) and for
    training the traffic classifier (Step 5); the two never share a flow."""
    s = cfg.institution
    start, weeks = pd.Timestamp(s["start"]), s["weeks"]
    end = start + pd.Timedelta(weeks=weeks)
    rng = np.random.default_rng(s["seed"] + 2)
    state = simulate_state(people, cfg, start, end, seed=s["seed"] + 1, projects=projects)
    ids = state["identities"].identity
    hosts = list(cfg.assets.asset_id) + sorted(set(pc_of.values()))
    ip_of = dict(zip(cfg.assets.asset_id, cfg.assets.ip)) | \
        {ws: f"10.10.{n // 250}.{n % 250 + 1}" for n, ws in enumerate(hosts[len(cfg.assets):])}
    server_account = {i: f"U{n + 10}@DOM1" for n, i in enumerate(ids)}
    server_host = {h: f"C{n + 100}" for n, h in enumerate(hosts)}

    cw = raw / "crosswalk"
    cw.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"source": "cert", "source_id": i[2:], "identity": i} for i in ids if i.startswith("U:")]
                 + [{"source": "lanl", "source_id": u, "identity": i} for i, u in server_account.items()]) \
        .to_csv(cw / "identities.csv", index=False)
    pd.DataFrame([{"source": "cert", "host": h[3:], "asset_id": h} for h in hosts if h.startswith("WS:")]
                 + [{"source": "lanl", "host": c, "asset_id": h} for h, c in server_host.items()]).to_csv(cw / "hosts.csv", index=False)
    pd.DataFrame([{"ip": ip, "asset_id": h, "zone": cfg.asset_zone.get(h, "USER")} for h, ip in ip_of.items()]) \
        .to_csv(cw / "ips.csv", index=False)
    (cw / "meta.json").write_text(json.dumps({"epoch": str(start), "netflow_shift_ms": 0, "server_log": server_log}, indent=2),
                                  encoding="utf-8")

    sessions = sessions_of(logon, start)
    uses = server_use(state, cfg, sessions, start, weeks, rng)
    via = [("JUMP-HOST" if cfg.ent_privileged[r.entitlement] else pc_of.get(r.identity)
            or ("REPORT-SRV" if r.identity.startswith("A:") else "FILE-SRV")) for r in uses.itertuples()]
    account = uses.identity.map(server_account)
    (raw / "lanl").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"time": ((uses.time - start) // pd.Timedelta(seconds=1)).astype(int), "src_user": account, "dst_user": account,
                  "src_computer": [server_host[v] for v in via], "dst_computer": uses.entitlement.map(cfg.ent_asset).map(server_host),
                  "auth_type": "Kerberos", "logon_type": "Network", "auth_orientation": "LogOn", "outcome": "Success"}) \
        .to_csv(raw / "lanl" / "auth.txt", header=False, index=False)
    flows = netflow(connections(uses, sessions, pc_of, cfg, start, weeks, rng), ip_of, cfg, draw, rng)
    for folder, name, df in (("netflow", "evidence.csv", flows), ("netflow_donors", "donors.csv", donors),
                             ("netflow_corpus", "corpus.csv", corpus)):
        (raw / folder).mkdir(parents=True, exist_ok=True)
        df.to_csv(raw / folder / name, index=False)
    (raw / "iam").mkdir(parents=True, exist_ok=True)
    for name, df in state.items():
        df.to_csv(raw / "iam" / f"{name}.csv", index=False)
    return {"people": len(people), "project_memberships": len(projects), "workstation_logons": len(logon), "server_logons": len(uses),
            "flows": len(flows), "planting_donors": len(donors), "training_corpus": len(corpus),
            "start": str(start.date()), "end": str(end.date())}
