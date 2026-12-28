"""Compose the `public` institution in data/raw/ from published datasets.

  python -m cbuae_conformity.prepare_public            # download what is open, then compose data/raw/
  python -m cbuae_conformity.pipeline run --data public

From CERT Insider Threat r6.2 (Lindauer, 2020; downloaded automatically, about 140 MB of the 24 GB archive):
  the people, their job titles, project teams, leavers, workstations and every workstation logon of 26 weeks. The dataset
  is synthetic itself: its publisher generated it as test data for insider-threat research.
From UQ NetFlow v3 (Sarhan et al.): the statistics and application label of every flow, recorded in two test networks. The
  two archives must be downloaded by hand (each page has one download button) into data/downloads/netflow/, keeping their file names:
    NF-UNSW-NB15-v3      https://rdm.uq.edu.au/files/abd2f5d8-e268-4ff0-84fb-f2f7b3ca3e8f
    NF-CSE-CIC-IDS2018-v3  https://rdm.uq.edu.au/files/4ac221b1-6bd6-42b1-bdf7-03f4fc7efb22
From the Amazon Employee Access data (OpenML 4135, downloaded automatically), real access decisions: amazon_eval.py only.
Simulated, because no public dataset contains it (compose.py): entitlements, approvals, owners, firewall rules, server
  logons, and which host each flow connects. LANL is not used: its owner asks every user to fill in a request form.

Two steps keep the traffic classifier honest: the flows it is trained on were captured on earlier days than every flow
used in the evidence, and a flow whose statistics also occur in the training days is never used in the evidence.
The datasets' licences allow research use but not redistribution, so data/ is not committed.
"""
import argparse
import bz2
import hashlib
import json
import re
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .compose import STAT_COLS, write_institution
from .config import CONFIG, ROOT, load_config, renew, workspace
from .formats import departures, load_cert_ldap, load_cert_logon, people_timeline, project_timeline

DL = ROOT / "data" / "downloads"
CERT_URL = "https://ndownloader.figshare.com/files/24844280"            # r6.2.tar.bz2, 23,811,144,737 bytes
CERT_RANGES = [(0, 125_000_000), (21_375_600_000, 21_390_000_000)]      # logon.csv; LDAP/, licence and readme
CERT_FILES = re.compile(r"^r6\.2/(logon\.csv|LDAP/20\d\d-\d\d\.csv|readme\.txt|license[\w-]*\.txt)$")
OPENML = "https://www.openml.org/api/v1/json/data/4135"
APPS = {91: "TLS", 92: "SSH", 88: "RDP", 41: "SMB", 7: "HTTP", 1: "FTP", 3: "SMTP", 4: "IMAP", 2: "POP3", 77: "TELNET",
        5: "DNS", 17: "SYSLOG"}
CLASSIFIED = [91, 92, 88, 7, 1, 3, 4, 2, 77]    # SMB is left out: NetFlow cannot show whether SMB 3 encryption was on
# archive name part -> (corpus name, first day whose flows may be used in the evidence). Earlier days train the classifier.
NETFLOW = {"CICIDS2018": ("cic-ids2018", "2018-02-22"), "UNSW": ("unsw-nb15", "2015-02-01")}
SAME = ["ndpi_master", "IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS", "FLOW_DURATION_MILLISECONDS", "LONGEST_FLOW_PKT",
        "SRC_TO_DST_IAT_AVG", "DST_TO_SRC_IAT_AVG"]                      # equal on all of these = the same flow record
KEEP = ["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_DST_PORT", "PROTOCOL", "L7_PROTO"]


def fetch(url, first=None, last=None, tries=6):
    headers = {"User-Agent": "python-urllib", **({"Range": f"bytes={first}-{last}"} if first is not None else {})}
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                data = r.read()
            if first is None or len(data) == last - first + 1:
                return data
        except OSError:
            if k == tries - 1:
                raise
        time.sleep(2 * (k + 1))
    raise OSError(f"incomplete answer from {url}")


# ------------------------------------------------------------------ CERT r6.2: a few files out of a 24 GB archive
def tar_members(raw: bytes):
    """(name, content) of every complete file whose tar header lies in `raw`, a piece of the unpacked archive."""
    for m in re.finditer(rb"r6\.2/[^\0]{1,90}\0", raw):
        h = raw[m.start(): m.start() + 512]
        if h[257:262] == b"ustar" and h[156:157] in (b"0", b"\0"):
            size = int.from_bytes(h[125:136], "big") if h[124] & 0x80 else int(h[124:136].rstrip(b"\0 ") or b"0", 8)
            body = raw[m.start() + 512: m.start() + 512 + size]
            if len(body) == size:
                yield h[:100].rstrip(b"\0").decode("latin1"), body


def download_cert(out: Path):
    """The archive was packed with pbzip2, i.e. as independent bzip2 streams, so any byte range that covers a file's
    streams can be fetched and unpacked on its own."""
    if (out / "logon.csv").exists() and len(list((out / "LDAP").glob("*.csv"))) == 18:
        return
    chunk = 10_000_000

    def unpack(piece):
        d = bz2.BZ2Decompressor()
        try:
            data = d.decompress(piece)
        except OSError:
            return b""
        return data if d.eof else b""                                     # a stream cut off by the range is left out
    for a, b in CERT_RANGES:
        with ThreadPoolExecutor(5) as ex:
            buf = b"".join(ex.map(lambda x: fetch(CERT_URL, x, min(b, x + chunk) - 1), range(a, b, chunk)))
            cut = [m.start() for m in re.finditer(rb"BZh91AY&SY", buf)]
            raw = b"".join(ex.map(unpack, [buf[i:j] for i, j in zip(cut, cut[1:] + [len(buf)])]))
        for name, body in tar_members(raw):
            if CERT_FILES.match(name):                                    # fixed names only: nothing is written elsewhere
                target = out / name.removeprefix("r6.2/")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(body)
    if not (out / "logon.csv").exists() or len(list((out / "LDAP").glob("*.csv"))) != 18:
        raise RuntimeError("CERT download incomplete: run the command again")


def cert_people(cert: Path, last_logon, cfg, rng):
    """A sample of the CERT workforce, with job titles mapped onto the institution's roles (config/cert_role_map.csv):
    everyone who leaves during the window, the complete teams of randomly chosen projects, and random colleagues."""
    s = cfg.institution
    start, end = pd.Timestamp(s["start"]), pd.Timestamp(s["start"]) + pd.Timedelta(weeks=s["weeks"])
    ldap = load_cert_ldap(cert / "LDAP")
    ldap = ldap[(ldap.month >= (start - pd.Timedelta(days=20)).to_period("M")) & (ldap.month <= end.to_period("M"))]
    rules = [(re.compile(r.pattern), r.role) for r in pd.read_csv(CONFIG / "cert_role_map.csv").itertuples()]
    title = {t: next((role for pat, role in rules if pat.search(t)), None) for t in ldap.role.unique()}
    assert None not in title.values() and set(title.values()) <= set(cfg.roles), "job title without a role"
    ldap["role"] = ldap.role.map(title)
    people, projects = people_timeline(ldap), project_timeline(ldap)
    people["termination"] = departures(people, last_logon)
    people["termination"] = people.termination.where(people.termination < end)      # later departures are unknown
    leavers = set(people.user_id[people.termination.notna()])
    projects = projects[projects.start < end]
    chosen, team = [], set()
    for p in rng.permutation(np.array(sorted(projects.project.unique()), dtype=object)):
        if len(team) >= s["project_people"]:
            break
        chosen.append(p)
        team |= set(projects.identity[projects.project == p].str[2:])
    on_any = set(projects.identity.str[2:])
    others = sorted(set(people.user_id) - on_any - leavers)
    keep = team | leavers | set(rng.choice(others, s["people"] - len(team | leavers), replace=False))
    projects = projects[projects.project.isin(chosen) & projects.identity.str[2:].isin(keep)].reset_index(drop=True)
    ldap = ldap[ldap.user_id.isin(keep)].copy()
    ldap["projects"] = ldap.projects.where(ldap.projects.isin(chosen))
    return people[people.user_id.isin(keep)].reset_index(drop=True), projects, ldap


# ------------------------------------------------------------------ UQ NetFlow v3
def netflow_subset(archive: Path, name, split_day, out: Path, train_cap=6000, evidence_cap=130_000, seed=0):
    """Labelled flows of the applications the study needs, from one 1 to 4 GB CSV inside `archive`. TCP flows must be
    established (four packets each way) and carry data (a packet above 65 bytes); otherwise nDPI can only guess from
    the port. Records with identical statistics are kept once."""
    if out.exists():
        return pd.read_csv(out)
    rng = np.random.default_rng(seed)
    parts, total = [], 0
    with zipfile.ZipFile(archive) as z:
        member = max((i for i in z.infolist() if i.filename.endswith(".csv")), key=lambda i: i.file_size)
        for d in pd.read_csv(z.open(member), usecols=lambda c: c in {*KEEP, *STAT_COLS}, chunksize=1_000_000):
            total += len(d)
            d["ndpi_master"] = d.L7_PROTO.astype(float).astype(int)
            data = (d.IN_PKTS >= 4) & (d.OUT_PKTS >= 4) & (d.LONGEST_FLOW_PKT > 65)
            d = d[d.ndpi_master.isin(APPS) & np.where(d.ndpi_master.isin([5, 17]), d.PROTOCOL == 17, (d.PROTOCOL == 6) & data)]
            d = d.assign(evidence_day=pd.to_datetime(d.FLOW_START_MILLISECONDS, unit="ms") >= split_day, r=rng.random(len(d)))
            parts.append(d)
            if len(parts) >= 3:
                parts = [_cap(pd.concat(parts), train_cap, evidence_cap)]
    d = _cap(pd.concat(parts), train_cap, evidence_cap)
    seen = pd.MultiIndex.from_frame(d.loc[~d.evidence_day, SAME])
    d = d[~d.evidence_day | ~pd.MultiIndex.from_frame(d[SAME]).isin(seen)].drop(columns="r").assign(corpus=name)
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False)
    print(f"{name}: {total:,} flows read, {len(d):,} kept "
          f"({(~d.evidence_day).sum():,} for training, {d.evidence_day.sum():,} from {split_day} on)")
    return d


def _cap(d, train_cap, evidence_cap):
    d = d.sort_values("r").drop_duplicates([*SAME, "evidence_day"])
    n = d.groupby(["ndpi_master", "evidence_day"]).cumcount()
    return d[n < np.where(d.evidence_day, evidence_cap, train_cap)]


class Donors:
    """Hands out recorded flows of an application, each one once while the supply lasts."""

    def __init__(self, flows, rng):
        self.rng, self.pool = rng, {k: g for k, g in flows.groupby("ndpi_master")}
        self.used, self.reused = {k: 0 for k in self.pool}, 0

    def draw(self, ndpi, n):
        g, a = self.pool[ndpi], self.used[ndpi]
        fresh = g.iloc[a: a + n]
        self.used[ndpi] += len(fresh)
        self.reused += n - len(fresh)
        more = g.iloc[self.rng.integers(0, len(g), n - len(fresh))]
        return pd.concat([fresh, more])[STAT_COLS]


def netflow_flows(cfg, rng):
    """(donors for the evidence, donors for planting, training corpus, flow-level test set)."""
    parts = []
    for part, (name, day) in NETFLOW.items():
        z = [p for p in sorted((DL / "netflow").glob("*")) if p.suffix == ".zip" and _is(p, part)]
        cached = DL / "netflow" / f"{name}_subset.csv"
        if not z and not cached.exists():
            raise SystemExit(f"NetFlow v3 archive for {name} not found: download it into {DL / 'netflow'} (links: see the "
                             f"top of cbuae_conformity/prepare_public.py)")
        parts.append((z[0] if z else None, name, day, cached))
    with ThreadPoolExecutor(2) as ex:
        d = pd.concat(ex.map(lambda x: netflow_subset(*x), parts), ignore_index=True)
    d = d.sample(frac=1, random_state=int(rng.integers(2**31))).reset_index(drop=True)
    corpus, late = d[~d.evidence_day & d.ndpi_master.isin(CLASSIFIED)], d[d.evidence_day]
    n = late.groupby(["ndpi_master", "corpus"]).cumcount()
    plant = late[late.ndpi_master.isin(CLASSIFIED) & (n < 60)]            # rare applications (Telnet) go to planting first
    test = late[late.ndpi_master.isin(CLASSIFIED) & (n >= 60) & (n < 2060)]
    donors = late[~late.index.isin(plant.index) & ~late.index.isin(test.index) & ~late.ndpi_master.isin(cfg.cleartext_ndpi - {5, 17})]
    # both networks supply SSH and SMB; the smaller one (CIC) first, so that evidence traffic is not from one network only
    return donors.sort_values("corpus", kind="stable"), plant, corpus, test


def _is(archive, part):
    with zipfile.ZipFile(archive) as z:
        return any(part in n for n in z.namelist())


# ------------------------------------------------------------------ Amazon Employee Access
def download_amazon(out: Path):
    if out.exists():
        return
    info = json.loads(fetch(OPENML))["data_set_description"]
    arff = fetch(info["url"])
    if hashlib.md5(arff).hexdigest() != info["md5_checksum"]:
        raise RuntimeError("Amazon download does not match the checksum published by OpenML")
    head, body = arff.decode("utf-8").split("@DATA" if b"@DATA" in arff else "@data", 1)
    cols = [w.split()[1].strip("'\"") for w in head.splitlines() if w.lower().startswith("@attribute")]
    rows = [[c.strip().strip("'\"") for c in x.split(",")] for x in body.strip().splitlines() if x.strip() and x[0] != "%"]
    df = pd.DataFrame(rows, columns=cols).rename(columns={"target": "ACTION"})
    out.parent.mkdir(parents=True, exist_ok=True)
    df[["ACTION", *[c for c in cols if c not in ("target", "ACTION")]]].to_csv(out, index=False)


def compose(raw: Path):
    cfg = load_config("public")
    s = cfg.institution
    rng = np.random.default_rng(s["seed"])
    start, end = pd.Timestamp(s["start"]), pd.Timestamp(s["start"]) + pd.Timedelta(weeks=s["weeks"])
    logon = load_cert_logon(DL / "cert" / "logon.csv")
    logon["user_id"] = logon.user.str.split("/").str[-1]
    people, projects, ldap = cert_people(DL / "cert", logon.groupby("user_id").time.max(), cfg, rng)
    logon = logon[logon.user_id.isin(people.user_id) & (logon.time >= start) & (logon.time < end)]
    renew(raw, "Composed from CERT r6.2 and UQ NetFlow v3 by prepare_public.py. Research use only; do not redistribute.")
    (raw / "cert" / "LDAP").mkdir(parents=True)
    for m, g in ldap.groupby("month"):
        g.drop(columns="month").to_csv(raw / "cert" / "LDAP" / f"{m}.csv", index=False)
    logon[["id", "date", "user", "pc", "activity"]].to_csv(raw / "cert" / "logon.csv", index=False)
    pc = logon.groupby("user_id").pc.agg(lambda x: x.mode().iloc[0])        # the person's own workstation
    donors, plant, corpus, test = netflow_flows(cfg, rng)
    supply = Donors(donors, rng)
    info = write_institution(
        raw, cfg, people, projects, logon, {f"U:{u}": f"WS:{h}" for u, h in pc.items()}, draw=supply.draw, donors=plant,
        corpus=corpus, server_log="simulated server logons (LANL auth.txt format)")
    (raw / "netflow_test").mkdir()
    test.to_csv(raw / "netflow_test" / "test.csv", index=False)
    return {**info, "flows_reusing_a_donor": supply.reused, "flow_level_test_set": len(test),
            "leavers": int(people.termination.notna().sum()), "projects": int(projects.project.nunique()),
            "people_by_role": people.role.value_counts().to_dict()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--download-only", action="store_true")
    a = ap.parse_args()
    download_cert(DL / "cert")
    download_amazon(DL / "amazon" / "train.csv")
    if not a.download_only:
        print(json.dumps(compose(workspace("public").raw), indent=2))


if __name__ == "__main__":
    main()
