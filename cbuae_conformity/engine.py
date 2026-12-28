"""Step 6: the conformity engine. One determination per criterion, entity and period, from everything the checkers found.

  verdict       conforming, nonconforming or insufficient_evidence. The Rego rules decide the clear-cut criteria; the GNN
                (AC-06) and the traffic classifier (NW-05) decide what a rule cannot. A verdict that rests on something not
                being in a log is only given if the log covers at least 90% of the window (evidence.py).
  confidence    how many independent sources show the problem:
                  low     a model's judgement alone
                  medium  a rule on one source, or a model plus an independent indicator
                  high    a second, independent source shows it too (a rule permits a prohibited service AND flow records
                          show it in use)
                Incomplete logs lower the confidence of a verdict that would have used them.
  observations  the id of every record the verdict rests on, so that a reader can look it up
"""
import json
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import rules
from .access_graph import cases_from_scores, load_snapshots, peer_shares
from .config import ROOT, load_config, workspace
from .evidence import Coverage, daily_volumes
from .metrics import CASE
from .rule_input import EvidenceView

CONFORMING, NONCONFORMING, INSUFFICIENT = "conforming", "nonconforming", "insufficient_evidence"
LEVELS = ["low", "medium", "high"]
DAY = 86_400_000
CHECKER = {"AC-06": "rule + GNN", "NW-05": "rule + traffic classifier"}
LOOKBACK = 4                      # weeks: an entity seen this recently is expected to be seen again


@dataclass
class Checked:
    """The evidence of one institution and what each checker says about it, before any verdict is given."""
    cfg: object
    view: EvidenceView
    coverage: Coverage
    inputs: list                   # the rule input of every period
    by_rule: pd.DataFrame          # determinations of the Rego rules
    snapshots: list                # access graph of every period
    scores: list                   # GNN log-odds that an entitlement is not justified
    threshold: float
    flagged: pd.DataFrame          # flows the traffic classifier calls cleartext


@dataclass
class Assessment:
    determinations: pd.DataFrame   # criterion, entity, period, determination, confidence, checker, detail, reason
    observations: dict             # (criterion, entity, period) -> list of records, for nonconforming determinations


# ------------------------------------------------------------------ AC-06 scores on a given set of rule inputs
def _gnn_scores(job):
    from . import gnn
    path, folder, institution = job
    cfg = load_config(institution)
    gnn.deterministic()
    model = gnn.load(path, cfg)
    return [gnn.anomaly(model, s) for s in load_snapshots(folder, cfg)]


def ac06(ws, cfg, folder, snaps):
    """Entitlement scores (mean log-odds of the five trained GNNs) and the threshold chosen on the validation weeks."""
    models = sorted(ws.step(4).glob("gnn_seed*.pt"))
    if not models:
        raise SystemExit(f"run `python -m cbuae_conformity.step4 --data {ws.name}` first")
    if folder == ws.rule_inputs:
        d = pd.read_csv(ws.step(4) / "ac06_entitlement_scores.csv")
        by = dict(list(d.groupby("period").score))
        scores = [by[s.period].to_numpy() if s.period in by else np.zeros(0) for s in snaps]
        assert all(len(x) == len(s.candidates) for x, s in zip(scores, snaps)), "Step 4 is older than the rule inputs: run it again"
    else:
        with ProcessPoolExecutor(len(models)) as ex:
            scores = [np.mean(x, axis=0) for x in zip(*ex.map(_gnn_scores, [(m, folder, ws.name) for m in models]))]
    return scores, json.loads((ws.step(4) / "summary.json").read_text(encoding="utf-8"))["threshold"]


# ------------------------------------------------------------------ lookups for one period
class Period:
    """What the checkers know at the end of one period, indexed for the questions asked below."""

    def __init__(self, inp, view, cfg, flagged):
        self.inp, self.view, self.cfg = inp, view, cfg
        self.id, self.start, self.end = inp["period"]["id"], inp["period"]["start"], inp["period"]["end"]
        self.cutoff = self.end - inp["params"]["review_window_ms"]
        self.last_use = {(u["identity"], u["asset_id"]): u["t"] for u in inp["last_use"]}
        self.identity = {i["identity"]: i for i in inp["identities"]}
        self.flagged = flagged                                                # flows the classifier calls cleartext
        f = view.flows
        self.flows = f[(f.t >= self.start) & (f.t <= self.end) & (f.dst != "EXTERNAL")] if f is not None else None
        if self.flows is not None:
            proto = np.where(self.flows.proto == 6, "tcp", "udp")
            self.flows = self.flows.assign(service=[cfg.port_service.get((p, int(n)), "unknown") for p, n in zip(proto, self.flows.port)])
            ok = [s in cfg.zone_matrix.get((a, b), ()) for s, a, b in zip(self.flows.service, self.flows.src_zone, self.flows.dst_zone)]
            self.flows["allowed"] = np.array(ok, bool)
        self.rules = {r["rule_id"]: r for r in inp["firewall_rules"] if r["action"] == "permit"}

    def used(self, identity, entitlement):
        return self.last_use.get((identity, self.cfg.ent_asset[entitlement]), -1) >= self.cutoff

    def rule_covers(self, r, src, dst, service):
        return r["src_zone"] in (src, "ANY") and r["dst_zone"] == dst and r["service"] in (service, "ANY")


class Records:
    """Finds the records behind a finding. Every method returns (observations, confirmed by an independent source)."""

    def __init__(self, view, cfg, coverage, min_cover):
        self.view, self.cfg, self.cover, self.min_cover = view, cfg, coverage, min_cover
        self.grants, self.accounts = defaultdict(list), defaultdict(list)
        for r in view.ua[view.ua.grant].itertuples():
            self.grants[(r.identity, r.ent)].append(r)
        for r in view.acc.itertuples():
            self.accounts[r.identity].append(r)
        self.auth_of = dict(list(view.auth[view.auth.ok].groupby("identity")))
        ws_logons = view.auth[(view.auth.type != 3) & view.auth.src.astype("string").str.startswith("WS:")]
        self.workstation = ws_logons.groupby("identity").src.agg(lambda s: s.mode().iloc[0]).to_dict()
        self.direct = view.flows[view.flows.src.isin(set(self.workstation.values()))].groupby(["src", "dst"]).t.agg(list).to_dict() \
            if view.flows is not None else {}
        self.asset_zone = cfg.asset_zone

    # ---- single records
    def grant(self, p, identity, ent):
        """The grant that began the current holding of an entitlement (a second grant while it is held changes nothing), and
        its approval."""
        e = next((x for x in p.inp["entitlements"] if x["identity"] == identity and x["entitlement"] == ent and x["revoked_at"] > p.end), None)
        g = [r for r in self.grants[(identity, ent)] if e and r.t == e["granted_at"]]
        if not g:
            return []
        out = [_obs(g[0].uid, "IAM entitlement log (OCSF 3005)", f"{ent} granted to {identity}", g[0].t)]
        a = e["approval"]
        out.append(_obs(g[0].approval_id or "none", "approval register", f"{a['status']} by {', '.join(a['approvers']) or 'nobody'}" if a else
                        "no approval on record", a and a["approved_at"]))
        return out

    def hr(self, p, identity):
        i = p.identity.get(identity)
        if i is None or i["hr_start"] is None:
            return []
        left = i["hr_termination"]
        return [_obs(f"HR:{identity}", "HR record", f"{i['role']}, {i['function']}" + (", left the institution" if left else ""), left)]

    def logons(self, p, identity, after, asset=None):
        a = self.auth_of.get(identity)
        if a is None:
            return []
        a = a[(a.t > after) & (a.t >= p.start) & (a.t <= p.end)]
        a = a if asset is None else a[a.dst == asset]
        return [_obs(r.uid, "authentication log (OCSF 3002)", f"{identity} logged on to {r.dst}", r.t) for r in a.itertuples()]

    def covered(self, p, log, ent, days=90):
        zone = self.asset_zone[self.cfg.ent_asset[ent]]
        return self.cover.share(log, zone, p.id, days) >= self.min_cover

    # ---- findings
    def ac01(self, p, r):
        obs, both = [], False
        for pair in r.detail.split(";"):
            ents = pair.split("+")
            obs += [o for e in ents for o in self.grant(p, r.entity, e)]
            both |= all(p.used(r.entity, e) for e in ents)
        if both:
            obs.append(_obs(f"USE:{r.entity}", "authentication log (OCSF 3002)", "both sides of the conflict were used in the last 90 days", p.end))
        return obs, both

    def ac02(self, p, r):
        i = p.identity[r.entity]
        off = [_obs(x.uid, "IAM account log (OCSF 3001)", f"{r.entity} disabled", x.t) for x in self.accounts[r.entity] if x.activity == 5 and x.t <= p.end]
        use = self.logons(p, r.entity, i["disable_deadline"])
        return self.hr(p, r.entity) + (off or [_obs("none", "IAM account log (OCSF 3001)", f"{r.entity} not disabled", None)]) + use, \
            "account enabled" in r.detail and bool(use)

    def ac03(self, p, r):
        own = [x for x in self.accounts[r.entity] if x.activity == 99 and x.t <= p.end]
        obs = [_obs(own[-1].uid, "IAM account log (OCSF 3001)", f"owner set to {own[-1].owner or 'nobody'}", own[-1].t)] if own else []
        return obs + (self.hr(p, own[-1].owner) if own and own[-1].owner else []), False

    def ac04(self, p, r):
        return [o for e in r.detail.split(";") for o in self.grant(p, r.entity, e)] + self.hr(p, r.entity), False

    ac07 = ac04

    def ac05(self, p, r):
        obs, confirmed, ws = [], True, self.workstation.get(r.entity)
        for e in r.detail.split(";"):
            asset = self.cfg.ent_asset[e]
            last = p.last_use.get((r.entity, asset))
            obs += self.grant(p, r.entity, e)[:1]
            obs.append(_obs(f"LAST-USE:{r.entity}:{asset}", "authentication log (OCSF 3002)",
                            "no logon in the last 90 days" if last is None else "last logon before the 90-day window", last))
            silent = ws is not None and self.asset_zone[asset] == "SERVER" and self.covered(p, "flow", e) and \
                not any(p.cutoff <= t <= p.end for t in self.direct.get((ws, asset), ()))
            if silent:
                obs.append(_obs(f"FLOWS:{ws}->{asset}", "NetFlow (OCSF 4001)", "no connection in the last 90 days either", p.end))
            confirmed &= silent
        return obs, confirmed

    def ac06(self, p, r):
        obs, unused = [], True
        for x in r.detail.split(";"):
            e, why = x.split(":", 1)
            obs += self.grant(p, r.entity, e)
            if why.startswith("conflicts"):
                obs.append(_obs("POL-AC-02", "segregation of duties matrix", f"{e} {why}", None))
                unused = False
            else:
                obs.append(_obs(f"GNN:{r.entity}:{e}", "access graph model", f"log-odds that {e} is not justified: {why}", p.end))
                idle = not p.used(r.entity, e) and self.covered(p, "server", e)
                if idle:
                    obs.append(_obs(f"LAST-USE:{r.entity}:{self.cfg.ent_asset[e]}", "authentication log (OCSF 3002)", f"{e} not used in the last 90 days", p.end))
                unused &= idle
        return obs + self.hr(p, r.entity), unused

    def ac08(self, p, r):
        obs, confirmed, ws = [], False, self.workstation.get(r.entity)
        for x in r.detail.split(";"):
            asset, t = x.split("@")
            t = int(t)
            obs += [o for o in self.logons(p, r.entity, t - 1, asset) if o["time"] == t][:1]
            near = [u for u in self.direct.get((ws, asset), ()) if abs(u - t) <= 600_000]
            if near:
                f = p.flows[(p.flows.src == ws) & (p.flows.dst == asset) & p.flows.t.isin(near)].iloc[0]
                obs.append(_obs(f.uid, "NetFlow (OCSF 4001)", f"connection {ws} -> {asset} at the same time", f.t))
                confirmed = True
        return obs, confirmed

    def rule_base(self, p, r):
        rule = p.rules[r.entity]
        f, sv = p.flows, self.cfg.services.set_index("service")
        obs = [_obs(r.entity, "firewall rule base", f"permit {rule['src_zone']} -> {rule['dst_zone']}: {rule['service']}", None)]
        if f is None:
            return obs, False
        f = f[~f.allowed & (f.dst_zone == rule["dst_zone"])]
        f = f[(f.src_zone == rule["src_zone"]) | (rule["src_zone"] == "ANY")]
        f = f[(f.service == rule["service"]) | (rule["service"] == "ANY")]
        if r.criterion == "NW-01":
            f = f[f.service.isin(sv.index[sv.prohibited])]
        return obs + _flows(f, "uses this rule for traffic the policy does not allow"), len(f) > 0

    nw01 = nw02 = nw03 = rule_base

    def nw04(self, p, r):
        f = p.flows[(p.flows.dst == r.entity) & ~p.flows.allowed]
        routes = set(zip(f.src_zone, f.dst_zone, f.service))
        by = [k for k, x in p.rules.items() if any(p.rule_covers(x, *z) for z in routes)]
        return _flows(f, "is outside the zone matrix") + [_obs(k, "firewall rule base", "this rule let the traffic through", None) for k in sorted(by)], bool(by)

    def nw05(self, p, r):
        clear = self.cfg.services.service[~self.cfg.services.encrypted]
        f = p.flows[(p.flows.dst == r.entity) & p.flows.service.isin(clear)]
        by = [k for k, x in p.rules.items() if any(p.rule_covers(x, *z) for z in set(zip(f.src_zone, f.dst_zone, f.service)))]
        obs = _flows(f, "uses the port of a cleartext service") + [_obs(k, "firewall rule base", "this rule permits the cleartext service", None) for k in sorted(by)]
        obs += [_obs(x.uid, "NetFlow (OCSF 4001) + traffic classifier", f"{x.src_asset} -> {r.entity} port {x.L4_DST_PORT}: looks like {x.looks_like} "
                     f"(log-odds of cleartext {x.score:.1f})", x.t) for x in p.flagged.itertuples() if x.dst_asset == r.entity]
        return obs, bool(by)


def _obs(record, source, summary, t=None):
    return {"record": str(record), "source": source, "summary": summary, "time": None if t is None or pd.isna(t) else int(t)}


def _flows(f, what, most=20):
    """One observation per flow; of a large group the first ones and the number of the rest."""
    obs = [_obs(r.uid, "NetFlow (OCSF 4001)", f"{r.src} -> {r.dst} {r.service}/{r.port} {what}", r.t) for r in f.head(most).itertuples()]
    if len(f) > most:
        obs.append(_obs(f"{f.uid.iloc[most]} ... {f.uid.iloc[-1]}", "NetFlow (OCSF 4001)", f"{len(f) - most} more flows of the same kind", f.t.iloc[-1]))
    return obs


# ------------------------------------------------------------------ the assessment
def check(ws, outages=()) -> Checked:
    """Run every checker. outages: planted collection failures (Step 6 test); the rules and the GNN then see rule inputs
    built from the remaining evidence."""
    cfg = load_config(ws.name)
    view = EvidenceView(ws.evidence, cfg, outages)
    folder = ws.rule_inputs
    if outages:
        folder = ws.step(6) / "inputs_with_outages"
        shutil.rmtree(folder, ignore_errors=True)
        det = rules.determinations(ROOT / "rules" / "cbuae", view.write_all(folder))
    else:
        det = pd.read_csv(ws.reference)
    snaps = load_snapshots(folder, cfg)
    scores, threshold = ac06(ws, cfg, folder, snaps)
    flagged = pd.read_csv(ws.step(5) / "flagged_flows.csv")
    flagged = flagged.merge(view.flows[["uid", "t"]], on="uid") if view.flows is not None else flagged.iloc[:0]      # those still in the log
    inputs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("period_*.json"))]
    return Checked(cfg, view, Coverage(daily_volumes(view, cfg)), inputs, det.assign(detail=det.detail.fillna("")), snaps, scores,
                   threshold, flagged)


def assess(c: Checked, sufficiency=True) -> Assessment:
    """Turn the checkers' answers into determinations. sufficiency=False gives the naive engine that trusts every log to be
    complete, for comparison."""
    cfg, limits = c.cfg, c.cfg.settings["evidence"]
    periods = {i["period"]["id"]: Period(i, c.view, cfg, c.flagged[c.flagged.period == i["period"]["id"]]) for i in c.inputs}
    det = c.by_rule.assign(reason="", model_only=False)
    hits = c.flagged.groupby(["dst_asset", "period"]).size().to_dict()                         # what the models add
    n = np.array([hits.get((e, p), 0) if x == "NW-05" else 0 for x, e, p in zip(det.criterion, det.entity, det.period)])
    det["model_only"] = (n > 0) & (det.determination == CONFORMING)
    det.loc[n > 0, "determination"] = NONCONFORMING
    det.loc[n > 0, "detail"] = [";".join(x for x in (d, f"classifier: {k} flows look like cleartext") if x) for d, k in zip(det.detail[n > 0], n[n > 0])]
    det = pd.concat([det, _least_privilege(c.snapshots, c.scores, c.threshold, limits["min_peers"] if sufficiency else 0)], ignore_index=True)
    if sufficiency:
        det = _sufficiency(det, periods, c.coverage, cfg, limits["min_log_coverage"])
    det["checker"] = det.criterion.map(CHECKER).fillna("rule")

    rec = Records(c.view, cfg, c.coverage, limits["min_log_coverage"])                         # confidence and evidence
    level, observations = _conforming_level(det, c.coverage, limits["min_log_coverage"]), {}
    for r in det[det.determination == NONCONFORMING].itertuples():
        obs, confirmed = getattr(rec, r.criterion.lower().replace("-", ""))(periods[r.period], r)
        observations[(r.criterion, r.entity, r.period)] = obs
        level[r.Index] = (0 if r.model_only else 1) + int(confirmed)
    det["confidence"] = [LEVELS[x] if d != INSUFFICIENT else "" for x, d in zip(level, det.determination)]
    det = det.sort_values(CASE, kind="stable").reset_index(drop=True)
    return Assessment(det[CASE + ["determination", "confidence", "checker", "detail", "reason"]], observations)


def _least_privilege(snaps, scores, threshold, min_peers):
    """AC-06: conflicts with the role baseline are decided by the rule part, everything else outside it by the GNN. Without
    at least `min_peers` colleagues in one peer group there is nothing to compare with."""
    rows = []
    for s, sc in zip(snaps, scores):
        _, size = peer_shares(s, s.matrix(s.holds, "entitlement", {"-": 0}))
        alone = {i for i, m in zip(s.identities.identity, size.max(1)) if m < min_peers} & set(s.candidates.identity)
        judged = set(s.candidates.identity)
        for c in cases_from_scores(s, sc, threshold, "GNN"):
            by_rule = "conflicts" in c["detail"]
            r = {**{k: c[k] for k in (*CASE, "determination", "detail")}, "reason": "", "model_only": c["entity"] in judged and not by_rule}
            if c["entity"] in alone and not by_rule:
                r.update(determination=INSUFFICIENT, detail="", reason=f"fewer than {min_peers} colleagues in every peer group")
            rows.append(r)
    return pd.DataFrame(rows)


def _conforming_level(det, cover, enough):
    """Confidence of verdicts other than findings: medium (one source), low if only a model says so, high if HR, IAM and a
    complete log agree that a leaver's access ended in time."""
    level = np.where(det.model_only, 0, 1)
    servers = sorted({z for log, z in cover.streams if log == "server"})
    full = {p: min(cover.share("server", z, p) for z in servers) >= enough for p in det.period.unique()}
    ac02 = det.criterion.eq("AC-02").to_numpy()
    level[ac02] = np.where(det.period[ac02].map(full), 2, 0)
    return level


def _sufficiency(det, periods, cover, cfg, enough):
    """Withdraw verdicts whose log has gaps, and name entities the log should have shown but did not."""
    zone, extra = cfg.asset_zone, []
    cia_zones = sorted({zone[a] for a in cfg.cia_assets})
    week = {(log, z, p): cover.share(log, z, p) for log, z in cover.streams for p in periods}
    det = det.copy()
    verdict, detail, reason = det.determination.to_numpy(object), det.detail.to_numpy(object), det.reason.to_numpy(object)
    for k, (c, e, p, v, d) in enumerate(zip(det.criterion, det.entity, det.period, det.determination, det.detail)):
        if c == "AC-08" and v == CONFORMING:
            thin = {z: week[("server", z, p)] for z in cia_zones if week[("server", z, p)] < enough}
            if thin:
                verdict[k], reason[k] = INSUFFICIENT, "server logons incomplete: " + _share(thin)
        elif c in ("NW-04", "NW-05") and v == CONFORMING and week[("flow", zone[e], p)] < enough:
            verdict[k], reason[k] = INSUFFICIENT, "flow records incomplete: " + _share({zone[e]: week[("flow", zone[e], p)]})
        elif c == "AC-05" and v == NONCONFORMING:
            s = {x: cover.share("server", zone[cfg.ent_asset[x]], p, 90) for x in d.split(";")}
            good = [x for x in s if s[x] >= enough]
            if good:
                detail[k] = ";".join(good)
            else:
                verdict[k], detail[k] = INSUFFICIENT, ""
                reason[k] = "server logons incomplete in the 90-day window: " + _share({zone[cfg.ent_asset[x]]: v for x, v in s.items()})
    det["determination"], det["detail"], det["reason"] = verdict, detail, reason

    for p, x in periods.items():
        # the first 90 days: an entitlement not used so far may still have been used before the log began
        if x.end - x.inp["period"]["data_start"] < x.inp["params"]["review_window_ms"]:
            on = {i for i, a in x.identity.items() if a["created_at"] <= x.end and (a["disabled_at"] is None or a["disabled_at"] > x.end)}
            idle = defaultdict(bool)
            for e in x.inp["entitlements"]:
                if e["identity"] in on and e["revoked_at"] > x.end:
                    idle[e["identity"]] |= e["granted_at"] <= x.inp["period"]["data_start"] and (e["identity"], cfg.ent_asset[e["entitlement"]]) not in x.last_use
            days = (x.end + 1 - x.inp["period"]["data_start"]) // DAY
            extra += [_row("AC-05", i, p, INSUFFICIENT if v else CONFORMING, f"only {days} of 90 days of log" if v else "") for i, v in idle.items()]
    # entities that were in scope in the last weeks and have vanished together with their log
    seen = {k: set(g.entity) for k, g in det.groupby(["criterion", "period"])}
    for p, x in periods.items():
        for c, log in (("AC-08", "server"), ("NW-04", "flow"), ("NW-05", "flow")):
            recent = set().union(*(seen.get((c, q), set()) for q in range(p - LOOKBACK, p))) - seen.get((c, p), set())
            for e in sorted(recent):
                thin = {z: week[(log, z, p)] for z in (cia_zones if c == "AC-08" else [zone[e]]) if week[(log, z, p)] < enough}
                gone = c == "AC-08" and (x.identity[e]["disabled_at"] or x.end + 1) <= x.start
                if thin and not gone:
                    extra.append(_row(c, e, p, INSUFFICIENT, "not seen; " + ("server logons" if log == "server" else "flow records") + " incomplete: " + _share(thin)))
    return pd.concat([det, pd.DataFrame(extra)], ignore_index=True)


def _row(c, e, p, verdict, reason):
    return {"criterion": c, "entity": e, "period": p, "determination": verdict, "detail": "", "reason": reason, "model_only": False}


def _share(thin):
    return ", ".join(f"{z} {v:.0%}" for z, v in sorted(thin.items()))


def policy_determinations(periods):
    """The 16 document-level criteria for the policy in force, from the LLM policy reader (Step 3); the keyword baseline is
    the second opinion. The policy does not change during the window, so each week repeats the verdict."""
    path = workspace().step(3) / "coverage_predictions.csv"
    if not path.exists():
        return pd.DataFrame(), {}
    d = pd.read_csv(path)
    d = d[d.entity == "POLICY-V00"]
    llm = d[d.method.str.startswith("llm")]
    first = llm if len(llm) else d
    second = d[d.method.str.startswith("keyword")].set_index("criterion").pred
    rows, obs = [], {}
    for r in first.itertuples():
        agree = len(llm) and second.get(r.criterion) == r.pred
        verdict = INSUFFICIENT if r.pred == "no_answer" else r.pred
        for p in periods:
            rows.append({"criterion": r.criterion, "entity": r.entity, "period": p, "determination": verdict,
                         "confidence": "" if verdict == INSUFFICIENT else "medium" if agree else "low", "checker": r.method, "detail": "",
                         "reason": "no usable answer" if verdict == INSUFFICIENT else f"clauses {r.clause_ids}" if isinstance(r.clause_ids, str) else ""})
            obs[(r.criterion, r.entity, p)] = [_obs(c, "institution policy", "clause cited by the policy reader") for c in str(r.clause_ids).split(";")]
    return pd.DataFrame(rows), obs


def item(criterion, detail):
    """The part of a detail that stays the same from week to week: the entitlement, asset, route or port, without score, time
    or count."""
    if criterion in ("AC-06", "AC-08"):
        return detail.split(":" if criterion == "AC-06" else "@")[0]
    return detail.rpartition(" x")[0] or detail.split(":")[0] if criterion in ("NW-04", "NW-05") else detail


def findings(det, P):
    """Nonconforming determinations of consecutive weeks are one finding: when it opened, and whether it is still open. The id
    names the criterion, the entity and the first day of the first week, so it stays the same when more weeks are added. The
    cause may change while an entity stays nonconforming; `history` says which one was seen from which week to which."""
    bad = det[det.determination == NONCONFORMING].sort_values(["criterion", "entity", "period"])
    run = (bad.groupby(["criterion", "entity"]).period.diff() != 1).cumsum()
    g = bad.groupby(run.to_numpy())
    out = g.agg(criterion=("criterion", "first"), entity=("entity", "first"), first_week=("period", "min"), last_week=("period", "max"),
                weeks=("period", "size"), confidence=("confidence", "last"), checker=("checker", "last"), detail=("detail", "last")).reset_index(drop=True)
    history = []
    for _, r in g:
        seen = {}
        for c, p, d in zip(r.criterion, r.period, r.detail):
            for x in filter(None, str(d).split(";")):
                seen.setdefault(item(c, x), [int(p), int(p)])[1] = int(p)
        history.append(json.dumps([[k, *v] for k, v in seen.items()]))
    out["history"] = history
    out["opened"], out["last_seen"] = out.first_week.map(P.start), out.last_week.map(P.end)
    out["open"] = out.last_week == P.index.max()
    out["days_open"] = 7 * out.weeks
    out.insert(0, "finding_id", [f"{c}/{e}/{t:%Y-%m-%d}" for c, e, t in zip(out.criterion, out.entity, out.opened)])
    return out


def scoreboard(det, found, criteria, period):
    """Per requirement at one assessment date: share of in-scope entities in conformity, and how long nonconformities have
    been open. No overall compliance score is computed."""
    d = det[det.period == period]
    n = d.groupby(["criterion", "determination"]).size().unstack(fill_value=0).reindex(columns=[CONFORMING, NONCONFORMING, INSUFFICIENT], fill_value=0)
    n.insert(0, "in_scope", n.sum(axis=1))
    n["share_conforming"] = n[CONFORMING] / n.in_scope
    o = found[found.open].groupby("criterion").days_open
    n["median_days_open"], n["longest_days_open"] = o.median(), o.max()
    n.insert(0, "title", [criteria[c]["title"] for c in n.index])
    n.insert(0, "cbuae_article", ["; ".join(criteria[c]["cbuae"]) for c in n.index])
    return n.reset_index()
