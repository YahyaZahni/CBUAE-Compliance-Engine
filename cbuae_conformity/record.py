"""Step 8, the record of a finding: everything an auditor needs to check it, in one place.

A record states the CBUAE article, the policy clause, the rule or model with its version, the evidence records, the
determination, its confidence and why, and, where a model decided, the explanation of its judgement. It is built from what
Step 6 wrote down and adds no judgement of its own. The OSCAL document, the report and the summaries all start from it.
"""
import gzip
import json
import re

import pandas as pd

from . import rules
from .config import ROOT
from .engine import NONCONFORMING, item
from .explain import entitlement_explanations, flow_explanations, model_threshold
from .governance import BASIS, manifest, sha
from .policy_reader import flatten, load_catalogue

KIND = {"human": "person", "service_account": "service account", "ai_agent": "AI agent"}
SECOND_SOURCE = {"AC-01": "the logon records show that both sides of the conflict were used", "AC-02": "HR, IAM and logon records agree",
                 "AC-05": "neither the logon nor the flow records show any use", "AC-08": "a flow record shows the connection at the same time",
                 "NW-01": "flow records show the rule in use", "NW-02": "flow records show the rule in use", "NW-03": "flow records show the rule in use",
                 "NW-04": "the firewall rule base permits this traffic", "NW-05": "the firewall rule base permits this traffic"}


def statements(criterion, detail, since=None):
    """What was found, in words, from the detail the checker gave. since: item -> start of the week in which this part of the
    finding began, if later than the finding itself."""
    said = {}
    for x in filter(None, str(detail).split(";")):
        t = (since or {}).get(item(criterion, x))
        said.setdefault(_statement(criterion, x), f" (since the week of {t})" if t else "")
    return [k + v for k, v in said.items()]


def _statement(criterion, x):
    if criterion == "AC-01":
        return f"holds {' and '.join(x.split('+'))}, which the Segregation of Duties matrix defines as conflicting"
    if criterion == "AC-02":
        return "has an account that was still enabled after the disable deadline" if x.startswith("account") else "logged on after the disable deadline"
    if criterion == "AC-03":
        owner = x.partition("=")[2]
        return f"has the owner {owner}, who is not an active employee" if owner else "has no owner"
    if criterion == "AC-04":
        return f"holds {x} outside the role baseline without an access request approved before the grant"
    if criterion == "AC-05":
        return f"holds {x} and has not used it in the last 90 days"
    if criterion == "AC-06":
        ent, why = x.split(":", 1)
        return f"holds {ent}, which {why}" if why.startswith("conflicts") else \
            f"holds {ent}, which the access graph model finds not justified by role, function, project and peers"
    if criterion == "AC-07":
        return f"holds the privileged entitlement {x} without approval by the asset owner and the CISO before the grant"
    if criterion == "AC-08":
        asset, t = x.split("@")
        return f"logged on to {asset} on {day(int(t))} without an entitlement for it"
    if criterion == "NW-01":
        return f"permits {'every service, including prohibited ones' if x == 'ANY' else f'the prohibited service {x}'}"
    if criterion == "NW-02":
        return f"permits {x}, an ANY rule into a protected zone"
    if criterion == "NW-03":
        return f"permits {x}, which the zone matrix does not list"
    if x.startswith("classifier"):
        n = re.search(r"\d+", x).group()
        return f"received {n} flow{'s' * (n != '1')} that look{'s' * (n == '1')} like cleartext on the port of an encrypted service"
    where, _, n = x.rpartition(" x")
    flows = f"received {n} flow{'s' * (n != '1')}"
    return f"{flows} {where}, which the zone matrix does not list" if criterion == "NW-04" else f"{flows} on the cleartext port {where}"


def describe(entity, inp):
    """The entity as the evidence of that week shows it."""
    for i in inp["identities"]:
        if i["identity"] == entity:
            team = i["project"] and (i["project"] if i["project"].lower().startswith("project") else f"project {i['project']}")
            what = [i["role"], i["function"], team] if i["kind"] == "human" else [KIND[i["kind"]]]
            return ", ".join(x for x in what if x)
    for r in inp["firewall_rules"]:
        if r["rule_id"] == entity:
            return f"firewall rule {r['src_zone']} -> {r['dst_zone']}: {r['service']}"
    a = inp["params"]["assets"].get(entity)
    return f"asset in zone {a['zone']}" + (", Critical Information Asset" if a["cia"] else "") if a else ""


def because(criterion, confidence, detail):
    if confidence == "high":
        return SECOND_SOURCE[criterion]
    if criterion == "AC-06" and "conflicts" not in detail:
        return "a model's judgement, supported by missing use" if confidence == "medium" else "a model's judgement alone"
    if confidence == "low":
        return "a model's judgement alone" if criterion == "NW-05" else "the logs are incomplete"
    return "a model's judgement, and the firewall rule base permits the traffic" if detail.startswith("classifier") else "a rule on one source of evidence"


def checkers(criterion, versions, ws):
    """The rules and models that decided, with the version of each."""
    out = []
    if criterion in rules.LAYOUT:
        pkg, _, violations = rules.LAYOUT[criterion]
        out.append({"type": "rule", "id": f"cbuae.{pkg}.{violations}", "version": versions["rules"][criterion]})
    if criterion == "AC-06":
        code = versions["code"]
        out += [{"type": "rule", "id": "role baseline and Segregation of Duties matrix (access_graph.py)", "version": code["access_graph.py"]},
                {"type": "model", "id": "access graph model, mean of five GNNs", "version": sha({k: v for k, v in versions["models"].items() if k.startswith("gnn")}),
                 "threshold": round(model_threshold(ws, 4), 3)}]
    if criterion == "NW-05":
        out.append({"type": "model", "id": "traffic classifier (XGBoost)", "version": versions["models"]["flow_model.json"],
                    "threshold": round(model_threshold(ws, 5), 3)})
    return out


def observations(ws):
    with gzip.open(ws.step(6) / "observations.jsonl.gz", "rt", encoding="utf-8") as fh:
        return {(o["criterion"], o["entity"], o["period"]): o["observations"] for o in map(json.loads, fh)}


def day(t):
    return None if t is None or pd.isna(t) else f"{pd.Timestamp(t, unit='ms') if isinstance(t, int) else pd.Timestamp(t):%Y-%m-%d}"


def build(ws, only_open=False, explain=True):
    """One record per finding. The evidence is that of the last week in which the finding was seen."""
    reqs, crit = load_catalogue()
    clauses = {c["id"]: c["text"] for c in flatten(json.loads((ROOT / "catalogue" / "sample_policy.json").read_text(encoding="utf-8")))}
    approval = json.loads(BASIS.read_text(encoding="utf-8"))
    found = pd.read_csv(ws.step(6) / "findings.csv", parse_dates=["opened", "last_seen"], keep_default_na=False)
    found = found[found.open | (not only_open)]
    obs, versions = observations(ws), manifest(ws)
    start = pd.read_csv(ws.evidence / "periods.csv", parse_dates=["start"]).set_index("period").start
    inputs = {p: json.loads((ws.rule_inputs / f"period_{p:03d}.json").read_text(encoding="utf-8")) for p in found.last_week.unique()}
    why, flows = {}, {}
    if explain:
        by_model = [(r.entity, x.split(":")[0], r.last_week) for r in found[found.criterion == "AC-06"].itertuples()
                    for x in r.detail.split(";") if "conflicts" not in x]
        why = entitlement_explanations(ws, by_model) if by_model else {}
        f = pd.read_csv(ws.step(5) / "flagged_flows.csv")
        flows = flow_explanations(ws, f)
    out = []
    for r in found.itertuples():
        c, evidence = crit[r.criterion], obs[(r.criterion, r.entity, r.last_week)]
        history = {k: (a, b) for k, a, b in json.loads(r.history)}
        since = {k: day(start[a]) for k, (a, b) in history.items() if a > r.first_week and r.criterion != "AC-08"}
        ended = [f"{k} (week{'' if a == b else 's'} of {day(start[a])}{'' if a == b else f' to {day(start[b])}'})" for k, (a, b) in history.items() if b < r.last_week]
        reason = {}
        if r.criterion == "AC-06":
            reason = {e: why[(r.entity, e, r.last_week)] for e in (x.split(":")[0] for x in r.detail.split(";")) if (r.entity, e, r.last_week) in why}
        elif r.criterion == "NW-05":
            reason = {o["record"]: flows[o["record"]] for o in evidence if o["record"] in flows}
        out.append({
            "finding_id": r.finding_id, "institution": ws.name, "criterion": r.criterion, "title": c["title"],
            "cbuae": [{"article": a, "text": reqs[a]["text"]} for a in c["cbuae"]],
            "policy_clauses": [{"id": p, "text": clauses[p]} for p in c["policy_clauses"]], "pass_condition": c["pass_condition"], "method": c["method"],
            "entity": r.entity, "entity_description": describe(r.entity, inputs[r.last_week]), "determination": NONCONFORMING,
            "found": statements(r.criterion, r.detail, since), "earlier_in_this_finding": ended,
            "confidence": r.confidence, "confidence_because": because(r.criterion, r.confidence, r.detail),
            "opened": day(r.opened), "last_seen": day(r.last_seen), "open": bool(r.open), "days_open": int(r.days_open),
            "checkers": checkers(r.criterion, versions, ws),
            "approved": {k: approval[r.criterion][k] for k in ("by", "date")},
            "evidence": [{**o, "time": day(o["time"])} for o in evidence], "explanation": reason})
    return out, versions
