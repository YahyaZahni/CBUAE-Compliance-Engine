"""Step 8, OSCAL export: findings as a NIST OSCAL 1.1.3 assessment-results document.

  finding       one nonconformity of one entity (consecutive weeks). Its target is the assessment objective of the criterion in
                the Step 1 catalogue (outputs/step1/oscal/), status not-satisfied
  observation   what one source of evidence shows about it. Its relevant evidence lists the records of that source by id
  subjects      identities as users; assets and firewall rules as inventory items
  origins       the rule engine or model that made the observation, with its version

The document is validated against NIST's JSON schema, and against what the schema cannot express: every reference resolves,
every id is unique, and every target exists in the catalogue. Ids are derived from content, so a re-run gives the same ones.
"""
import json
import re
import uuid
from datetime import datetime, timezone

import jsonschema
import pandas as pd

from .config import ROOT

NS = uuid.UUID("6f1c2b0e-8a8e-4d3b-9b8e-2f5d1c0a7e11")       # the namespace of catalogue/build_catalogue.py
PROP_NS = "urn:cbuae-conformity:oscal"
CATALOG = ROOT / "outputs" / "step1" / "oscal" / "cbuae_orm_catalog.json"
MODELS = {"access graph model": "gnn", "NetFlow (OCSF 4001) + traffic classifier": "flow"}


def uid(*parts):
    return str(uuid.uuid5(NS, "|".join(map(str, parts))))


def prop(name, value, cls=None):
    v = " ".join(str(value).split())
    return {"name": name, "ns": PROP_NS, "value": v or "none", **({"class": cls} if cls else {})}


def objective(criterion, article):
    return f"cbuae-orm-{article.replace('.', '-')}_obj_{criterion.lower()}"


def _time(day, end=False):
    return f"{day}T{'23:59:59' if end else '00:00:00'}Z"


def _finding(r, subject, tools):
    """The OSCAL finding of a record and its observations, one per source of evidence."""
    name, observations = r["institution"], []
    for source in dict.fromkeys(e["source"] for e in r["evidence"]):
        records = [e for e in r["evidence"] if e["source"] == source]
        model = MODELS.get(source)
        times = [e["time"] for e in records if e["time"]]
        observations.append({
            "uuid": uid(name, r["finding_id"], source), "title": source,
            "description": "; ".join(dict.fromkeys(e["summary"] for e in records))[:2000],
            "methods": [r["method"]], "types": ["finding"], "origins": [{"actors": [{"type": "tool", "actor-uuid": tools[model or "engine"]}]}],
            "subjects": [subject],
            "relevant-evidence": [{"description": e["summary"], "props": [prop("record-id", e["record"])] +
                                   ([prop("record-date", e["time"])] if e["time"] else [])} for e in records],
            "collected": _time(max(times), True) if times else _time(r["last_seen"], True)})
    props = [prop("finding-id", r["finding_id"]), prop("criterion", r["criterion"]), *[prop("cbuae-article", a["article"]) for a in r["cbuae"]],
             *[prop("policy-clause", p["id"]) for p in r["policy_clauses"]]]
    for c in r["checkers"]:
        props += [prop(f"{c['type']}-id", c["id"], c["type"]), prop(f"{c['type']}-version", c["version"], c["type"])]
        if "threshold" in c:
            props.append(prop("model-threshold", c["threshold"], c["type"]))
    props += [prop("rule-approved-by", r["approved"]["by"]), prop("determination", r["determination"]), prop("confidence", r["confidence"]),
              prop("confidence-reason", r["confidence_because"]), prop("first-week-starts", r["opened"]), prop("last-week-ends", r["last_seen"]),
              prop("days-open", r["days_open"]), prop("state", "open" if r["open"] else "closed")]
    f = {"uuid": uid(name, r["finding_id"]), "title": f"{r['criterion']}: {r['title']}: {r['entity']}",
         "description": r.get("summary") or f"{r['entity']} {'; '.join(r['found'])}", "props": props,
         "target": {"type": "objective-id", "target-id": objective(r["criterion"], r["cbuae"][0]["article"]), "title": r["pass_condition"],
                    "status": {"state": "not-satisfied", "reason": "fail"}},
         "related-observations": [{"observation-uuid": o["uuid"]} for o in observations]}
    if r["explanation"]:
        f["remarks"] = "Explanation of the model's judgement: " + json.dumps(r["explanation"], ensure_ascii=False)
    return f, observations


def document(records, versions, start, end, title):
    """The assessment-results document for a list of records (record.build). start, end: first and last day assessed."""
    name = versions["institution"]
    tools = {k: uid(name, "component", k, v) for k, v in
             (("engine", versions["code"]["fingerprint"]), ("gnn", json.dumps(versions["models"], sort_keys=True)),
              ("flow", versions["models"]["flow_model.json"]))}
    rule_text = ", ".join(f"{c} {v}" for c, v in versions["rules"].items())
    done = {"state": "operational"}
    components = [
        {"uuid": tools["engine"], "type": "software", "title": "Conformity engine with Open Policy Agent rules", "description": f"Rule versions: {rule_text}",
         "props": [{"name": "version", "value": versions["code"]["fingerprint"]}], "status": done},
        {"uuid": tools["gnn"], "type": "software", "title": "Access graph model (GraphSAGE, mean of five trained networks)",
         "description": "Judges whether an approved entitlement outside the role baseline is justified (AC-06).",
         "props": [prop(k.replace("_", "-"), v) for k, v in versions["models"].items() if k.startswith(("gnn", "ac06"))], "status": done},
        {"uuid": tools["flow"], "type": "software", "title": "Traffic classifier (XGBoost)",
         "description": "Judges whether a flow on the port of an encrypted service is cleartext (NW-05).",
         "props": [prop(k.replace("_", "-"), v) for k, v in versions["models"].items() if k.startswith(("flow", "nw05"))], "status": done}]
    users, items, findings, observations = {}, {}, [], []
    for r in records:
        person = re.match(r"[A-Z]:", r["entity"]) is not None
        u = uid(name, "subject", r["entity"])
        text = r["entity_description"] or r["entity"]
        if person:
            users.setdefault(u, {"uuid": u, "title": r["entity"], "description": text})
        else:
            items.setdefault(u, {"uuid": u, "description": f"{r['entity']}: {text}", "props": [{"name": "asset-id", "value": r["entity"]}]})
        f, obs = _finding(r, {"subject-uuid": u, "type": "user" if person else "inventory-item", "title": r["entity"]}, tools)
        findings.append(f)
        observations += obs
    controls = sorted({f"cbuae-orm-{a['article'].replace('.', '-')}" for r in records for a in r["cbuae"]})
    objectives = sorted({objective(r["criterion"], a["article"]) for r in records for a in r["cbuae"]})
    plan = uid("criteria-catalogue")
    result = {"uuid": uid(name, "result", start, end), "title": title, "description":
              "Continuous assessment, one determination per criterion, entity and week. Every nonconformity is a finding; the share of entities in "
              "conformity is reported per requirement in the scoreboard. No overall compliance score is given.",
              "start": _time(start), "end": _time(end, True),
              "local-definitions": {**({"inventory-items": list(items.values())} if items else {}), **({"users": list(users.values())} if users else {}),
                                    "assessment-assets": {"components": components, "assessment-platforms": [
                                        {"uuid": uid(name, "platform"), "title": "CBUAE conformity engine",
                                         "uses-components": [{"component-uuid": u} for u in tools.values()]}]}},
              "reviewed-controls": {"control-selections": [{"include-controls": [{"control-id": c} for c in controls]}],
                                    "control-objective-selections": [{"include-objectives": [{"objective-id": o} for o in objectives]}]},
              "observations": observations, "findings": findings}
    return {"assessment-results": {
        "uuid": uid(name, "assessment-results", start, end, len(records)),
        "metadata": {"title": title, "last-modified": datetime.now(timezone.utc).replace(microsecond=0).isoformat(), "version": "1.0", "oscal-version": "1.1.3",
                     "remarks": "Research prototype on synthetic or composed data. It describes no real institution."},
        "import-ap": {"href": f"#{plan}", "remarks": "The assessment plan is the criteria catalogue of Step 1: criteria, pass conditions, evidence and methods."},
        "results": [result],
        "back-matter": {"resources": [{"uuid": plan, "title": "Criteria catalogue (OSCAL catalog)", "rlinks": [{"href": "outputs/step1/oscal/cbuae_orm_catalog.json"}]}]}}}


def problems(doc, limit=20):
    """Violations of NIST's schema, then of the rules it cannot express."""
    raw = (ROOT / "vendor" / "oscal_assessment-results_schema.json").read_text(encoding="utf-8")
    raw = raw.replace("\\\\p{L}", "[^\\\\W\\\\d_]").replace("\\\\p{N}", "\\\\d")          # Unicode classes Python's re does not know
    out = [f"{'/'.join(map(str, e.path))}: {e.message[:200]}" for _, e in zip(range(limit), jsonschema.Draft7Validator(json.loads(raw)).iter_errors(doc))]
    r = doc["assessment-results"]["results"][0]
    catalog = CATALOG.read_text(encoding="utf-8")
    objectives = set(re.findall(r'"id": "([^"]+_obj_[^"_]+)"', catalog))
    observed = [o["uuid"] for o in r["observations"]]
    subjects = {x["uuid"] for k in ("users", "inventory-items") for x in r["local-definitions"].get(k, [])}
    tools = {c["uuid"] for c in r["local-definitions"]["assessment-assets"]["components"]}
    ids = observed + [f["uuid"] for f in r["findings"]] + sorted(subjects) + sorted(tools)
    out += [f"id used twice: {i}" for i in sorted({i for i, n in pd.Series(ids).value_counts().items() if n > 1})]
    linked = {o["observation-uuid"] for f in r["findings"] for o in f["related-observations"]}
    out += [f"observation missing: {x}" for x in linked - set(observed)] + [f"observation of no finding: {x}" for x in set(observed) - linked]
    out += [f"subject missing: {s['subject-uuid']}" for o in r["observations"] for s in o["subjects"] if s["subject-uuid"] not in subjects]
    out += [f"origin missing: {a['actor-uuid']}" for o in r["observations"] for g in o["origins"] for a in g["actors"] if a["actor-uuid"] not in tools]
    out += [f"objective not in the catalogue: {f['target']['target-id']}" for f in r["findings"] if f["target"]["target-id"] not in objectives]
    return out
