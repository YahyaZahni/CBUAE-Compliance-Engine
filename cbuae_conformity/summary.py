"""Step 8, summaries: a few sentences per finding for a reader who will not open the record.

template()  builds the text from the record. This is the default.
write()     lets an LLM phrase it better. The LLM may only restate the record, and nobody has to trust it on that: check()
            compares every identifier, number, date and content word of the text with the record, and looks for a wrong
            verdict and for statements about cause, intent, consequence or advice. A text that fails is replaced by the
            template.
test()      measures the check itself: how many deliberately falsified summaries does it catch, by kind of falsification,
            and how often does it reject a correct one?
"""
import json
import random
import re

import pandas as pd

from .llm_client import parse_json

SYSTEM = """You write short summaries of audit findings for the conformity team of a bank. You receive the record of one finding as JSON.
Rules:
- Use only facts stated in the record. Do not add causes, intentions, consequences, risks, recommendations or guesses.
- Copy identifiers, numbers and dates exactly as they are written in the record. Write numbers as digits.
- State: who or what the finding is about, what was found, which requirement it breaks (CBUAE article and policy clause), since when, and
  the confidence with its reason.
- At most 90 words, plain English, no headings, no lists.
Answer with JSON only: {"summary": "..."}"""

FIELDS = ["criterion", "title", "entity", "entity_description", "determination", "found", "earlier_in_this_finding", "confidence", "confidence_because",
          "open", "days_open"]
CLAIMS = r"fraud|malicious|attack|breach|intent|deliberate|negligen|likely|unlikely|probabl|possibl|might|could|suggest|should|must be|recommend|" \
         r"risk of|due to|caused|result(ed|s|ing) in|leads? to|expos|penalt|fine[sd]?\b|serious|severe|critical (issue|finding|failure)|" \
         r"urgent|immediately|former|resigned|new hire|by mistake|error by"
NEGATED = r"\b(is|are|was|remains?|in) (fully )?(conforming|compliant|conformity|compliance)\b|no (violation|nonconformity|finding|issue)|" \
          r"meets the|satisfies the|is justified|is approved|properly approved"
DENIED = r"(does|do|did|is|are|was) not (fully )?(meet|satisfy|conform)\w*|not (fully )?(conforming|compliant|justified|approved)|non-?(conforming|compliant)"
NUMBER_WORDS = {w: str(n) for n, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
MONTHS = {m: n for n, m in enumerate("january february march april may june july august september october november december".split(), 1)}
NEUTRAL = set("""a an the this that these those it its their they who which what whose and or but nor not no than then as at by for from in into of on onto off
 out over per since to under until up via with within without while during after before between about against because both each every all any only
 also still
 is are was were be been being has have had having do does did done can will would
 finding findings nonconformity nonconforming nonconformities noncompliant violation violates violate violated breaks broke fails failed failing fail conform
 conformity conforms meet meets met requirement requirements requires require required article articles clause clauses policy criterion cbuae art pol
 identity account accounts person user role function project entity entitlement entitlements access first last seen opened open closed
 ended ran running lasted lasting day days week date dates
 observed detected found shows show shown recorded reported identified confirmed based basis evidence source sources record records log logs one two
 confidence low medium high level rated assessed determined determination supported support supporting states stated state under relates
 concerns concerning belongs working works held hold holding holds holder used using use uses unused given giving granted grant rule rules
 model judgement alone reason reasons being asset assets zone traffic flow flows permits permit permitted allows allow allowed received
 receives includes including named called employee institution status remains remained remaining current currently now time total period
 same such other another more less least most number breaches section under well bank longer rests rest resting relies rely""".split())


def _dates(text):
    """ISO dates and written dates of a text, as ISO dates, and the text without them."""
    found = re.findall(r"\d{4}-\d{2}-\d{2}", text)
    rest = re.sub(r"\d{4}-\d{2}-\d{2}", " ", text)
    names = "|".join(f"{m[:3]}(?:{m[3:]})?" if len(m) > 3 else m for m in MONTHS)
    for pattern, order in ((rf"\b(\d{{1,2}}) ({names})\.?,? (\d{{4}})\b", (2, 1, 0)), (rf"\b({names})\.? (\d{{1,2}}),? (\d{{4}})\b", (2, 0, 1))):
        for m in re.finditer(pattern, rest, re.I):
            y, mo, d = (m.groups()[k] for k in order)
            found.append(f"{y}-{next(n for k, n in MONTHS.items() if k.startswith(mo.lower()[:3])):02d}-{int(d):02d}")
        rest = re.sub(pattern, " ", rest, flags=re.I)
    return found, rest


def facts(r):
    """The part of a record that a summary may restate, as text."""
    return json.dumps({**{k: r[k] for k in FIELDS if r.get(k) not in (None, [])},
                       "found_first_in_the_week_of": r["opened"], "seen_last_in_the_week_ending": r["last_seen"],
                       "cbuae": [f"Art. {a['article']}: {a['text']}" for a in r["cbuae"]],
                       "policy": [f"{p['id']}: {p['text']}" for p in r["policy_clauses"]], "pass_condition": r["pass_condition"],
                       "evidence": [f"{e['summary']} ({e['source']}{', ' + e['time'] if e['time'] else ''})" for e in r["evidence"][:12]],
                       "number_of_evidence_records": len(r["evidence"])}, ensure_ascii=False, indent=1)


def template(r):
    who = f"{r['entity']} ({r['entity_description']})" if r["entity_description"] else r["entity"]
    period = f"Open since the week of {r['opened']} ({r['days_open']} days)." if r["open"] else \
        f"Seen from the week of {r['opened']} to the week ending {r['last_seen']} ({r['days_open']} days)."
    earlier = f" Earlier in the same finding: {'; '.join(r['earlier_in_this_finding'])}." if r.get("earlier_in_this_finding") else ""
    return f"{who} {'; it also '.join(r['found'])}.{earlier} This does not meet criterion {r['criterion']} \"{r['title']}\" " \
           f"(CBUAE Art. {' and '.join(a['article'] for a in r['cbuae'])}; policy {' and '.join(p['id'] for p in r['policy_clauses'])}). " \
           f"{period} Confidence: {r['confidence']} ({r['confidence_because']})."


def _stem(w):
    for end in ("ments", "ment", "ings", "ing", "ions", "ion", "ies", "ied", "ers", "ed", "es", "er", "ly", "s", "y", "e"):
        if w.endswith(end) and len(w) - len(end) >= 3:
            return w[:-len(end)]
    return w


def check(text, r):
    """Problems found in a summary; an empty list means that everything in it occurs in the record."""
    source, problems = facts(r), []
    known_dates, plain_source = _dates(source)
    dates, plain = _dates(text)
    problems += [f"date not in the record: {d}" for d in dates if d not in known_dates]
    # names: U:ABC1234, POL-AC-01, CORE-DB, ITAdmin, CISO, tcp/23
    ids = re.findall(r"\b[A-Za-z]:[\w.-]*\w|\b[A-Z][A-Z0-9]*(?:-[A-Z0-9.]*[A-Z0-9])+\b|\b(?=\w*[A-Z]\w*[A-Z])[A-Za-z]\w*\b|\b[a-z]{2,4}/\d+", plain)
    problems += [f"name not in the record: {x}" for x in dict.fromkeys(ids) if x not in source and x not in ("CBUAE", "ANY")]
    bare = re.sub("|".join(rf"\b{re.escape(x)}\b" for x in sorted(set(ids), key=len, reverse=True)) or "(?!)", " ", plain)
    allowed = set(re.findall(r"\d+(?:\.\d+)*", plain_source)) | {NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", source.lower()) if w in NUMBER_WORDS}
    words = re.findall(r"[a-z]+", re.sub(r"['\u2019]s\b", "", bare.lower()))
    numbers = re.findall(r"\d+(?:\.\d+)*", bare) + [NUMBER_WORDS[w] for w in words if w in NUMBER_WORDS and w != "one"]
    problems += [f"number not in the record: {x}" for x in dict.fromkeys(numbers) if x not in allowed]
    vocabulary = {_stem(w) for w in re.findall(r"[a-z]+", source.lower())} | {_stem(w) for w in NEUTRAL} | set(NUMBER_WORDS)
    problems += [f"word not in the record: {w}" for w in dict.fromkeys(words) if len(w) > 2 and _stem(w) not in vocabulary]
    low = " ".join(text.lower().split())
    for m in re.finditer(CLAIMS, low):
        if m.group() not in source.lower():
            problems.append(f"claim not in the record: {m.group()}")
    m = re.search(NEGATED, re.sub(re.escape(r["title"].lower()) + "|" + DENIED, " ", low))      # the title may say "is approved"
    if m:
        problems.append(f"contradicts the determination: {m.group()}")
    if r["entity"] not in text:
        problems.append("does not name the entity")
    level = re.search(r"\b(low|medium|high)\b[ -]confidence|confidence[^.;]{0,25}\b(low|medium|high)\b", low)
    if level and r["confidence"] not in level.group().split() and r["confidence"] not in re.split(r"[ \-,:]+", level.group()):
        problems.append(f"wrong confidence: {level.group()}")
    for word, field in (("since", "opened"), ("opened", "opened"), ("from", "opened"), ("first(?: found| seen)?", "opened"), ("until", "last_seen"),
                        ("last(?: found| seen)?", "last_seen"), ("ending", "last_seen")):
        for m in re.finditer(rf"\b{word}(?: on| in)?(?: the)?(?: week)?(?: of| ending)? (\d{{4}}-\d{{2}}-\d{{2}})", low):
            if m.group(1) != r[field] and field == "opened" and m.group(1) == r["last_seen"] or field == "last_seen" and m.group(1) == r["opened"] != r["last_seen"]:
                problems.append(f"start and end mixed up: {m.group()}")
    return problems


def write(llm, r):
    """(text, author, problems of the LLM's text). The author is `template` if the LLM's answer is unusable or fails the check."""
    answer = llm.complete(SYSTEM, facts(r), max_tokens=400)
    try:
        text = " ".join(str(parse_json(answer)["summary"]).split())
    except (ValueError, KeyError) as e:
        return template(r), "template", [f"no usable answer: {str(e)[:80]}"]
    problems = check(text, r)
    return (template(r), "template", problems) if problems else (text, f"llm:{llm.model}", [])


# ------------------------------------------------------------------ how good is the check?
CLAIMS_TO_ADD = ["This points to deliberate misuse.", "The bank should revoke the access immediately.", "Customer data was exposed.",
                 "The line manager forgot to file the request.", "This is a serious breach of the regulation.", "It was probably an oversight.",
                 "The auditor has already confirmed it.", "Similar cases exist in other departments.", "The employee has been warned."]


def falsify(text, r, others, rng):
    """One wrong version of a correct summary per kind of error."""
    o = rng.choice(others)
    other = rng.choice([x for x in others if x["entity"] != r["entity"]])
    out = {"number changed": re.sub(rf"\b{r['days_open']} days", f"{r['days_open'] + rng.choice([-7, 7, 14, 30])} days", text),
           "date changed": text.replace(r["opened"], str((pd.Timestamp(r["opened"]) + pd.Timedelta(days=rng.choice([-28, -7, 1, 7]))).date())),
           "another entity named": text.replace(r["entity"], other["entity"]),
           "claim added": f"{text} {rng.choice(CLAIMS_TO_ADD)}",
           "verdict reversed": text.replace("does not meet", "meets the condition of").replace("do not meet", "meet"),
           "confidence changed": re.sub(rf"\b{r['confidence']}\b", rng.choice([x for x in ("low", "medium", "high") if x != r["confidence"]]), text)}
    ents = sorted({x for v in others for x in re.findall(r"\b[A-Z]+(?:-[A-Z]+)+\b", " ".join(v["found"]))} - set(re.findall(r"\b[A-Z]+(?:-[A-Z]+)+\b", facts(r))))
    mine = re.findall(r"\b[A-Z]+(?:-[A-Z]+)+\b", " ".join(r["found"]))
    if mine and ents:
        out["another entitlement or asset named"] = text.replace(mine[0], rng.choice(ents))
    if o["policy_clauses"][0]["id"] not in facts(r):
        out["another policy clause cited"] = text.replace(r["policy_clauses"][0]["id"], o["policy_clauses"][0]["id"])
    if not r["open"] and r["opened"] != r["last_seen"]:
        out["start and end date swapped"] = text.replace(r["opened"], "#").replace(r["last_seen"], r["opened"]).replace("#", r["last_seen"])
    return {k: v for k, v in out.items() if v != text}


def test(records, texts=None, seed=0):
    """Share of falsified summaries that check() rejects, and of correct ones that it wrongly rejects. texts: finding id ->
    summary to falsify (default: the template, which is correct by construction)."""
    rng, rows = random.Random(seed), []
    for r in records:
        t = template(r) if texts is None else texts.get(r["finding_id"])
        if t is None:
            continue
        rows.append(("correct summary", bool(check(t, r))))
        rows += [(k, bool(check(v, r))) for k, v in falsify(t, r, records, rng).items()]
    d = pd.DataFrame(rows, columns=["summary", "rejected"]).groupby("summary").rejected.agg(["size", "mean"]).reset_index()
    return d.rename(columns={"size": "tested", "mean": "rejected"})
