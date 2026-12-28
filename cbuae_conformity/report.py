"""Step 8, the readable report (Markdown): the state of every requirement, and one finding of each criterion in full."""
import pandas as pd


def _table(headers, rows):
    def cell(x):
        return " ".join(str(x).split()).replace("|", "\\|")
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers), *("| " + " | ".join(map(cell, r)) + " |" for r in rows)])


def _explanation(r, threshold):
    out = []
    for name, x in r["explanation"].items():
        if r["criterion"] == "AC-06":
            usual = x["score_if_all_peers_usual"]
            single = [p["score_if_usual"] for p in x["peers"]] + [c["score_without"] for c in x["connections"]]
            out.append(f"**Why the model finds {name} not justified.** Its score is {x['score']:.2f}; the engine reports a score of {threshold:.2f} or more. "
                       f"If all peer groups held and used {name} as often as is usual for justified access, the score would be {usual:.2f} and the entitlement would "
                       f"{'still be reported' if usual >= threshold else 'be accepted'}." +
                       (" No peer group and no single connection decides this case: the verdict rests on what the model learned from the training weeks about "
                        "which roles and functions are given which access." if min([usual, *single]) >= threshold else ""))
            out.append(_table(["Peer group", "Colleagues", f"hold {name}", "use it", "Score if this group were usual"],
                              [[f"{p['group']}: {p['name']}", p["colleagues"], p["hold_it"], p["use_it"], f"{p['score_if_usual']:.2f}"] for p in x["peers"]]))
            out.append("Connections in the access graph that change the score by at least 0.1 when they are deleted: " +
                       ("; ".join(f"{c['fact']} (score without it {c['score_without']:.2f})" for c in x["connections"]) or
                        "none; no single connection decides this case") + ".")
        else:
            out.append(f"**Why flow {name} looks like {x['looks_like']} rather than {x['rather_than']}.**")
            out.append(_table(["Traffic feature", "This flow", "Usual for encrypted flows", "Contribution to the score"],
                              [[f["feature"], f"{f['value']:g}", f"{f['usual_for_encrypted']:g}", f"+{f['contribution']:.2f}"] for f in x["reasons"]]))
    return out


def finding(r, thresholds, most=8):
    """One finding in full."""
    state = f"open since the week of {r['opened']}" if r["open"] else f"seen from the week of {r['opened']} to the week ending {r['last_seen']}"
    decided = "; ".join(f"{c['type']} {c['id']}, version `{c['version']}`" for c in r["checkers"])
    rows = [["Determination", f"**{r['determination']}**, confidence **{r['confidence']}** ({r['confidence_because']})"],
            ["Requirement", "; ".join(f"CBUAE Art. {a['article']}" for a in r["cbuae"])],
            ["Policy clause", "<br>".join(f"{p['id']}: {p['text']}" for p in r["policy_clauses"])], ["Pass condition", r["pass_condition"]],
            ["Decided by", decided], ["Rule approved by", f"{r['approved']['by']}, {r['approved']['date']}"], ["Finding id", f"`{r['finding_id']}`"]]
    out = [f"### {r['criterion']} {r['title']}: {r['entity']}", f"*{r['days_open']} days, {state}.*", r["summary"],
           _table(["", ""], rows), "**Evidence**",
           _table(["Record", "Source", "Date", "What it shows"], [[f"`{e['record']}`", e["source"], e["time"] or "", e["summary"]] for e in r["evidence"][:most]])]
    if len(r["evidence"]) > most:
        out.append(f"{len(r['evidence']) - most} more records are listed in the OSCAL file.")
    return out + _explanation(r, thresholds.get(r["criterion"]))


def markdown(records, board, versions, day, thresholds, authors, reader):
    """records: all findings, each with a `summary`. authors: finding id -> who wrote the summary. reader: what read the policy."""
    pick = {}
    for r in sorted(records, key=lambda r: (not r["open"], -r["days_open"], r["finding_id"])):
        pick.setdefault(r["criterion"], r)
    b = board[~board.criterion.str.startswith("DOC")]
    doc = board[board.criterion.str.startswith("DOC")]
    dash = "-"
    out = ["# Conformity report: synthetic sample institution",
           f"State on {day}, the last day of the assessed window. Written by `python -m cbuae_conformity.step8`. "
           "The institution, its people, systems and logs are synthetic; the report shows what the engine delivers, not a real bank.",
           "## Requirements", "Share of the entities in scope that conform, and how long open nonconformities have been open. There is no overall score on purpose: "
           "an average would hide a requirement that fails.",
           _table(["Criterion", "CBUAE", "In scope", "Conforming", "Nonconforming", "Insufficient evidence", "Share conforming", "Median days open", "Longest"],
                  [[f"{x.criterion} {x.title}", x.cbuae_article, x.in_scope, x.conforming, x.nonconforming, x.insufficient_evidence, f"{x.share_conforming:.0%}",
                    *(dash if pd.isna(v) else int(v) for v in (x.median_days_open, x.longest_days_open))] for x in b.itertuples()]),
           f"At document level, the policy in force addresses {int((doc.conforming > 0).sum())} of the {len(doc)} topics of CBUAE Art. 8.6 "
           f"(read by the {'LLM' if reader.startswith('llm') else 'keyword baseline'} of Step 3)." if len(doc) else "",
           "## One finding of each criterion", "The longest-open finding, or the longest one if none is open. All open findings are in "
           "[oscal/assessment_results.json](oscal/assessment_results.json), in the NIST OSCAL format."]
    for c in sorted(pick):
        r = pick[c]
        out += finding(r, thresholds)
        if authors.get(r["finding_id"], "template") != "template":
            out.append(f"<sub>Summary written by {authors[r['finding_id']].partition(':')[2]} and accepted by the automatic fact check.</sub>")
    out += ["## Versions", f"Code fingerprint `{versions['code']['fingerprint']}`; environment: " + ", ".join(f"{k} {v}" for k, v in versions["environment"].items()) + ".",
            "The full list of fingerprints (evidence, rules, models, configuration) is in `data/step8/manifest.json`; `python -m cbuae_conformity.governance verify` "
            "recomputes every determination from them and compares."]
    return "\n\n".join(x for x in out if x) + "\n"
