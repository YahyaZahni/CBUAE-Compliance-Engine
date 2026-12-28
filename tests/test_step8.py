import copy
import json

import numpy as np
import pandas as pd
import pytest

from cbuae_conformity import governance, oscal, summary, validation
from cbuae_conformity.engine import CONFORMING, INSUFFICIENT, NONCONFORMING


# ------------------------------------------------------------------ records and OSCAL
def test_a_record_states_everything_an_auditor_needs(records):
    for r in records:
        assert r["cbuae"] and all(a["text"] for a in r["cbuae"]) and all(p["text"] for p in r["policy_clauses"])
        assert r["found"] and r["evidence"] and r["checkers"] and all(c["version"] for c in r["checkers"])
        assert r["determination"] == NONCONFORMING and r["confidence"] in ("low", "medium", "high") and r["confidence_because"]
        assert r["entity_description"] and r["summary"]
    by_model = [r for r in records if r["criterion"] == "AC-06" and "conflicts" not in " ".join(r["found"])]
    assert by_model and all(r["explanation"] for r in by_model)


def test_cited_grant_is_not_later_than_the_finding(records):
    for r in records:
        if r["criterion"] in ("AC-04", "AC-07"):
            grants = [e["time"] for e in r["evidence"] if e["source"].startswith("IAM entitlement")]
            assert min(grants) <= (pd.Timestamp(r["opened"]) + pd.Timedelta(days=6)).strftime("%Y-%m-%d"), r["finding_id"]


def test_oscal_is_valid_and_problems_are_found(need):
    doc = json.loads(need(8, "oscal/assessment_results.json").read_text(encoding="utf-8"))
    assert oscal.problems(doc) == []
    bad = copy.deepcopy(doc)
    r = bad["assessment-results"]["results"][0]
    r["findings"][0]["related-observations"][0]["observation-uuid"] = oscal.uid("nowhere")
    r["findings"][1]["target"]["target-id"] = "cbuae-orm-9-9_obj_ac-01"
    del r["findings"][2]["title"]
    text = " ".join(oscal.problems(bad))
    assert "observation missing" in text and "objective not in the catalogue" in text and "'title' is a required property" in text


# ------------------------------------------------------------------ summaries
RECORD = {"finding_id": "AC-04/U:ABC1234/2026-03-30", "criterion": "AC-04", "title": "Entitlements outside the role baseline are approved",
          "entity": "U:ABC1234", "entity_description": "Teller, Retail operations", "determination": NONCONFORMING,
          "found": ["holds REPORT-READ outside the role baseline without an access request approved before the grant"], "confidence": "medium",
          "confidence_because": "a rule on one source of evidence", "opened": "2026-03-30", "last_seen": "2026-07-05", "open": True, "days_open": 98,
          "cbuae": [{"article": "8.6.3", "text": "Access controls."}],
          "policy_clauses": [{"id": "POL-AC-01", "text": "Access outside the baseline requires an approved request."}],
          "pass_condition": "Every entitlement is approved.",
          "evidence": [{"record": "IAM-1", "source": "IAM log", "summary": "REPORT-READ granted to U:ABC1234", "time": "2026-04-01"}]}


def test_fact_check_accepts_what_the_record_says():
    assert summary.check(summary.template(RECORD), RECORD) == []
    assert summary.check("U:ABC1234, a Teller in Retail operations, has held REPORT-READ since 1 April 2026 without an approved request (CBUAE Art. 8.6.3, POL-AC-01). "
                         "Confidence is medium.", RECORD) == []


@pytest.mark.parametrize("text,problem", [
    ("U:ABC1234 holds REPORT-READ since 2026-04-02.", "date not in the record"),
    ("U:ABC1234 holds CORE-ADMIN.", "name not in the record"),
    ("U:ABC1234 holds REPORT-READ and this was open for 14 days.", "number not in the record"),
    ("U:ABC1234 holds REPORT-READ, probably by mistake.", "claim not in the record"),
    ("U:ABC1234 holds REPORT-READ and stole money.", "word not in the record: stole"),
    ("U:ABC1234 holds REPORT-READ and is conforming.", "contradicts the determination"),
    ("U:ABC1234 holds REPORT-READ. Confidence: high.", "wrong confidence"),
    ("A Teller holds REPORT-READ.", "does not name the entity"),
    ("U:ABC1234 holds REPORT-READ since 2026-07-05.", "start and end mixed up")])
def test_fact_check_rejects(text, problem):
    assert any(problem in p for p in summary.check(text, RECORD)), summary.check(text, RECORD)


def test_a_rejected_llm_text_is_replaced_by_the_template():
    class Llm:
        model = "scripted"

        def __init__(self, text):
            self.text = text

        def complete(self, system, user, max_tokens=0):
            return self.text
    text, author, problems = summary.write(Llm('{"summary": "U:ABC1234 committed fraud."}'), RECORD)
    assert author == "template" and problems and text == summary.template(RECORD)
    assert summary.write(Llm("no json"), RECORD)[1] == "template"
    assert summary.write(Llm('{"summary": "U:ABC1234 holds REPORT-READ."}'), RECORD)[1] == "llm:scripted"


# ------------------------------------------------------------------ governance
def test_every_rule_rests_on_an_approved_basis():
    assert governance.impact().empty, "a rule, its text or its tables changed: review it and run `governance approve`"


def test_a_changed_clause_names_the_rules_to_review(monkeypatch):
    real = governance.basis
    monkeypatch.setattr(governance, "basis", lambda c: {k: ("changed" if k == "POL-IM-02" else v) for k, v in real(c).items()})
    d = governance.impact()
    assert d.criterion.tolist() == ["AC-02"] and d.changed[0] == "POL-IM-02"


def test_recorded_determinations_were_reproduced(need):
    s = json.loads(need(8, "summary.json").read_text(encoding="utf-8"))
    assert s["determinations_different"] == 0 and s["inputs_changed"] == [] and s["determinations_recomputed"] > 20_000


def test_drift_index():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=2000), rng.normal(size=500)
    v, chance = governance.psi(a, b)
    assert v < chance < 0.2                                       # two samples of the same thing
    assert governance.psi(a, b + 1)[0] > 0.5


# ------------------------------------------------------------------ checks by people
@pytest.fixture(scope="module")
def pack(need):
    """The auditor's workbook of the last run, and its key."""
    name = json.loads(need(8, "summary.json").read_text(encoding="utf-8"))["auditor_pack"]
    p = need(8, f"validation/{name}")
    return p, pd.read_csv(p.parent / f"key_{p.stem[-8:]}.csv")


def test_blind_pack_does_not_contain_the_answers(pack):
    import openpyxl
    p, k = pack
    wb = openpyxl.load_workbook(p)
    head = [c.value for c in wb["Cases"][1]]
    answers = {row[head.index("Your determination")].value for row in wb["Cases"].iter_rows(min_row=2)}
    evidence = " ".join(str(row[head.index("Evidence")].value) for row in wb["Cases"].iter_rows(min_row=2))
    assert answers <= {None, ""} and NONCONFORMING not in evidence and "GNN" not in evidence and "log-odds" not in evidence
    n = k.groupby("determination").size()
    assert abs(n[NONCONFORMING] - n[CONFORMING]) <= 3 and INSUFFICIENT not in n


def test_a_workbook_somebody_works_on_is_never_overwritten(tmp_path):
    import openpyxl
    def write(answer):
        key = pd.DataFrame({"case": [1], "determination": [answer]})
        return validation._workbook(tmp_path, "cases", key, ["Read this."], [("Cases", ["Case", "Answer"], [[1, ""]], [5, 9])], ["yes", "no"], "Answer")
    first = write("conforming")
    wb = openpyxl.load_workbook(tmp_path / first)
    wb["Cases"]["B2"] = "yes"
    wb.save(tmp_path / first)
    assert write("conforming") == first and openpyxl.load_workbook(tmp_path / first)["Cases"]["B2"].value == "yes"
    assert write("nonconforming") != first and len(list(tmp_path.glob("key_*.csv"))) == 2      # other results: other pack, other key


def test_agreement_is_scored_from_a_filled_workbook(pack, tmp_path):
    """The scoring is tested with made-up answers; the real validation needs a person."""
    import openpyxl
    p, k = pack
    k = k.set_index("case").determination
    wb = openpyxl.load_workbook(p)
    s = wb["Cases"]
    col = [c.value for c in s[1]].index("Your determination") + 1
    for row in range(2, s.max_row + 1):
        case = s.cell(row, 1).value
        s.cell(row, col).value = None if case == 1 else {CONFORMING: NONCONFORMING, NONCONFORMING: CONFORMING}[k[case]] if case == 2 else k[case]
    wb.save(tmp_path / "filled.xlsx")
    t, empty = validation.score("auditor", tmp_path / "filled.xlsx", p.parent)
    assert empty == 1 and t.cases[0] == len(k) - 1 and t.agreement[0] == pytest.approx(1 - 1 / (len(k) - 1))
    assert t.kappa_low[0] <= t.kappa[0] <= 1
    with pytest.raises(SystemExit, match="key of this workbook"):
        validation.score("auditor", tmp_path / "filled.xlsx", tmp_path)                        # without the matching key: no score
