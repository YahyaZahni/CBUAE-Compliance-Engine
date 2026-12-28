import numpy as np
import pandas as pd
import pytest

from cbuae_conformity.metrics import align, best_threshold, f1_interval, mcnemar, rates, score_cases


def cases(rows, name="determination"):
    return pd.DataFrame(rows, columns=["criterion", "entity", "period", name])


KEY = cases([("X", e, p, "nonconforming" if e == "a" else "conforming") for e in "abc" for p in range(4)], "truth")


def test_rates():
    r = rates(8, 2, 2, 88)
    assert r["precision"] == r["recall"] == r["f1"] == pytest.approx(0.8)
    assert r["mcc"] == pytest.approx((8 * 88 - 4) / np.sqrt(10 * 10 * 90 * 90))
    assert rates(0, 0, 0, 5)["f1"] == 0                          # undefined scores are 0, not an error


def test_a_case_that_was_not_assessed_is_a_miss():
    det = cases([("X", "a", 0, "nonconforming"), ("X", "b", 0, "conforming")])
    s = score_cases(det, KEY)
    assert (s["tp"], s["fn"], s["fp"], s["cases_not_assessed"]) == (1, 3, 0, 10)
    assert align(det, KEY).determination.eq("none").sum() == 10


def test_mcnemar_counts_weeks_and_entities():
    right = KEY.rename(columns={"truth": "determination"})
    wrong = right.assign(determination=np.where(right.entity.isin(["a", "b"]), "none", right.determination))
    m = mcnemar(right, wrong, KEY)
    assert (m["a_right_b_wrong"], m["a_wrong_b_right"]) == (8, 0) and m["p_value"] == pytest.approx(2 / 2 ** 8)
    assert (m["entities_a_better"], m["p_value_by_entity"]) == (2, 0.5)      # eight weeks, but only two entities
    assert mcnemar(right, right, KEY)["p_value"] == 1


def test_interval_contains_the_score():
    rng = np.random.default_rng(0)
    key = cases([("X", f"e{e}", p, "nonconforming" if e < 10 else "conforming") for e in range(40) for p in range(3)], "truth")
    det = key.rename(columns={"truth": "determination"})
    flip = rng.random(len(det)) < 0.1
    det["determination"] = np.where(flip, "nonconforming", det.determination)
    lo, hi = f1_interval(det, key)
    assert lo < score_cases(det, key)["f1"] < hi


def test_threshold_lies_between_the_two_classes():
    assert 2 < best_threshold(np.array([5.0, 3.0, 2.0, 1.0]), [True, True, False, False]) < 3
    # nothing left to find on the validation weeks: above everything seen there
    assert best_threshold(np.array([1.0, 2.0]), [True, False], already=[True, False]) == 3
    # flagging anything would only cost precision
    assert best_threshold(np.array([9.0, 1.0]), [False, True], already=[False, False]) < 9
