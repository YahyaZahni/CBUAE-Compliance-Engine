"""Scoring shared by every step, so that all results are computed the same way.

A case is criterion x entity x period; the positive class is `nonconforming`. The same entity is assessed every week and
its cases are not independent, so confidence intervals and the second McNemar p-value treat the entity, not the week,
as the unit of observation.
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest

CASE = ["criterion", "entity", "period"]


def rates(tp, fp, fn, tn=0):
    """Precision, recall, F1 and Matthews correlation from (arrays of) confusion counts; 0 where undefined."""
    tp, fp, fn, tn = (np.asarray(x, float) for x in (tp, fp, fn, tn))

    def div(a, b):
        return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=np.asarray(b) > 0)
    return {"precision": div(tp, tp + fp), "recall": div(tp, tp + fn), "f1": div(2 * tp, 2 * tp + fp + fn),
            "mcc": div(tp * tn - fp * fn, np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))}


def align(det, key):
    """Answer-key cases with the determination of a method. A case the method did not assess is `none`: a miss if it is
    nonconforming, and no credit if it is conforming (counted in cases_not_assessed)."""
    m = key.merge(det[CASE + ["determination"]], on=CASE, how="left")
    m["determination"] = m.determination.fillna("none")
    return m


def score_cases(det, key):
    m = align(det, key)
    y, p = m.truth.eq("nonconforming"), m.determination.eq("nonconforming")
    n = {"tp": int((y & p).sum()), "fp": int((~y & p).sum()), "fn": int((y & ~p).sum()), "tn": int((~y & ~p).sum())}
    return {**n, **{k: float(v) for k, v in rates(**n).items()}, "cases": len(m),
            "cases_not_assessed": int(m.determination.eq("none").sum())}


def f1_interval(det, key, n=1000, seed=0):
    """95% bootstrap interval of F1, resampling entities."""
    m = align(det, key)
    y, p = m.truth.eq("nonconforming"), m.determination.eq("nonconforming")
    g = pd.DataFrame({"e": m.criterion + "|" + m.entity, "tp": y & p, "fp": ~y & p, "fn": y & ~p}).groupby("e").sum().to_numpy(float)
    g = g[g.sum(1) > 0]                                     # entities that are never flagged and never bad change nothing
    if not len(g):
        return (0.0, 0.0)
    w = np.random.default_rng(seed).multinomial(len(g), np.full(len(g), 1 / len(g)), n)
    f1 = rates(*(w @ g).T)["f1"]
    return tuple(float(x) for x in np.quantile(f1, [0.025, 0.975]))


def mcnemar(a, b, key):
    """Exact McNemar test on paired cases of two methods, and the same test with one vote per entity (which method was
    right in more of the entity's weeks)."""
    m = align(a, key).rename(columns={"determination": "a"})
    m["b"] = align(b, key).determination.to_numpy()
    d = m.a.eq(m.truth).astype(int) - m.b.eq(m.truth).astype(int)
    e = np.sign(d.groupby([m.criterion, m.entity]).sum())

    def p(x):
        n1, n2 = int((x > 0).sum()), int((x < 0).sum())
        return n1, n2, float(binomtest(n1, n1 + n2, 0.5).pvalue) if n1 + n2 else 1.0
    (n10, n01, p1), (e10, e01, p2) = p(d), p(e)
    return {"a_right_b_wrong": n10, "a_wrong_b_right": n01, "p_value": p1,
            "entities_a_better": e10, "entities_b_better": e01, "p_value_by_entity": p2}


def best_threshold(score, y, already=None):
    """Threshold on a case score that maximises F1 (flag if score >= threshold). `already`: cases another checker flags
    whatever the threshold. The threshold is placed halfway between the lowest flagged and the highest unflagged score, so
    that it does not sit on a single validation case; it is infinite if flagging more cases does not help. If the
    validation cases leave nothing to find, it is put one unit above the highest score seen."""
    y = np.asarray(y, bool)
    already = np.zeros(len(y), bool) if already is None else np.asarray(already, bool)
    s = np.where(already, np.inf, score)
    if not (y & ~already).any():
        return float(np.max(s[np.isfinite(s)], initial=-1.0) + 1)
    o = np.argsort(-s, kind="stable")
    s, hits = s[o], np.cumsum(y[o])
    cut = np.append(s[1:] < s[:-1], True) & (s > -np.inf)                 # it can only fall between two different scores
    f1 = np.where(cut, 2 * hits / (np.arange(1, len(s) + 1) + max(1, y.sum())), 0)
    k = int(np.argmax(f1))
    if f1[k] == 0 or np.isinf(s[k]):
        return float("inf")
    below = s[k + 1] if k + 1 < len(s) and s[k + 1] > -np.inf else s[k] - 1
    return float((s[k] + below) / 2)
