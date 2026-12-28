import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from cbuae_conformity.config import ROOT
from cbuae_conformity.flow_model import ENCRYPTED, FlowClassifier, classifiable, cleartext_log_odds, features, load_corpus
from cbuae_conformity.step5 import nw05_cases, nw05_flows


@pytest.fixture(scope="module")
def corpus(ws):
    return load_corpus(ws.raw / "netflow_corpus" / "corpus.csv")


def test_model_sees_no_port_address_label_or_network_fingerprint(corpus):
    """The disguised service gets the port wrong, nDPI reads the content, and TTL and window size identify the network."""
    x = features(corpus.head(50))
    assert not [c for c in x.columns if any(w in c.lower() for w in ("port", "ip", "l7", "ttl", "win", "dns", "ftp", "proto"))]
    other = corpus.head(50).assign(L4_DST_PORT=1, L7_PROTO=0)
    assert features(other).equals(x)


def test_score_is_the_log_odds_of_cleartext():
    m = np.log(np.array([[0.2, 0.3, 0.5]]))
    assert cleartext_log_odds(m, ["HTTP", "FTP", "TLS"])[0] == pytest.approx(0.0)
    assert cleartext_log_odds(m, ["HTTP", "SSH", "TLS"])[0] == pytest.approx(np.log(0.2 / 0.8))


def test_classifier_learns_and_explains_itself(corpus):
    from cbuae_conformity.explain import shap
    test = corpus.sample(frac=1, random_state=0)
    train, test = test.iloc[300:], test.iloc[:300]
    m = FlowClassifier(seed=0).fit(train, rounds=20)
    clear = ~test.app.isin(ENCRYPTED).to_numpy()
    s = m.score(test)
    assert s[clear].mean() > s[~clear].mean() + 1
    phi, const, a, b = shap(m, test)                             # the parts add up to the margin they explain
    margin = m.margins(test)
    want = [margin[n, m.classes.index(x)] - margin[n, m.classes.index(y)] for n, (x, y) in enumerate(zip(a, b))]
    assert np.allclose(phi.sum(1) + const, want, atol=1e-3)
    assert not set(a) & ENCRYPTED and set(b) <= ENCRYPTED


def test_training_does_not_depend_on_the_number_of_threads(ws, corpus):
    """XGBoost grows other trees with another number of threads: the same data must give the same model on every computer."""
    code = ("import sys; from pathlib import Path; from cbuae_conformity.flow_model import FlowClassifier, load_corpus; "
            "m = FlowClassifier(seed=0).fit(load_corpus(Path(sys.argv[1])), rounds=40); print(m.booster.get_dump(with_stats=True))")
    trees = [subprocess.run([sys.executable, "-W", "ignore", "-c", code, str(ws.raw / "netflow_corpus" / "corpus.csv")], cwd=ROOT,
                            env={**os.environ, "OMP_NUM_THREADS": n}, capture_output=True, text=True, check=True).stdout for n in ("1", "4")]
    assert len(trees[0]) > 1000 and trees[0] == trees[1]


def test_classifier_is_asked_only_what_the_port_rule_cannot_decide(ws, cfg):
    f, _ = nw05_flows(ws, cfg)
    encrypted = set(cfg.services.port[cfg.services.encrypted])
    assert set(f.L4_DST_PORT) <= encrypted and set(f.dst_asset) <= cfg.cia_assets
    assert classifiable(f).mean() > 0.9


def test_rule_and_classifier_are_combined():
    rule = pd.DataFrame({"criterion": "NW-05", "entity": ["A", "B", "C"], "period": 0, "determination": ["nonconforming", "conforming", "conforming"],
                         "detail": ["tcp/23 x1", "", ""]})
    f = pd.DataFrame({"dst_asset": ["B", "B", "C"], "period": 0})
    d = nw05_cases(rule, f, np.array([3.0, 0.5, 0.9]), 1.0).set_index("entity")
    assert d.determination.to_dict() == {"A": "nonconforming", "B": "nonconforming", "C": "conforming"}
    assert d.detail["B"] == "classifier: 1 flows look like cleartext"
