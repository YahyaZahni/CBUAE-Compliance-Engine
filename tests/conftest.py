"""Shared fixtures. Most tests check the outputs of `python reproduce.py` on the built-in sample; a test whose outputs do not
exist yet is skipped, not failed."""
import json

import pandas as pd
import pytest

from cbuae_conformity.config import load_config, workspace


@pytest.fixture(scope="session")
def ws():
    w = workspace("sample")
    if not w.reference.exists():
        pytest.skip("run `python reproduce.py` first")
    return w


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def key(ws):
    return pd.read_csv(ws.evidence / "truth" / "answer_key_technical.csv")


@pytest.fixture(scope="session")
def need(ws):
    """need(8, "records.json") returns the path of a step's output, or skips the test."""
    def path(step, name):
        p = ws.step(step) / name
        if not p.exists():
            pytest.skip(f"run `python -m cbuae_conformity.step{step}` first")
        return p
    return path


@pytest.fixture(scope="session")
def records(need):
    return json.loads(need(8, "records.json").read_text(encoding="utf-8"))
