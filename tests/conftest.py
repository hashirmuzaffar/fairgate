import numpy as np
import pandas as pd
import pytest


def make_asr(n=4000, rates=None, seed=1):
    """Per-utterance ASR results with a chosen word error rate per accent.

    Any fixed seed is a draw from a 5% false-alarm rate, and seed 0 happens to
    be one; the calibration tests check that rate itself.
    """
    rates = rates or {"US": 0.08, "UK": 0.08, "IN": 0.08}
    rng = np.random.default_rng(seed)
    accents = list(rates)
    accent = rng.choice(accents, n)
    gender = rng.choice(["F", "M"], n)
    words = rng.integers(5, 30, n)
    errors = rng.binomial(words, np.array([rates[a] for a in accent]))
    return pd.DataFrame({"accent": accent, "gender": gender, "words": words, "errors": errors})


def make_clf(n=4000, tpr=None, seed=0, labels=(0, 1)):
    """Binary classifier results with a chosen true positive rate per group."""
    tpr = tpr or {"A": 0.8, "B": 0.8}
    rng = np.random.default_rng(seed)
    group = rng.choice(list(tpr), n)
    y = rng.random(n) < 0.5
    hit = rng.random(n) < np.array([tpr[g] for g in group])
    p = np.where(y, hit, rng.random(n) < 0.2)
    neg, pos = labels
    return pd.DataFrame(
        {"group": group, "label": np.where(y, pos, neg), "pred": np.where(p, pos, neg)}
    )


@pytest.fixture
def asr():
    return make_asr


@pytest.fixture
def clf():
    return make_clf
