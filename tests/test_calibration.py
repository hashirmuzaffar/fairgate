"""Does the gate keep its promises? Simulated, so these run a little longer."""

import numpy as np

import fairgate

from .conftest import make_asr, make_clf


def test_false_alarm_rate_on_fair_data():
    # No real gap anywhere: the gate should fail in at most ~5% of runs,
    # even though each run tests 11 slices.
    fails = 0
    runs = 100
    for seed in range(runs):
        df = make_asr(n=1500, seed=seed)
        r = fairgate.audit(
            df, "wer", ["accent", "gender"], errors="errors", total="words", n_boot=500, seed=seed
        )
        fails += not r.passed
    assert fails / runs <= 0.10


def test_power_on_a_real_gap():
    caught = 0
    runs = 30
    for seed in range(runs):
        df = make_clf(n=2000, tpr={"A": 0.85, "B": 0.70}, seed=seed)
        r = fairgate.audit(df, "tpr", "group", label="label", pred="pred", n_boot=500, seed=seed)
        caught += "group=B" in set(r.failures["slice"])
    assert caught / runs >= 0.9


def test_interval_coverage():
    # The 95% interval for the gap should contain the true gap about 95% of the time.
    true_gap = 0.85 - 0.75
    covered = 0
    runs = 100
    for seed in range(runs):
        df = make_clf(n=1500, tpr={"A": 0.85, "B": 0.75}, seed=seed)
        a = df[df.group == "A"]
        b = df[df.group == "B"]
        # Compare A with B (its complement here), so the true gap is known.
        r = fairgate.audit(df, "tpr", "group", label="label", pred="pred", n_boot=500, seed=seed)
        row = r.table.set_index("slice").loc["group=A"]
        assert len(a) + len(b) == len(df)
        covered += row.ci_low <= true_gap <= row.ci_high
    assert 0.88 <= covered / runs <= 1.0
    assert np.isfinite(covered)
