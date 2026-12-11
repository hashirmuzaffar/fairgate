import json

import numpy as np
import pandas as pd
import pytest

import fairgate
from fairgate import _audit


def wer(df, **kw):
    kw.setdefault("n_boot", 1000)
    return fairgate.audit(df, "wer", "accent", errors="errors", total="words", **kw)


def test_real_gap_fails(asr):
    r = wer(asr(rates={"US": 0.08, "UK": 0.08, "IN": 0.13}))
    assert not r.passed
    assert list(r.failures["slice"]) == ["accent=IN"]
    row = r.failures.iloc[0]
    assert row.ci_low > 0 and row.ci_low < row.gap < row.ci_high


def test_no_gap_passes(asr):
    r = wer(asr())
    assert r.passed
    assert set(r.table["status"]) <= {"ok", "watch"}


def test_gap_within_tolerance_passes(asr):
    df = asr(rates={"US": 0.08, "UK": 0.08, "IN": 0.10})
    assert not wer(df).passed
    assert wer(df, max_gap=0.05).passed


def test_better_group_does_not_fail(asr):
    r = wer(asr(rates={"US": 0.08, "UK": 0.08, "IN": 0.02}))
    # IN is far better, which leaves US and UK genuinely worse than the rest.
    assert set(r.failures["slice"]) == {"accent=US", "accent=UK"}
    assert r.table.set_index("slice").loc["accent=IN", "status"] == "ok"


def test_direction_override(asr):
    df = asr(rates={"US": 0.08, "UK": 0.08, "IN": 0.02})
    r = wer(df, higher_is_better=True)
    assert list(r.failures["slice"]) == ["accent=IN"]


def test_two_sided_metric_fails_either_way(clf):
    df = clf(tpr={"A": 0.8, "B": 0.5})
    r = fairgate.audit(df, "selection_rate", "group", pred="pred", n_boot=1000)
    assert r.higher_is_better is None
    # Both slices differ from their complement, one upward and one downward.
    assert set(r.failures["slice"]) == {"group=A", "group=B"}


def test_small_slices_are_not_judged(asr):
    df = asr(n=3000, rates={"US": 0.08, "UK": 0.08, "IN": 0.08})
    tiny = pd.DataFrame(
        {"accent": ["NG"] * 10, "gender": ["F"] * 10, "words": [10] * 10, "errors": [9] * 10}
    )
    r = wer(pd.concat([df, tiny], ignore_index=True))
    row = r.table.set_index("slice").loc["accent=NG"]
    assert row.status == "too small"
    assert np.isnan(row.p)
    assert r.passed
    assert "too few examples" in r.summary()


def test_min_group_size_counts_denominator(clf):
    # tpr only counts actual positives.
    df = clf(n=200)
    r = fairgate.audit(
        df, "tpr", "group", label="label", pred="pred", min_group_size=60, n_boot=500
    )
    assert (r.table["n"] < 100).all()
    assert set(r.table["n"]) == {int(((df.group == g) & (df.label == 1)).sum()) for g in ("A", "B")}


def test_intersections(asr):
    df = asr(n=3000)
    r = fairgate.audit(df, "wer", ["accent", "gender"], errors="errors", total="words", n_boot=500)
    assert len(r.table) == 3 + 2 + 6
    one = fairgate.audit(
        df, "wer", ["accent", "gender"], errors="errors", total="words", intersections=1, n_boot=500
    )
    assert len(one.table) == 5


def test_missing_group_values_form_their_own_slice(asr):
    df = asr(n=2000)
    df.loc[:99, "accent"] = None
    r = wer(df)
    assert "accent=(missing)" in set(r.table["slice"])


def test_reproducible(asr):
    df = asr(rates={"US": 0.08, "UK": 0.08, "IN": 0.1})
    pd.testing.assert_frame_equal(wer(df).table, wer(df).table)


def test_large_slices_use_normal_approximation(monkeypatch, asr):
    df = asr(n=3000, rates={"US": 0.08, "UK": 0.08, "IN": 0.12})
    boot = wer(df, n_boot=4000).table.set_index("slice")
    monkeypatch.setattr(_audit, "BOOTSTRAP_MAX_N", 10)
    normal = wer(df, n_boot=4000).table.set_index("slice")
    width = lambda t: t.ci_high - t.ci_low  # noqa: E731
    np.testing.assert_allclose(width(normal), width(boot), rtol=0.15)
    assert list(normal.index[normal.status == "fail"]) == ["accent=IN"]


def test_report_formats(asr):
    r = wer(asr(rates={"US": 0.08, "UK": 0.08, "IN": 0.13}))
    md = r.to_markdown()
    assert md.startswith("### fairgate: FAIL") and "| accent=IN |" in md
    assert "<table>" in r.to_html()
    d = json.loads(json.dumps(r.to_dict()))
    assert d["passed"] is False and d["slices"][0]["slice"] == "accent=IN"
    assert "accent=IN" in str(r)


def test_assert_fair(asr):
    with pytest.raises(AssertionError, match="accent=IN"):
        fairgate.assert_fair(
            asr(rates={"US": 0.08, "UK": 0.08, "IN": 0.13}),
            "wer",
            "accent",
            errors="errors",
            total="words",
            n_boot=500,
        )
    assert fairgate.assert_fair(
        asr(), "wer", "accent", errors="errors", total="words", n_boot=500
    ).passed


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"confidence": 1.2}, "confidence"),
        ({"max_gap": -1}, "max_gap"),
        ({"min_group_size": 1}, "min_group_size"),
        ({"intersections": 0}, "intersections"),
        ({"n_boot": 10}, "n_boot"),
    ],
)
def test_bad_arguments(asr, kw, match):
    with pytest.raises(ValueError, match=match):
        wer(asr(n=200), **kw)


def test_unknown_group_column(asr):
    with pytest.raises(KeyError, match="dialect"):
        fairgate.audit(asr(n=100), "wer", "dialect", errors="errors", total="words")


def test_undefined_metric():
    df = pd.DataFrame({"g": ["a", "b"] * 20, "label": [0] * 40, "pred": [0, 1] * 20})
    with pytest.raises(ValueError, match="undefined"):
        fairgate.audit(df, "tpr", "g", label="label", pred="pred")
