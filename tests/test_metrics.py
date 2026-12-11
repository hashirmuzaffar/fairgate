import numpy as np
import pandas as pd
import pytest

from fairgate import METRICS

DF = pd.DataFrame(
    {
        "label": [1, 1, 1, 0, 0, 0, 1, 0],
        "pred": [1, 1, 0, 1, 0, 0, 1, 1],
        "score": [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        "errors": [1, 0, 2, 0, 0, 3, 1, 1],
        "words": [10, 5, 10, 5, 10, 10, 5, 5],
    }
)
ROLES = {"label": "label", "pred": "pred", "score": "score", "errors": "errors", "total": "words"}


def value(name, df=DF, roles=ROLES, pos_label=None):
    num, den = METRICS[name].compute(df, roles, pos_label)
    return num.sum() / den.sum()


@pytest.mark.parametrize(
    "name, expected",
    [
        ("accuracy", 5 / 8),
        ("error_rate", 3 / 8),
        ("selection_rate", 5 / 8),
        ("tpr", 3 / 4),
        ("recall", 3 / 4),
        ("fnr", 1 / 4),
        ("fpr", 2 / 4),
        ("tnr", 2 / 4),
        ("precision", 3 / 5),
        ("mean", 28.5 / 8),
        ("wer", 8 / 60),
        ("cer", 8 / 60),
        ("ratio", 8 / 60),
    ],
)
def test_values(name, expected):
    assert value(name) == pytest.approx(expected)


def test_string_labels_need_pos_label():
    df = DF.assign(
        label=np.where(DF.label == 1, "yes", "no"), pred=np.where(DF.pred == 1, "yes", "no")
    )
    with pytest.raises(ValueError, match="pos_label"):
        value("tpr", df)
    assert value("tpr", df, pos_label="yes") == pytest.approx(3 / 4)


def test_pos_label_must_occur():
    with pytest.raises(ValueError, match="never appears"):
        value("selection_rate", pos_label=2)


def test_non_01_numeric_labels_need_pos_label():
    # Labels {2, 3} with a silent default of 1 would give every group a rate of 0.
    df = DF.assign(label=DF.label + 2, pred=DF.pred + 2)
    with pytest.raises(ValueError, match="positive outcome"):
        value("selection_rate", df)


def test_minus_one_one_labels_default_to_one():
    df = DF.assign(label=DF.label * 2 - 1, pred=DF.pred * 2 - 1)
    assert value("tpr", df) == pytest.approx(3 / 4)


def test_accuracy_works_for_multiclass_strings():
    df = pd.DataFrame({"label": ["a", "b", "c", "a"], "pred": ["a", "b", "a", "a"]})
    assert value("accuracy", df) == pytest.approx(3 / 4)


def test_missing_values_are_refused():
    df = DF.astype({"score": float}).copy()
    df.loc[0, "score"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        value("mean", df)


def test_missing_role_is_explained():
    with pytest.raises(ValueError, match="errors= and total="):
        METRICS["wer"].compute(DF, {}, None)


def test_negative_counts_are_refused():
    df = DF.assign(errors=DF.errors - 5)
    with pytest.raises(ValueError, match="negative"):
        value("wer", df)
