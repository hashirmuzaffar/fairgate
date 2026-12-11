"""Metrics, each reduced to a ratio of per-example sums.

Every metric fairgate supports can be written as ``sum(num) / sum(den)`` over
the examples in a slice: accuracy is ``num = correct, den = 1``, a true
positive rate is ``num = predicted positive and actually positive,
den = actually positive``, a word error rate is ``num = word errors,
den = reference words``. Writing them this way lets one resampling routine
and one delta-method formula serve all of them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

Components = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class Metric:
    """A metric fairgate can audit.

    ``needs`` names the column roles the metric reads (``label``, ``pred``,
    ``score``, ``errors``, ``total``). ``higher_is_better`` decides which
    direction counts as harm: ``True`` (accuracy), ``False`` (error rates)
    or ``None`` when a difference in either direction matters (selection
    rate, i.e. demographic parity).
    """

    name: str
    needs: tuple[str, ...]
    higher_is_better: bool | None
    description: str
    compute_fn: Callable[[Mapping[str, np.ndarray], object], Components]
    uses_pos_label: bool = False

    def compute(
        self, df: pd.DataFrame, roles: Mapping[str, str | None], pos_label=None
    ) -> Components:
        missing = [r for r in self.needs if roles.get(r) is None]
        if missing:
            wanted = " and ".join(f"{r}=" for r in missing)
            raise ValueError(
                f"metric {self.name!r} needs {wanted} "
                f"(the column{'s' if len(missing) > 1 else ''} holding "
                + ", ".join(_ROLE_HELP[r] for r in missing)
                + ")."
            )
        cols = {}
        for role in self.needs:
            column = roles[role]
            if column not in df.columns:
                raise KeyError(f"column {column!r} (given as {role}=) is not in the data.")
            values = df[column]
            n_missing = int(values.isna().sum())
            if n_missing:
                raise ValueError(
                    f"column {column!r} has {n_missing} missing value"
                    f"{'s' if n_missing > 1 else ''}. Drop or fill them before auditing, "
                    "so that nothing is silently left out."
                )
            if role in ("score", "errors", "total"):
                if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
                    raise TypeError(f"column {column!r} ({role}=) must be numeric.")
                values = values.astype(float)
                if role in ("errors", "total") and (values < 0).any():
                    raise ValueError(f"column {column!r} ({role}=) has negative values.")
            cols[role] = values.to_numpy()
        if self.uses_pos_label:
            pos_label = resolve_pos_label(
                [cols[r] for r in ("label", "pred") if r in cols], pos_label
            )
        num, den = self.compute_fn(cols, pos_label)
        return np.asarray(num, dtype=float), np.asarray(den, dtype=float)


_ROLE_HELP = {
    "label": "the true outcome for each example",
    "pred": "the model's prediction for each example",
    "score": "a numeric score per example",
    "errors": "the error count per example",
    "total": "the reference length per example (e.g. words)",
}


def resolve_pos_label(arrays: list[np.ndarray], pos_label=None):
    """Return the positive label, refusing to guess when it is ambiguous.

    A silent default of ``1`` turns string labels such as ``"yes"``/``"no"``
    into "nobody is ever positive", which makes every group look identical.
    fairgate raises instead.
    """
    present: set = set()
    for a in arrays:
        present.update(pd.unique(a).tolist())
    if pos_label is None:
        if present <= {0, 1} or present <= {-1, 1}:
            return 1
        shown = ", ".join(sorted(repr(v) for v in present)[:8])
        raise ValueError(
            f"can't tell which value is the positive outcome (found {shown}). "
            "Pass pos_label=..., for example pos_label='yes'."
        )
    if pos_label not in present:
        shown = ", ".join(sorted(repr(v) for v in present)[:8])
        raise ValueError(
            f"pos_label={pos_label!r} never appears in the label or prediction columns "
            f"(found {shown}). Check the value and its type."
        )
    return pos_label


def _ones(n: int) -> np.ndarray:
    return np.ones(n, dtype=float)


def _binary(cols, pos_label):
    y = (cols["label"] == pos_label).astype(float)
    p = (cols["pred"] == pos_label).astype(float)
    return y, p


def _accuracy(cols, _):
    return (cols["label"] == cols["pred"]).astype(float), _ones(len(cols["label"]))


def _error_rate(cols, _):
    return (cols["label"] != cols["pred"]).astype(float), _ones(len(cols["label"]))


def _selection_rate(cols, pos_label):
    p = (cols["pred"] == pos_label).astype(float)
    return p, _ones(len(p))


def _tpr(cols, pos_label):
    y, p = _binary(cols, pos_label)
    return p * y, y


def _fnr(cols, pos_label):
    y, p = _binary(cols, pos_label)
    return (1 - p) * y, y


def _fpr(cols, pos_label):
    y, p = _binary(cols, pos_label)
    return p * (1 - y), 1 - y


def _tnr(cols, pos_label):
    y, p = _binary(cols, pos_label)
    return (1 - p) * (1 - y), 1 - y


def _precision(cols, pos_label):
    y, p = _binary(cols, pos_label)
    return p * y, p


def _mean(cols, _):
    return cols["score"], _ones(len(cols["score"]))


def _ratio(cols, _):
    return cols["errors"], cols["total"]


_LP = ("label", "pred")

METRICS: dict[str, Metric] = {
    m.name: m
    for m in [
        Metric("accuracy", _LP, True, "share of predictions that match the label", _accuracy),
        Metric("error_rate", _LP, False, "share of predictions that miss the label", _error_rate),
        Metric(
            "selection_rate",
            ("pred",),
            None,
            "share predicted positive (demographic parity)",
            _selection_rate,
            uses_pos_label=True,
        ),
        Metric("tpr", _LP, True, "true positive rate (recall)", _tpr, uses_pos_label=True),
        Metric("fnr", _LP, False, "false negative rate", _fnr, uses_pos_label=True),
        Metric("fpr", _LP, False, "false positive rate", _fpr, uses_pos_label=True),
        Metric("tnr", _LP, True, "true negative rate", _tnr, uses_pos_label=True),
        Metric(
            "precision", _LP, True, "positive predictive value", _precision, uses_pos_label=True
        ),
        Metric("mean", ("score",), None, "average of a per-example score", _mean),
        Metric(
            "wer",
            ("errors", "total"),
            False,
            "word error rate: total errors / total reference words",
            _ratio,
        ),
        Metric(
            "cer",
            ("errors", "total"),
            False,
            "character error rate: total errors / total reference characters",
            _ratio,
        ),
        Metric("ratio", ("errors", "total"), None, "sum of one column / sum of another", _ratio),
    ]
}
METRICS["recall"] = METRICS["tpr"]


def get_metric(metric: str | Metric) -> Metric:
    if isinstance(metric, Metric):
        return metric
    try:
        return METRICS[metric]
    except KeyError:
        names = ", ".join(sorted(METRICS))
        raise ValueError(f"unknown metric {metric!r}. Choose one of: {names}.") from None
