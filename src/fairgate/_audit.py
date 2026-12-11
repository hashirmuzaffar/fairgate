"""The audit: slice the data, compare each slice with the rest, decide."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ._metrics import Metric, get_metric
from ._result import AuditResult

_UNSET: Any = object()
MISSING = "(missing)"

# A side with more examples than this is summarised by its delta-method
# normal approximation instead of being resampled. At that size the normal
# approximation is accurate, and resampling would dominate the run time.
BOOTSTRAP_MAX_N = 20_000
_CHUNK_ELEMENTS = 4_000_000


def audit(
    data: pd.DataFrame | Mapping[str, Sequence],
    metric: str | Metric,
    groups: str | Sequence[str],
    *,
    label: str | None = None,
    pred: str | None = None,
    score: str | None = None,
    errors: str | None = None,
    total: str | None = None,
    pos_label=None,
    higher_is_better: bool | None = _UNSET,
    max_gap: float = 0.0,
    confidence: float = 0.95,
    min_group_size: int = 30,
    intersections: int = 2,
    n_boot: int = 2000,
    seed: int = 0,
) -> AuditResult:
    """Audit a model's per-example results for gaps between groups.

    Each slice of the data (``accent=IN``, or ``accent=IN & gender=F`` when
    ``intersections`` allows) is compared with everyone outside it. A slice
    *fails* when it is worse than the rest by more than ``max_gap`` with the
    given ``confidence``, after correcting for the number of slices tested
    (Holm). Slices with fewer than ``min_group_size`` examples
    are reported but never judged.

    Parameters
    ----------
    data
        One row per example: a DataFrame or a dict of equal-length columns.
    metric
        A metric name (see ``fairgate.METRICS``) or a :class:`Metric`.
    groups
        Column or columns holding group membership.
    label, pred, score, errors, total
        Names of the columns the metric reads.
    pos_label
        The positive outcome for rate metrics. Required unless the labels
        are 0/1 or -1/1.
    higher_is_better
        Override the metric's direction. ``None`` treats a gap in either
        direction as harm.
    max_gap
        Tolerance: gaps up to this size never fail.
    confidence
        Confidence level for intervals and the failure decision.
    min_group_size
        Slices (and their complements) with fewer examples are not judged.
        For rate metrics the count is of examples in the rate's denominator,
        e.g. actual positives for ``tpr``.
    intersections
        Largest number of group columns combined into one slice.
    n_boot
        Bootstrap resamples per slice.
    seed
        Seed for the resampling, so results are reproducible.
    """
    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    m = get_metric(metric)
    hib = m.higher_is_better if higher_is_better is _UNSET else higher_is_better
    group_cols = [groups] if isinstance(groups, str) else list(groups)

    if len(df) == 0:
        raise ValueError("the data has no rows.")
    if not group_cols:
        raise ValueError("pass at least one group column.")
    for g in group_cols:
        if g not in df.columns:
            raise KeyError(f"group column {g!r} is not in the data.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1, e.g. 0.95.")
    if max_gap < 0:
        raise ValueError("max_gap must be zero or positive.")
    if min_group_size < 2:
        raise ValueError("min_group_size must be at least 2.")
    if intersections < 1:
        raise ValueError("intersections must be at least 1.")
    if n_boot < 200:
        raise ValueError("n_boot must be at least 200 for stable intervals.")

    roles = {"label": label, "pred": pred, "score": score, "errors": errors, "total": total}
    num, den = m.compute(df, roles, pos_label)
    if den.sum() <= 0:
        raise ValueError(
            f"metric {m.name!r} is undefined on this data (its denominator is zero; "
            "for example tpr with no actual positives)."
        )
    overall = float(num.sum() / den.sum())

    alpha = 1 - confidence
    direction = 0 if hib is None else (-1 if hib else 1)
    rows = []
    for i, (key, idx) in enumerate(_slices(df, group_cols, intersections)):
        mask = np.zeros(len(df), dtype=bool)
        mask[idx] = True
        rows.append(
            _compare(
                key,
                num[mask],
                den[mask],
                num[~mask],
                den[~mask],
                direction=direction,
                max_gap=max_gap,
                alpha=alpha,
                min_group_size=min_group_size,
                n_boot=n_boot,
                rng=np.random.default_rng([seed, i]),
            )
        )

    table = pd.DataFrame(rows)
    tested = table["p"].notna()
    table["q"] = np.nan
    if tested.any():
        table.loc[tested, "q"] = _holm(table.loc[tested, "p"].to_numpy())
    table["status"] = [_status(p, q, alpha) for p, q in zip(table["p"], table["q"], strict=True)]
    order = {"fail": 0, "watch": 1, "ok": 2, "too small": 3}
    table["_order"] = table["status"].map(order)
    table = (
        table.sort_values(["_order", "harm"], ascending=[True, False], na_position="last")
        .drop(columns=["_order", "harm"])
        .reset_index(drop=True)
    )

    return AuditResult(
        metric=m.name,
        higher_is_better=hib,
        max_gap=max_gap,
        confidence=confidence,
        min_group_size=min_group_size,
        overall=overall,
        n=len(df),
        table=table,
    )


def _slices(df: pd.DataFrame, groups: list[str], depth: int):
    keys = {g: df[g].astype(object).where(df[g].notna(), MISSING) for g in groups}
    out = []
    for k in range(1, min(depth, len(groups)) + 1):
        for combo in itertools.combinations(groups, k):
            frame = pd.DataFrame({g: keys[g] for g in combo})
            found = frame.groupby(list(combo), sort=False).indices
            for values, idx in sorted(found.items(), key=lambda kv: str(kv[0])):
                if not isinstance(values, tuple):
                    values = (values,)
                out.append((tuple(zip(combo, values, strict=True)), idx))
    return out


def _slice_name(key) -> str:
    return " & ".join(f"{col}={val}" for col, val in key)


def _value(num: np.ndarray, den: np.ndarray) -> float:
    d = den.sum()
    return float(num.sum() / d) if d > 0 else math.nan


def _draws(num: np.ndarray, den: np.ndarray, n_boot: int, rng) -> np.ndarray:
    """Resampled values of sum(num)/sum(den), resampling examples."""
    n = len(num)
    if n > BOOTSTRAP_MAX_N:
        total = den.sum()
        value = num.sum() / total
        se = math.sqrt(float(np.sum((num - value * den) ** 2))) / total
        return rng.normal(value, se, n_boot)
    out = np.empty(n_boot)
    chunk = max(1, _CHUNK_ELEMENTS // n)
    with np.errstate(invalid="ignore", divide="ignore"):
        for start in range(0, n_boot, chunk):
            stop = min(start + chunk, n_boot)
            idx = rng.integers(0, n, size=(stop - start, n))
            out[start:stop] = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    out[~np.isfinite(out)] = np.nan
    return out


def _compare(
    key, num_g, den_g, num_r, den_r, *, direction, max_gap, alpha, min_group_size, n_boot, rng
):
    n_g = int(np.count_nonzero(den_g))
    n_r = int(np.count_nonzero(den_r))
    value = _value(num_g, den_g)
    rest = _value(num_r, den_r)
    gap = value - rest
    row = {
        "slice": _slice_name(key),
        "attributes": len(key),
        "n": n_g,
        "value": value,
        "rest": rest,
        "gap": gap,
        "ci_low": math.nan,
        "ci_high": math.nan,
        "p": math.nan,
        "harm": math.nan,
    }
    if n_g < min_group_size or n_r < min_group_size:
        return row

    gaps = _draws(num_g, den_g, n_boot, rng) - _draws(num_r, den_r, n_boot, rng)
    gaps = gaps[~np.isnan(gaps)]
    lo, hi = np.quantile(gaps, [alpha / 2, 1 - alpha / 2])
    b = len(gaps)
    if direction == 0:
        # Harm is a gap in either direction: H0 is |gap| <= max_gap.
        up = (np.count_nonzero(gaps <= max_gap) + 1) / (b + 1)
        down = (np.count_nonzero(gaps >= -max_gap) + 1) / (b + 1)
        p = min(1.0, 2 * min(up, down))
        harm = abs(gap)
    else:
        # H0 is "the slice is at most max_gap worse than the rest".
        p = (np.count_nonzero(direction * gaps <= max_gap) + 1) / (b + 1)
        harm = direction * gap
    row.update(ci_low=float(lo), ci_high=float(hi), p=float(p), harm=float(harm))
    return row


def _holm(p: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values.

    Holm controls the chance of *any* false failure (the family-wise error
    rate) under every dependence between slices. Slices compared with the
    rest of the data are negatively dependent (one slice being high pushes
    the rest low), which Benjamini-Hochberg does not cover, and "the gate
    fails fair data at most 5% of the time" is the promise a CI check
    should keep.
    """
    m = len(p)
    order = np.argsort(p)
    scaled = p[order] * (m - np.arange(m))
    adjusted = np.minimum(np.maximum.accumulate(scaled), 1.0)
    out = np.empty(m)
    out[order] = adjusted
    return out


def _status(p: float, q: float, alpha: float) -> str:
    if math.isnan(p):
        return "too small"
    if q < alpha:
        return "fail"
    if p < alpha:
        return "watch"
    return "ok"
