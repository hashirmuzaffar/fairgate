"""The audit result and its reports (text, Markdown, HTML, JSON)."""

from __future__ import annotations

import html
import math
from dataclasses import dataclass

import pandas as pd

_ICON = {"fail": "❌ fail", "watch": "⚠️ watch", "ok": "✅ ok", "too small": "➖ too small"}


def _num(x: float) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.3f}" if abs(x) < 100 else f"{x:.4g}"


def _signed(x: float) -> str:
    if math.isnan(x):
        return "–"
    return f"{x:+.3f}" if abs(x) < 100 else f"{x:+.4g}"


def _q(x: float) -> str:
    if math.isnan(x):
        return "–"
    return "<0.001" if x < 0.001 else f"{x:.3f}"


@dataclass
class AuditResult:
    """What :func:`fairgate.audit` returns.

    ``table`` has one row per slice, most serious first, with columns
    ``slice``, ``attributes``, ``n``, ``value``, ``rest``, ``gap``
    (slice minus rest), ``ci_low``/``ci_high`` (interval for the gap),
    ``p``, ``q`` (Holm-adjusted for the number of slices) and ``status``:

    * ``fail``: worse than the rest by more than ``max_gap``, with confidence.
    * ``watch``: would fail on its own, but not once the number of slices
      tested is accounted for. Worth a look, not proof.
    * ``ok``: no evidence of a gap beyond ``max_gap``.
    * ``too small``: too few examples to judge.
    """

    metric: str
    higher_is_better: bool | None
    max_gap: float
    confidence: float
    min_group_size: int
    overall: float
    n: int
    table: pd.DataFrame

    @property
    def passed(self) -> bool:
        return not (self.table["status"] == "fail").any()

    @property
    def failures(self) -> pd.DataFrame:
        return self.table[self.table["status"] == "fail"].reset_index(drop=True)

    def _count(self, status: str) -> int:
        return int((self.table["status"] == status).sum())

    def summary(self) -> str:
        """A few sentences saying what the audit found."""
        pct = f"{self.confidence:.0%}"
        tested = len(self.table) - self._count("too small")
        worse = "different from" if self.higher_is_better is None else "worse than"
        by = f" by more than {self.max_gap:g}" if self.max_gap > 0 else ""
        if self.passed:
            lines = [
                f"PASS · {self.metric}: no slice is {worse} the rest{by} "
                f"with {pct} confidence ({tested} slices tested)."
            ]
        else:
            f = self.failures
            listed = "; ".join(
                f"{r.slice} ({_signed(r.gap)}, {pct} CI {_signed(r.ci_low)} to {_signed(r.ci_high)})"
                for r in f.head(5).itertuples()
            )
            more = f"; and {len(f) - 5} more" if len(f) > 5 else ""
            verb = "is" if len(f) == 1 else "are"
            lines = [
                f"FAIL · {self.metric}: {len(f)} of {tested} slices {verb} {worse} the rest{by} "
                f"with {pct} confidence: {listed}{more}."
            ]
        if self._count("watch"):
            n = self._count("watch")
            lines.append(
                f"{n} slice{'s' if n > 1 else ''} to watch: a possible gap that is not "
                "conclusive once the number of slices tested is accounted for."
            )
        if self._count("too small"):
            n = self._count("too small")
            lines.append(
                f"{n} slice{'s' if n > 1 else ''} had too few examples to judge "
                f"(fewer than {self.min_group_size})."
            )
        return " ".join(lines)

    def _rows(self):
        for r in self.table.itertuples():
            ci = "–" if math.isnan(r.ci_low) else f"{_signed(r.ci_low)} to {_signed(r.ci_high)}"
            yield [
                r.slice,
                str(r.n),
                _num(r.value),
                _num(r.rest),
                _signed(r.gap),
                ci,
                _q(r.q),
                _ICON[r.status],
            ]

    def _header(self):
        pct = f"{self.confidence:.0%}"
        return ["Slice", "n", self.metric, "Rest", "Gap", f"{pct} CI (gap)", "q", "Status"]

    def to_markdown(self) -> str:
        """A Markdown report, for PR comments and CI job summaries."""
        verdict = "PASS" if self.passed else "FAIL"
        direction = {
            True: "higher is better",
            False: "lower is better",
            None: "gaps either way count",
        }[self.higher_is_better]
        out = [
            f"### fairgate: {verdict} · `{self.metric}`",
            "",
            self.summary(),
            "",
            f"Overall {self.metric} {_num(self.overall)} on {self.n} examples ({direction}; "
            f"tolerance {self.max_gap:g}).",
            "",
            "| " + " | ".join(self._header()) + " |",
            "|" + "|".join(["---"] + ["---:"] * 6 + ["---"]) + "|",
        ]
        for row in self._rows():
            row[0] = row[0].replace("|", "\\|")
            out.append("| " + " | ".join(row) + " |")
        return "\n".join(out) + "\n"

    def to_html(self) -> str:
        """A self-contained HTML report."""
        verdict = "PASS" if self.passed else "FAIL"
        colour = "#1a7f37" if self.passed else "#cf222e"
        head = "".join(f"<th>{html.escape(h)}</th>" for h in self._header())
        body = "".join(
            "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>"
            for row in self._rows()
        )
        return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>fairgate: {verdict} · {html.escape(self.metric)}</title>
<style>
body{{font:15px/1.5 system-ui,sans-serif;margin:2rem auto;max-width:960px;padding:0 1rem;color:#1f2328}}
h1{{font-size:1.4rem}} .v{{color:{colour}}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{padding:.4rem .6rem;border-bottom:1px solid #d0d7de;text-align:right}}
th:first-child,td:first-child,th:last-child,td:last-child{{text-align:left}}
</style></head><body>
<h1>fairgate: <span class="v">{verdict}</span> · {html.escape(self.metric)}</h1>
<p>{html.escape(self.summary())}</p>
<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>
</body></html>
"""

    def to_dict(self) -> dict:
        """A JSON-ready dict."""

        def clean(v):
            if isinstance(v, float) and math.isnan(v):
                return None
            if hasattr(v, "item"):
                return clean(v.item())
            return v

        return {
            "passed": self.passed,
            "metric": self.metric,
            "higher_is_better": self.higher_is_better,
            "max_gap": self.max_gap,
            "confidence": self.confidence,
            "min_group_size": self.min_group_size,
            "overall": clean(self.overall),
            "n": self.n,
            "summary": self.summary(),
            "slices": [
                {k: clean(v) for k, v in row.items()} for row in self.table.to_dict("records")
            ],
        }

    def assert_passed(self) -> AuditResult:
        """Raise ``AssertionError`` with the report if any slice failed."""
        if not self.passed:
            raise AssertionError("\n" + self.to_markdown())
        return self

    def __str__(self) -> str:
        widths = [
            max(len(h), *(len(r[i]) for r in self._rows())) for i, h in enumerate(self._header())
        ]
        line = lambda cells: "  ".join(c.ljust(w) for c, w in zip(cells, widths, strict=True))  # noqa: E731
        rows = [line(self._header()), line(["-" * w for w in widths])]
        rows += [line(r) for r in self._rows()]
        return self.summary() + "\n\n" + "\n".join(rows)

    def _repr_html_(self) -> str:
        start = self.to_html().index("<h1>")
        return self.to_html()[start:].replace("</body></html>", "")
