"""Command line: ``fairgate audit results.csv --metric wer --groups accent ...``.

Exit status is 0 when every slice passes, 1 when a slice fails and 2 when the
command could not run (bad arguments or data).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import __version__
from ._audit import audit
from ._metrics import METRICS


def _read(path: str) -> pd.DataFrame:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(p)
    if suffix == ".tsv":
        return pd.read_csv(p, sep="\t")
    if suffix == ".parquet":
        return pd.read_parquet(p)
    if suffix in (".jsonl", ".ndjson"):
        return pd.read_json(p, lines=True)
    if suffix == ".json":
        return pd.read_json(p)
    raise ValueError(f"can't read {p.name}: use .csv, .tsv, .parquet, .json or .jsonl.")


def _coerce_label(value: str | None, df: pd.DataFrame, columns: list[str | None]):
    """Command-line values are strings; match the label column's type."""
    if value is None:
        return None
    for col in columns:
        if col and col in df.columns:
            if pd.api.types.is_bool_dtype(df[col]):
                return value.lower() in ("1", "true", "yes")
            if pd.api.types.is_integer_dtype(df[col]):
                return int(value)
            if pd.api.types.is_float_dtype(df[col]):
                return float(value)
    return value


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="fairgate", description="Fairness checks that run like tests."
    )
    ap.add_argument("--version", action="version", version=f"fairgate {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    a = sub.add_parser("audit", help="audit per-example results for gaps between groups")
    a.add_argument("file", help="results file: .csv, .tsv, .parquet, .json or .jsonl")
    a.add_argument("--metric", required=True, choices=sorted(METRICS))
    a.add_argument("--groups", required=True, help="group columns, comma separated")
    for role in ("label", "pred", "score", "errors", "total"):
        a.add_argument(f"--{role}", help=f"column holding the {role}")
    a.add_argument("--pos-label", help="the positive outcome, e.g. yes")
    direction = a.add_mutually_exclusive_group()
    direction.add_argument(
        "--higher-is-better", action="store_true", help="higher metric values are better"
    )
    direction.add_argument(
        "--lower-is-better", action="store_true", help="lower metric values are better"
    )
    direction.add_argument(
        "--two-sided", action="store_true", help="a gap in either direction counts"
    )
    a.add_argument("--max-gap", type=float, default=0.0, help="tolerated gap (default 0)")
    a.add_argument("--confidence", type=float, default=0.95, help="confidence level (default 0.95)")
    a.add_argument(
        "--min-group-size", type=int, default=30, help="smallest slice judged (default 30)"
    )
    a.add_argument(
        "--intersections", type=int, default=2, help="max group columns per slice (default 2)"
    )
    a.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples (default 2000)")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument(
        "--format", choices=["text", "md", "html", "json"], default="text", help="stdout format"
    )
    a.add_argument(
        "--report", help="also write a report here; format from the extension (.md, .html, .json)"
    )
    a.add_argument(
        "--append", action="store_true", help="append to --report instead of overwriting"
    )
    a.add_argument("--no-fail", action="store_true", help="exit 0 even when a slice fails")
    return ap


def _render(result, fmt: str) -> str:
    if fmt == "md":
        return result.to_markdown()
    if fmt == "html":
        return result.to_html()
    if fmt == "json":
        return json.dumps(result.to_dict(), indent=2) + "\n"
    return str(result) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        df = _read(args.file)
        kwargs = {}
        if args.higher_is_better:
            kwargs["higher_is_better"] = True
        elif args.lower_is_better:
            kwargs["higher_is_better"] = False
        elif args.two_sided:
            kwargs["higher_is_better"] = None
        result = audit(
            df,
            args.metric,
            [g.strip() for g in args.groups.split(",") if g.strip()],
            label=args.label,
            pred=args.pred,
            score=args.score,
            errors=args.errors,
            total=args.total,
            pos_label=_coerce_label(args.pos_label, df, [args.label, args.pred]),
            max_gap=args.max_gap,
            confidence=args.confidence,
            min_group_size=args.min_group_size,
            intersections=args.intersections,
            n_boot=args.n_boot,
            seed=args.seed,
            **kwargs,
        )
    except (ValueError, KeyError, TypeError, FileNotFoundError) as e:
        msg = e.args[0] if isinstance(e, KeyError) and e.args else e
        print(f"fairgate: error: {msg}", file=sys.stderr)
        return 2

    sys.stdout.write(_render(result, args.format))
    if args.report:
        ext = Path(args.report).suffix.lower()
        fmt = {".html": "html", ".htm": "html", ".json": "json"}.get(ext, "md")
        with open(args.report, "a" if args.append else "w", encoding="utf-8") as fh:
            fh.write(_render(result, fmt))
    return 0 if result.passed or args.no_fail else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
