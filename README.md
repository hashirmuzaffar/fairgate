# fairgate

[![PyPI](https://img.shields.io/pypi/v/fairgate)](https://pypi.org/project/fairgate/)
[![Python](https://img.shields.io/pypi/pyversions/fairgate)](https://pypi.org/project/fairgate/)
[![CI](https://github.com/hashirmuzaffar/fairgate/actions/workflows/ci.yml/badge.svg)](https://github.com/hashirmuzaffar/fairgate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

fairgate is an open-source Python library, command-line tool and GitHub Action for fairness testing of machine learning models in CI. `pip install fairgate`

**Fairness checks that run like tests.** fairgate tells you whether your model is worse for some group of people, by how much, and whether the gap is real or just noise. It works with any model, and it fails your build when a real gap appears.

```text
FAIL · wer: 3 of 11 slices are worse than the rest by more than 0.01 with 95% confidence:
accent=Indian (+0.034, 95% CI +0.029 to +0.039); ... 3 slices had too few examples to judge (fewer than 30).

Slice                       n     wer    Rest   Gap     95% CI (gap)      q      Status
--------------------------  ----  -----  -----  ------  ----------------  -----  -----------
accent=Indian               999   0.116  0.083  +0.034  +0.029 to +0.039  0.005  ❌ fail
accent=Indian & gender=F    469   0.117  0.087  +0.030  +0.023 to +0.038  0.005  ❌ fail
accent=Indian & gender=M    530   0.116  0.086  +0.030  +0.023 to +0.037  0.005  ❌ fail
gender=M                    2567  0.090  0.089  +0.000  -0.003 to +0.004  1.000  ✅ ok
accent=UK                   1422  0.087  0.090  -0.003  -0.007 to +0.001  1.000  ✅ ok
accent=US                   2557  0.080  0.100  -0.020  -0.023 to -0.016  1.000  ✅ ok
...
accent=Nigerian             22    0.134  0.089  +0.045  –                 –      ➖ too small
```

## Why fairgate

Most fairness tools hand you a number like "demographic parity difference = 0.04" and leave you to guess whether it matters. fairgate is built to be trusted as a gate:

- **Every gap comes with a confidence interval.** A 4-point gap measured on 20 people and one measured on 20,000 are not the same finding, and fairgate doesn't report them as if they were.
- **No false alarms from tiny groups.** Slices too small to judge are listed but never fail the build. On fair data, the gate fails at most 5% of the time, however many groups you test (Holm correction; checked by simulation in the test suite).
- **Combinations of groups are checked automatically.** `accent × gender` slices are audited alongside `accent` and `gender`, so a gap that only affects one combination still shows up.
- **Any model.** Classifiers, speech recognition (word error rate), LLM apps (judge scores), rankers: anything you can score per example.
- **Built for CI.** Use it in pytest, from the command line (exit code 1 on failure), or as a GitHub Action that writes the report into the job summary.
- **No silent wrong answers.** String labels without `pos_label`, missing values, or a positive label that never occurs all raise a clear error instead of quietly returning "no gap".

## Install

```bash
pip install fairgate
```

Requires Python 3.10+, numpy and pandas.

## Quick start

Give fairgate one row per example: the model's result plus the group columns.

```python
import fairgate

report = fairgate.audit(
    results,                      # a DataFrame, one row per utterance
    "wer",                        # word error rate
    groups=["accent", "gender"],
    errors="errors",              # word errors in each utterance
    total="words",                # reference words in each utterance
    max_gap=0.01,                 # tolerate gaps under one point of WER
)

report.passed      # False
report.table       # one row per slice, most serious first
print(report)      # the summary and table shown above
report.to_markdown(), report.to_html(), report.to_dict()
```

A classifier with string labels, checking equal opportunity:

```python
fairgate.audit(df, "tpr", groups=["region", "age"],
               label="label", pred="pred", pos_label="approved", max_gap=0.03)
```

An LLM app, using a judge score per answer:

```python
fairgate.audit(df, "mean", groups="dialect", score="judge_score",
               higher_is_better=True, max_gap=0.25)
```

All three are in [`examples/`](examples/) and run as they are.

## In your tests

```python
from fairgate import assert_fair

def test_no_accent_gap(eval_results):
    assert_fair(eval_results, "wer", groups="accent",
                errors="errors", total="words", max_gap=0.02)
```

A failing check raises `AssertionError` with the full report, so the test output shows which group failed, by how much, and the interval.

## Command line

```bash
fairgate audit results.csv --metric wer --groups accent,gender \
    --errors errors --total words --max-gap 0.01 --report report.md
```

The exit code is `0` when every slice passes, `1` when a slice fails and `2` when the command can't run. It reads `.csv`, `.tsv`, `.parquet`, `.json` and `.jsonl`. `--format md|html|json` changes what goes to stdout, and `--report` writes a file in the format its extension implies.

## GitHub Action

```yaml
- uses: hashirmuzaffar/fairgate@v0.1.1
  with:
    file: eval/results.csv
    metric: wer
    groups: accent,gender
    errors: errors
    total: words
    max-gap: "0.01"
```

The report is added to the job summary. The step fails when a slice fails; set `fail: "false"` to report only. The step's outputs are `passed` and `report` (the path of the Markdown report).

## Metrics

| Metric | Reads | Better | What it measures |
|---|---|---|---|
| `accuracy` | label, pred | higher | share of correct predictions (works for multiclass) |
| `error_rate` | label, pred | lower | share of wrong predictions |
| `selection_rate` | pred | either way | share predicted positive (demographic parity) |
| `tpr` / `recall` | label, pred | higher | true positive rate (equal opportunity) |
| `fnr` | label, pred | lower | false negative rate |
| `fpr` | label, pred | lower | false positive rate (with `tpr`: equalized odds) |
| `tnr` | label, pred | higher | true negative rate |
| `precision` | label, pred | higher | positive predictive value |
| `mean` | score | either way | average of any per-example score |
| `wer` / `cer` | errors, total | lower | word / character error rate, pooled over examples |
| `ratio` | errors, total | either way | sum of one column over the sum of another |

"Either way" means a gap in either direction counts. Override any metric's direction with `higher_is_better=True/False/None`.

## How it decides

Each slice is compared with everyone outside it. For each slice fairgate:

1. computes the metric for the slice and for the rest;
2. resamples examples (bootstrap) to get a confidence interval for the gap. For sides with more than 20,000 examples it uses the equivalent normal approximation, which is accurate at that size and much faster;
3. tests whether the slice is worse than the rest by more than `max_gap`;
4. adjusts for the number of slices tested (Holm), and marks the slice:

| Status | Meaning |
|---|---|
| ❌ `fail` | worse than the rest by more than `max_gap`, with the chosen confidence after adjustment |
| ⚠️ `watch` | would fail on its own, but not after adjusting for the number of slices. Worth a look, not proof |
| ✅ `ok` | no evidence of a gap beyond `max_gap` |
| ➖ `too small` | fewer than `min_group_size` examples (default 30) in the slice or the rest; not judged |

For rate metrics, `n` counts the examples in the rate's denominator. For `tpr`, that's the actual positives in the slice.

## fairgate and fairlearn

[fairlearn](https://fairlearn.org) is excellent for mitigation (reductions, threshold optimization) and for exploring fairness metrics in scikit-learn workflows. fairgate is narrower. It focuses on *measurement you can gate on*: intervals and multiple-comparison control by default, any per-example metric, and CI integration. The two work together: mitigate with fairlearn, then guard the result with fairgate.

## Roadmap

- Compare against a chosen reference group (e.g. "versus US English") as well as against the rest
- Say when an intersectional gap is explained by one of its parts (e.g. `accent=Indian & gender=F` failing only because `accent=Indian` does)
- Track gaps across model versions, and fail on regressions
- Pull-request comments from the Action
- Adapters for common evaluation outputs (Hugging Face `evaluate`, lm-evaluation-harness sample logs)

Issues and ideas are welcome.

## Author

Built by [Hashir Muzaffar](https://hashir-site.vercel.app) ([GitHub](https://github.com/hashirmuzaffar)).

## License

MIT
