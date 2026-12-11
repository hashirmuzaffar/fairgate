"""An LLM app: do answers to some dialects get lower judge scores?

Any per-example score works with the "mean" metric: an LLM-as-judge rating,
a helpfulness score, a toxicity probability. Say which direction is better.

    python examples/llm_judge.py
"""

import numpy as np
import pandas as pd

import fairgate

rng = np.random.default_rng(11)
n = 3000
dialect = rng.choice(["Standard American", "African American", "Scottish", "Singaporean"], n)
# Judge scores on a 1-10 scale; prompts written in one dialect score lower.
shift = np.where(dialect == "African American", -0.6, 0.0)
score = np.clip(np.round(rng.normal(7.2 + shift, 1.5)), 1, 10)

results = pd.DataFrame({"dialect": dialect, "judge_score": score})

report = fairgate.audit(
    results,
    "mean",
    groups="dialect",
    score="judge_score",
    higher_is_better=True,
    max_gap=0.25,
)
print(report)
