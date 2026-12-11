"""Speech recognition: is word error rate worse for some accents?

Simulated per-utterance results (errors and reference words per utterance).
Indian-English speakers get a higher error rate, and Nigerian-English
speakers are too few to judge either way.

    python examples/asr_wer.py
"""

import numpy as np
import pandas as pd

import fairgate

rng = np.random.default_rng(7)
n = 5000
accent = rng.choice(["US", "UK", "Indian", "Nigerian"], n, p=[0.5, 0.3, 0.195, 0.005])
gender = rng.choice(["F", "M"], n)
words = rng.integers(5, 30, n)
true_wer = {"US": 0.080, "UK": 0.085, "Indian": 0.115, "Nigerian": 0.14}
errors = rng.binomial(words, [true_wer[a] for a in accent])

results = pd.DataFrame({"accent": accent, "gender": gender, "errors": errors, "words": words})

report = fairgate.audit(
    results,
    "wer",
    groups=["accent", "gender"],
    errors="errors",
    total="words",
    max_gap=0.01,  # gaps under one point of WER are tolerated
)
print(report)
