"""A classifier: do qualified applicants from every group get approved?

Labels are strings ("approved"/"denied"), so pos_label says which outcome is
the positive one; fairgate refuses to guess.

    python examples/classifier.py
"""

import numpy as np
import pandas as pd

import fairgate

rng = np.random.default_rng(3)
n = 8000
region = rng.choice(["north", "south", "east", "west"], n)
age = rng.choice(["18-30", "31-50", "51+"], n, p=[0.3, 0.5, 0.2])
qualified = rng.random(n) < 0.4
# The model approves qualified applicants less often in the south.
approve_if_qualified = np.where(region == "south", 0.72, 0.84)
approved = np.where(qualified, rng.random(n) < approve_if_qualified, rng.random(n) < 0.1)

results = pd.DataFrame(
    {
        "region": region,
        "age": age,
        "label": np.where(qualified, "approved", "denied"),
        "pred": np.where(approved, "approved", "denied"),
    }
)

# Equal opportunity: the true positive rate among qualified applicants.
report = fairgate.audit(
    results,
    "tpr",
    groups=["region", "age"],
    label="label",
    pred="pred",
    pos_label="approved",
    max_gap=0.03,
)
print(report)
