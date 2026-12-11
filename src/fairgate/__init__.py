"""fairgate: fairness checks that run like tests.

>>> import fairgate
>>> result = fairgate.audit(df, "wer", groups=["accent", "gender"],
...                         errors="errors", total="words", max_gap=0.02)
>>> result.passed
"""

from ._audit import audit
from ._metrics import METRICS, Metric
from ._result import AuditResult
from .testing import assert_fair

__all__ = ["METRICS", "AuditResult", "Metric", "assert_fair", "audit"]
__version__ = "0.1.0"
