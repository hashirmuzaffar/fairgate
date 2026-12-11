"""Use fairgate inside a test suite.

.. code-block:: python

    from fairgate import assert_fair

    def test_no_accent_gap(eval_results):
        assert_fair(eval_results, "wer", groups="accent",
                    errors="errors", total="words", max_gap=0.02)
"""

from __future__ import annotations

from ._result import AuditResult


def assert_fair(data, metric, groups, **kwargs) -> AuditResult:
    """Run :func:`fairgate.audit` and raise ``AssertionError`` if a slice fails.

    Takes the same arguments as :func:`fairgate.audit`. The error message is
    the Markdown report, so a failing test shows which slices failed, by how
    much and with what interval. Returns the result when the check passes.
    """
    from ._audit import audit

    return audit(data, metric, groups, **kwargs).assert_passed()
