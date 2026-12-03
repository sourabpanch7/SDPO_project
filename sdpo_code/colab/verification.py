"""The check harness: verification table, stage results and errors, `run_check` (head of notebook cell 5).

Extracted from the definition cells of sdpo_code_colab_execution.ipynb; the notebook imports this module.
"""

from typing import Any


CHECK_PASS, CHECK_FAIL, CHECK_NOT_RUN, CHECK_PENDING = "PASS", "FAIL", "NOT RUN", "PENDING"
VERIFICATION_TABLE: list[dict[str, str]] = []
STAGE_RESULTS: dict[str, dict[str, Any]] = {}
STAGE_ERRORS: dict[str, BaseException] = {}


class CheckSkipped(Exception):
    """Raised by a check that cannot run, with the status to report."""

    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status


def record_row(criterion: str, name: str, expected: str, artifact: str, consumer: str, status: str, detail: str = "") -> None:
    VERIFICATION_TABLE[:] = [row for row in VERIFICATION_TABLE if row["criterion"] != criterion]
    VERIFICATION_TABLE.append({"criterion": criterion, "check": name, "expected": expected, "artifact": artifact,
                               "consumer": consumer, "status": status, "detail": detail})


def run_check(criterion: str, name: str, expected: str, artifact: str, consumer: str, check) -> None:
    """Run one check, record its outcome, and keep going so every result is reported."""
    try:
        check()
        status, detail = CHECK_PASS, ""
    except CheckSkipped as skipped:
        status, detail = skipped.status, str(skipped)
    except Exception as exc:
        status, detail = CHECK_FAIL, f"{type(exc).__name__}: {exc}"
    record_row(criterion, name, expected, artifact, consumer, status, detail)


def expect_error(error_type: type[Exception], key: str, call) -> None:
    try:
        call()
    except error_type as exc:
        if key not in str(exc):
            raise AssertionError(f"error for '{key}' does not name the key: {exc}") from exc
        return
    raise AssertionError(f"no {error_type.__name__} raised for '{key}'")


def reset_verification() -> None:
    """Empty the shared tables, as re-running the notebook's first check cell used to do."""
    VERIFICATION_TABLE.clear()
    STAGE_RESULTS.clear()
    STAGE_ERRORS.clear()
