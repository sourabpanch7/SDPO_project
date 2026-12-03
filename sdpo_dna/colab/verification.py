"""The check harness shared by every section: the verification table, the run manifest and `run_check`
(head of notebook cell 7).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import textwrap
from typing import Any

from .config import resolve_config


CHECK_PASS, CHECK_FAIL, CHECK_NOT_RUN, CHECK_PENDING = "PASS", "FAIL", "NOT RUN", "PENDING"
LEGACY_PATH_MARKERS = ("/data/scratch/wangchy/seqft/", "/home/", "/Users/", "C:\\Users\\")
CONSUMER_FILE_NAMES = ("oracle.py", "dataloader_gosai.py")
VERIFICATION_TABLE: list[dict[str, str]] = []
RUN_MANIFEST: list[dict[str, str]] = []


class CheckSkipped(Exception):
    """Raised by a check that cannot run, with the status to report."""

    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status


def run_check(criterion: str, name: str, expected: str, artifact: str, consumer: str, check) -> None:
    """Run one check, record its outcome, and keep going so every result is reported."""
    try:
        check()
        status, detail = CHECK_PASS, ""
    except CheckSkipped as skipped:
        status, detail = skipped.status, str(skipped)
    except Exception as exc:
        status, detail = CHECK_FAIL, f"{type(exc).__name__}: {exc}"
    VERIFICATION_TABLE.append(
        {
            "criterion": criterion,
            "check": name,
            "expected": expected,
            "artifact": artifact,
            "consumer": consumer,
            "status": status,
            "detail": detail,
        }
    )


def expect_error(error_type: type[Exception], key: str, **resolve_arguments: Any) -> None:
    try:
        resolve_config(**resolve_arguments)
    except error_type as exc:
        if key not in str(exc):
            raise AssertionError(f"error for '{key}' does not name the key: {exc}") from exc
        return
    raise AssertionError(f"no {error_type.__name__} raised for '{key}'")


def source_mentions(source: str, word: str) -> bool:
    """True when `word` appears as a code token (a name, attribute or import) in `source`.

    Comments and string literals, docstrings included, are ignored, so a docstring that names a library is not
    counted as a call into it.
    """
    import io
    import tokenize

    wanted = word.lower()
    tokens = tokenize.generate_tokens(io.StringIO(textwrap.dedent(source)).readline)
    return any(token.type == tokenize.NAME and token.string.lower() == wanted for token in tokens)


def reset_verification() -> None:
    """Empty the shared tables, as re-running the notebook's first check cell used to do."""
    VERIFICATION_TABLE.clear()
    RUN_MANIFEST.clear()
