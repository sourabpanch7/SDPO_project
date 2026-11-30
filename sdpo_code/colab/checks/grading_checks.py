"""C-003 grader checks on fixtures (notebook cell 8).

Extracted from the definition cells of sdpo_code_colab_execution.ipynb; the notebook imports this module.
"""

import math

from ..grading import (
    grade_humaneval, mbpp_reward, mcnemar_exact, paired_comparison, pass_at_k, summarize_humaneval_rows,
    truncate_at_stop, wilson_interval,
)
from ..verification import run_check, VERIFICATION_TABLE


GRADER_FIXTURE = {
    "task_id": "Fixture/0",
    "prompt": 'def add(a, b):\n    """Return the sum of a and b."""\n',
    "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n",
    "entry_point": "add",
}
MBPP_FIXTURE = {
    "prompt": 'def sq(x):\n    r"""Return x squared.\n    For example:\n    assert sq(2) == 4\n    """\n',
    "tests": ["assert sq(2) == 4", "assert sq(3) == 9", "assert sq(-1) == 1"],
    "setup_code": "",
    "test_imports": [],
}


def check_grader_fixtures() -> None:
    cases = {  # completion: (fixed, legacy)
        "    total = a + b\n    return total\n": ("pass", "syntax"),  # the stage-1 bug: code-first completions
        "    # add them\n    return a + b\n": ("pass", "pass"),
        "    \n    # blank first line\n    return a + b\n": ("pass", "pass"),
        "    return a + b\n": ("pass", "fail"),  # 'return' outside function after lstrip: ast.parse accepts it
        "    return a - b\n": ("fail", "fail"),
        "    return a +\n": ("syntax", "syntax"),
    }
    for completion, expected in cases.items():
        observed = (grade_humaneval(GRADER_FIXTURE, completion, 8.0),
                    grade_humaneval(GRADER_FIXTURE, completion, 8.0, legacy=True))
        assert observed == expected, f"{completion!r}: expected {expected}, got {observed}"
    assert grade_humaneval(GRADER_FIXTURE, "    while True:\n        pass\n", 1.5) == "timeout"
    stopped = truncate_at_stop("    return a + b\n\n\ndef extra():\n    pass\n#tail")
    assert stopped == "    return a + b\n\n", repr(stopped)


def check_mbpp_reward_runner() -> None:
    expectations = {
        "    return x * x\n": (3, "pass"),
        "    return x + x\n": (1, "fail"),
        "    return x\nimport sys\nsys.exit(0)\n": (0, "fail"),
        "    return x *\n": (0, "syntax"),
    }
    for completion, (passed, status) in expectations.items():
        result = mbpp_reward(MBPP_FIXTURE, completion, 8.0)
        assert (result["passed"], result["status"]) == (passed, status), (completion, result)
        assert result["total"] == 3 and math.isclose(result["fraction"], passed / 3)
    hung = mbpp_reward(MBPP_FIXTURE, "    while True:\n        pass\n", 1.5)
    assert hung["status"] == "timeout" and hung["passed"] == 0, hung


def check_statistics() -> None:
    assert math.isclose(pass_at_k(10, 3, 1), 0.3) and pass_at_k(5, 5, 1) == 1.0 and pass_at_k(10, 0, 5) == 0.0
    assert math.isclose(pass_at_k(10, 1, 5), 0.5)
    low, high = wilson_interval(40, 164)
    assert 0.18 < low < 0.19 and 0.31 < high < 0.32, (low, high)
    assert math.isclose(mcnemar_exact(0, 6), 2 / 64) and mcnemar_exact(3, 3) == 1.0 and mcnemar_exact(0, 0) == 1.0
    rows = [{"task_id": "t1", "passed": True, "passed_legacy": False, "status": "pass", "status_legacy": "syntax"},
            {"task_id": "t2", "passed": False, "passed_legacy": False, "status": "fail", "status_legacy": "fail"}]
    summary = summarize_humaneval_rows(rows)
    assert summary["pass_at_1"] == 0.5 and summary["pass_at_1_legacy"] == 0.0, summary
    comparison = paired_comparison({"t1": 0.0, "t2": 1.0, "t3": 0.0}, {"t1": 1.0, "t2": 1.0, "t3": 1.0})
    assert comparison["only_candidate_passes"] == 2 and math.isclose(comparison["delta_pp"], 200 / 3)


def run_grading_checks() -> None:
    """Run the C3 checks."""
    run_check("C3-GRADER", "fixed vs legacy HumanEval grader on fixtures", "code-first: pass/syntax; comment-first: pass/pass; "
              "return-only: pass/fail; loop: timeout", "grade_humaneval", "R, B, E", check_grader_fixtures)
    run_check("C3-MBPP", "MBPP reward runner", "counts passing asserts; 0 on exit, syntax error, or timeout",
              "mbpp_reward", "O", check_mbpp_reward_runner)
    run_check("C3-STATS", "pass@k, Wilson interval, exact McNemar", "hand-computed values", "statistics", "R, E",
              check_statistics)
    for row in VERIFICATION_TABLE[-3:]:
        print(f"{row['criterion']:<12} {row['status']:<8} {row['check']}" + (f" -> {row['detail']}" if row["detail"] else ""))
