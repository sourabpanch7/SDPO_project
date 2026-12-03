"""C-003 code execution and grading: the fixed and the legacy HumanEval grader, MBPP rewards, pass@k and paired statistics (notebook cell 7).

Extracted from the definition cells of sdpo_code_colab_execution.ipynb; the notebook imports this module.
"""

import ast
import contextlib
import math
import os
import signal
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


HUMANEVAL_STOP_SEQUENCES = ("\nclass", "\ndef", "\n#", "\nif", "\nprint")  # lm-eval humaneval `until`
GRADER_VERSION = "fixed-v1"
RESULT_MARKER = "__SDPO_CODE_RESULT__"
SYNTAX_ERROR_NAMES = ("SyntaxError", "IndentationError", "TabError")
STDERR_TAIL_CHARS = 400

MBPP_TEST_RUNNER = f"""

_sdpo_passed = 0
for _sdpo_source in _SDPO_TESTS:
    try:
        exec(_sdpo_source, globals())
    except BaseException:
        continue
    _sdpo_passed += 1
print({RESULT_MARKER!r}, _sdpo_passed, len(_SDPO_TESTS), flush=True)
"""


def _sandbox_env(workdir: str) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": workdir,
        "TMPDIR": workdir,
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "LANG": "C.UTF-8",
    }


def run_python_source(source: str, timeout_seconds: float) -> dict[str, Any]:
    """Run a program in a fresh interpreter. Status is ok, syntax, error, or timeout."""
    with tempfile.TemporaryDirectory(prefix="sdpo_exec_") as workdir:
        program = Path(workdir, "program.py")
        program.write_text(source, encoding="utf-8")
        process = subprocess.Popen(
            [sys.executable, "-I", "-X", "utf8", str(program)],
            cwd=workdir, env=_sandbox_env(workdir), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
        )
        try:
            stdout, stderr = process.communicate(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
            return {"status": "timeout", "error": "", "stdout": stdout[-2000:], "stderr_tail": stderr[-STDERR_TAIL_CHARS:]}
    if process.returncode == 0:
        return {"status": "ok", "error": "", "stdout": stdout[-2000:], "stderr_tail": ""}
    last_line = stderr.strip().splitlines()[-1] if stderr.strip() else f"exit code {process.returncode}"
    error_name = last_line.split(":", 1)[0].strip()
    status = "syntax" if error_name in SYNTAX_ERROR_NAMES else "error"
    return {"status": status, "error": error_name[:80], "stdout": stdout[-2000:], "stderr_tail": stderr[-STDERR_TAIL_CHARS:]}


def truncate_at_stop(text: str, stops: Sequence[str] = HUMANEVAL_STOP_SEQUENCES) -> str:
    """Cut at the earliest stop sequence, as lm-eval's `until` does."""
    cut = len(text)
    for stop in stops:
        index = text.find(stop)
        if index != -1:
            cut = min(cut, index)
    return text[:cut]


def humaneval_program(problem: Mapping[str, Any], completion: str, *, legacy: bool = False) -> str:
    body = completion.lstrip() if legacy else completion
    return f"{problem['prompt']}{body}\n\n{problem['test']}\ncheck({problem['entry_point']})\n"


def grade_humaneval(problem: Mapping[str, Any], completion: str, timeout_seconds: float, *, legacy: bool = False) -> str:
    """Return pass, fail, syntax, or timeout. legacy=True reproduces the stage-1 harness, bug included."""
    if legacy:
        try:
            ast.parse(problem["prompt"] + completion.lstrip())
        except SyntaxError:
            return "syntax"
    outcome = run_python_source(humaneval_program(problem, completion, legacy=legacy), timeout_seconds)
    if outcome["status"] == "ok":
        return "pass"
    if outcome["status"] == "timeout":
        return "timeout"
    if outcome["status"] == "syntax" and not legacy:
        return "syntax"
    return "fail"


def mbpp_program(prompt: str, completion: str, tests: Sequence[str], setup_code: str = "", test_imports: Sequence[str] = ()) -> str:
    preamble = "\n".join([*test_imports, setup_code or ""]).strip()
    return f"{prompt}{completion}\n\n{preamble}\n_SDPO_TESTS = {list(tests)!r}{MBPP_TEST_RUNNER}"


def mbpp_reward(item: Mapping[str, Any], completion: str, timeout_seconds: float) -> dict[str, Any]:
    """Run the item's asserts against prompt + completion. Returns passed, total, fraction, status."""
    tests = list(item["tests"])
    source = mbpp_program(item["prompt"], completion, tests, item.get("setup_code", ""), item.get("test_imports", ()))
    outcome = run_python_source(source, timeout_seconds)
    passed = 0
    for line in outcome["stdout"].splitlines():
        if line.startswith(RESULT_MARKER):
            _marker, passed_text, total_text = line.split()
            passed = int(passed_text)
            if int(total_text) != len(tests):
                raise RuntimeError(f"MBPP runner counted {total_text} tests, expected {len(tests)}")
    if outcome["status"] == "ok" and not any(line.startswith(RESULT_MARKER) for line in outcome["stdout"].splitlines()):
        outcome["status"] = "error"  # the program exited before the test runner (for example sys.exit in the body)
    status = "pass" if passed == len(tests) and outcome["status"] == "ok" else (
        outcome["status"] if outcome["status"] in ("syntax", "timeout") else "fail")
    return {"passed": passed, "total": len(tests), "fraction": passed / len(tests), "status": status,
            "error": outcome["error"]}


# ---- statistics ----


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples with c correct (Chen et al., 2021)."""
    if n < k:
        raise ValueError(f"need n >= k, got n={n}, k={k}")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return (float("nan"), float("nan"))
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def summarize_humaneval_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """pass@1 (fixed and legacy) as the mean over samples, plus per-task pass@k for the sample count."""
    by_task: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_task.setdefault(row["task_id"], []).append(row)
    n_samples = Counter(len(items) for items in by_task.values())
    if len(n_samples) > 1:
        raise ValueError(f"tasks have different sample counts: {dict(n_samples)}")
    n = next(iter(n_samples)) if n_samples else 0
    result: dict[str, Any] = {"num_problems": len(by_task), "samples_per_task": n}
    for suffix, key, status_key in (("", "passed", "status"), ("_legacy", "passed_legacy", "status_legacy")):
        if not all(key in row for row in rows):
            continue
        correct = {task: sum(bool(item[key]) for item in items) for task, items in by_task.items()}
        total_pass = sum(correct.values())
        result[f"pass_at_1{suffix}"] = statistics_mean([pass_at_k(n, c, 1) for c in correct.values()])
        result[f"num_passed{suffix}"] = total_pass
        result[f"status_counts{suffix}"] = dict(Counter(row[status_key] for row in rows))
        if n == 1:
            low, high = wilson_interval(total_pass, len(by_task))
            result[f"pass_at_1{suffix}_ci95"] = [low, high]
        for k in (5, 10):
            if n >= k:
                result[f"pass_at_{k}{suffix}"] = statistics_mean([pass_at_k(n, c, k) for c in correct.values()])
    return result


def statistics_mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else float("nan")


def paired_comparison(baseline: Mapping[str, float], candidate: Mapping[str, float]) -> dict[str, Any]:
    """Per-task pass rates of two runs on the same tasks. McNemar uses tasks where the binary outcome differs."""
    common = sorted(set(baseline) & set(candidate))
    if not common:
        raise ValueError("no common tasks to compare")
    only_baseline = sum(1 for task in common if baseline[task] >= 0.5 > candidate[task])
    only_candidate = sum(1 for task in common if candidate[task] >= 0.5 > baseline[task])
    delta = statistics_mean([candidate[task] - baseline[task] for task in common])
    return {
        "num_common_tasks": len(common),
        "baseline_pass_rate": statistics_mean([baseline[task] for task in common]),
        "candidate_pass_rate": statistics_mean([candidate[task] for task in common]),
        "delta_pp": 100.0 * delta,
        "only_baseline_passes": only_baseline,
        "only_candidate_passes": only_candidate,
        "mcnemar_exact_p": mcnemar_exact(only_baseline, only_candidate),
    }


def per_task_rates(rows: Sequence[Mapping[str, Any]], key: str = "passed") -> dict[str, float]:
    grouped: dict[str, list[bool]] = {}
    for row in rows:
        grouped.setdefault(row["task_id"], []).append(bool(row[key]))
    return {task: sum(values) / len(values) for task, values in grouped.items()}
