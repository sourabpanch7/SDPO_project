"""Run generated Python against unit tests in a subprocess sandbox."""

from __future__ import annotations

import ast
import subprocess
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExecResult:
    passed: bool
    reward: float
    status: str  # pass | fail | syntax | timeout | error
    stdout: str
    stderr: str


def strip_code_fence(text: str) -> str:
    """Pull Python out of markdown fences if the model wraps it."""
    text = text.strip()
    if "```" not in text:
        return text
    parts = text.split("```")
    # Prefer a ```python block; otherwise the first fenced block.
    best = None
    for index in range(1, len(parts), 2):
        block = parts[index]
        if "\n" in block:
            header, _, body = block.partition("\n")
        else:
            header, body = block, ""
        header = header.strip().lower()
        if header in ("", "python", "py"):
            candidate = body if header else block
            if header:
                best = body
                break
            if best is None:
                best = candidate
    return (best or text).strip()


def is_syntax_valid(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def run_human_eval(prompt: str, completion: str, test: str, entry_point: str,
                   timeout_seconds: float = 8.0) -> ExecResult:
    """Execute HumanEval-style prompt+completion against `check` tests."""
    code = strip_code_fence(completion)
    program = prompt + code + "\n" + test + f"\ncheck({entry_point})\n"
    return _run_program(program, timeout_seconds)


def run_mbpp(completion: str, test_list: list[str], setup: str = "",
             timeout_seconds: float = 8.0) -> ExecResult:
    """Execute MBPP completion against assert-style test_list."""
    code = strip_code_fence(completion)
    if not is_syntax_valid(code):
        return ExecResult(False, 0.0, "syntax", "", "SyntaxError while parsing completion")
    body = "\n".join([setup or "", code, *test_list])
    return _run_program(body, timeout_seconds)


def _run_program(program: str, timeout_seconds: float) -> ExecResult:
    if not is_syntax_valid(program):
        return ExecResult(False, 0.0, "syntax", "", "SyntaxError while parsing program")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "candidate.py"
        path.write_text(textwrap.dedent(program), encoding="utf-8")
        try:
            completed = subprocess.run(
                ["python", str(path)],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                cwd=tmp,
            )
        except subprocess.TimeoutExpired as exc:
            return ExecResult(False, 0.0, "timeout",
                              (exc.stdout or "") if isinstance(exc.stdout, str) else "",
                              "TimeoutExpired")
        stdout, stderr = completed.stdout or "", completed.stderr or ""
        if completed.returncode == 0:
            return ExecResult(True, 1.0, "pass", stdout, stderr)
        return ExecResult(False, 0.0, "fail", stdout, stderr)
