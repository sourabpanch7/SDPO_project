"""Paths and generation defaults for the Open-dCoder baseline."""

from dataclasses import dataclass
from pathlib import Path


MODEL_ID = "fredzzp/open-dcoder-0.5B"
DEFAULT_ROOT = "/content/drive/MyDrive/sdpo_code_runs"


@dataclass(frozen=True)
class GenConfig:
    """Open-dLLM eval/eval_completion/run_eval.sh (the published-number recipe)."""
    max_new_tokens: int = 128
    steps: int = 128
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 200
    alg: str = "p2"
    alg_temp: float = 0.5



@dataclass(frozen=True)
class EvalConfig:
    timeout_seconds: float = 8.0
    seed: int = 0
    # Limit problems for smoke tests; None = full benchmark.
    max_problems: int | None = None


def run_dir(root: str | Path, name: str = "baseline") -> Path:
    path = Path(root) / "runs" / name
    path.mkdir(parents=True, exist_ok=True)
    return path
