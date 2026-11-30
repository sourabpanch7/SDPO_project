"""BL-016 B4 LoRA plan and adapter-toggle reference, C1 best-of-N, C2 particles, C3 remasking polish and C4 frontier/gates (notebook cell 31).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import contextlib
import math
import statistics
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from ..config import ResolvedConfig
from ..tracking import SDPO_PAPER_DNA
from .objective import branch_points
from .reward import _finite, IMP_BASES, ImprovementError


IMP_LORA_TARGETS = ("attn", "mlp", "embed", "out")
# The reproduction's own numbers and the reference, used by the gates below.
IMP_BASELINE_DNA = {
    "pred_activity_median": 5.766444365183513,
    "atac_acc_percent": 96.51041666666667,
    "kmer3_corr": 0.9278999444436439,
    "app_log_lik_median": -255.98932393391928,
}
IMP_GUARDRAILS = {"atac_acc_percent": 94.8, "kmer3_corr": 0.9}
IMP_GATE_METRICS = ("pred_activity_median", "app_log_lik_median")


# ---------------------------------------------------------------- B4 LoRA and the adapter-toggle reference


@dataclass(frozen=True)
class LoraSpec:
    """Rank 0 means full fine-tuning, which is the behaviour before this change."""

    rank: int = 0
    alpha: float = 16.0
    targets: tuple = ("attn", "mlp")

    @classmethod
    def from_config(cls, config: "ResolvedConfig") -> "LoraSpec":
        training = config.settings.training
        return cls(training.lora_rank, training.lora_alpha, tuple(training.lora_targets))

    @property
    def enabled(self) -> bool:
        return self.rank > 0

    @property
    def scaling(self) -> float:
        return self.alpha / self.rank if self.rank else 0.0


def lora_parameter_count(shapes: Any, spec: LoraSpec) -> int:
    """Two factors per targeted matrix: rank x in plus out x rank."""
    if not spec.enabled:
        return 0
    total = 0
    for name, shape in dict(shapes).items():
        if not any(target in name for target in spec.targets):
            continue
        rows, columns = shape
        total += spec.rank * (rows + columns)
    return total


def lora_memory_plan(base_parameters: int, adapter_parameters: int, *, bytes_per_parameter: int = 4, optimizer_slots: int = 2) -> dict:
    """What the adapter-toggle reference saves: the second model copy and most of the optimizer state.

    Full fine-tuning holds the policy, a frozen reference copy, and optimizer slots for every weight.
    With adapters the frozen base is itself the reference, and only the adapters have optimizer state.
    """
    for name, value in (("base_parameters", base_parameters), ("adapter_parameters", adapter_parameters)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ImprovementError("weights_invalid", f"{name} must be a non-negative integer, got {value!r}")
    full = base_parameters * (2 + optimizer_slots) * bytes_per_parameter
    # With no adapters there is nothing to toggle: the run still holds a frozen copy and full optimizer state.
    toggled = full if adapter_parameters == 0 else (base_parameters + adapter_parameters * (1 + optimizer_slots)) * bytes_per_parameter
    return {
        "full_finetune_bytes": full,
        "adapter_toggle_bytes": toggled,
        "saved_bytes": full - toggled,
        "saved_fraction": 0.0 if full == 0 else (full - toggled) / full,
        "trainable_parameters": adapter_parameters or base_parameters,
    }


@contextlib.contextmanager
def adapters_disabled(backend: Any) -> Iterator[Any]:
    """The reference policy: the same weights with the adapters switched off, restored even on an error."""
    if not callable(getattr(backend, "set_adapters", None)):
        raise ImprovementError("backend_incomplete", "the backend does not provide set_adapters (B4)")
    backend.set_adapters(False)
    try:
        yield backend
    finally:
        backend.set_adapters(True)


# ---------------------------------------------------------------- C1 best-of-N


def combined_score(reward: float, loglik: float, mu: float) -> float:
    """Selection score: reward plus mu times naturalness, so selection cannot trade all the likelihood away."""
    if mu < 0 or not math.isfinite(mu):
        raise ImprovementError("reward_invalid", f"selection_mu must be a finite number at least 0, got {mu}")
    return _finite(reward, "reward_invalid", "a reward") + mu * _finite(loglik, "loglik_invalid", "a log-likelihood")


def best_of_n(sequences: Any, rewards: Any, logliks: Any, *, best_of: int, mu: float = 0.0) -> dict:
    """Keep the best of every N candidates. N = 1 returns the candidates unchanged."""
    candidates, reward_list, loglik_list = list(sequences), list(rewards), list(logliks)
    if not (len(candidates) == len(reward_list) == len(loglik_list)):
        raise ImprovementError("no_samples", "sequences, rewards and log-likelihoods have different lengths")
    if not isinstance(best_of, int) or isinstance(best_of, bool) or best_of < 1:
        raise ImprovementError("no_samples", f"best_of_n must be a positive integer, got {best_of!r}")
    if len(candidates) % best_of:
        raise ImprovementError("no_samples", f"{len(candidates)} candidates do not divide into slots of {best_of}")
    chosen = []
    for start in range(0, len(candidates), best_of):
        span = range(start, start + best_of)
        chosen.append(max(span, key=lambda index: combined_score(reward_list[index], loglik_list[index], mu)))
    return {
        "indices": chosen,
        "sequences": [candidates[index] for index in chosen],
        "rewards": [reward_list[index] for index in chosen],
        "logliks": [loglik_list[index] for index in chosen],
        "best_of": best_of,
        "selection_mu": mu,
        "candidate_reward_median": statistics.median(reward_list),
        "selected_reward_median": statistics.median([reward_list[index] for index in chosen]),
        "candidate_loglik_median": statistics.median(loglik_list),
        "selected_loglik_median": statistics.median([loglik_list[index] for index in chosen]),
    }


# ---------------------------------------------------------------- C2 particle resampling


def effective_sample_size(weights: Any) -> float:
    """How many particles the weights really represent. Equal weights give the particle count."""
    values = [_finite(value, "reward_invalid", "a particle weight") for value in weights]
    if not values or any(value < 0 for value in values):
        raise ImprovementError("no_samples", "particle weights must be a non-empty list of non-negative numbers")
    total = sum(values)
    if total <= 0:
        raise ImprovementError("no_samples", "particle weights sum to zero")
    squares = sum((value / total) ** 2 for value in values)
    return 1.0 / squares


def softmax_weights(values: Any, temperature: float = 1.0) -> list:
    """Turn particle scores into weights, shifted by the maximum so large scores do not overflow."""
    scores = [_finite(value, "reward_invalid", "a particle score") for value in values]
    if temperature <= 0 or not math.isfinite(temperature):
        raise ImprovementError("reward_invalid", f"temperature must be a finite positive number, got {temperature}")
    top = max(scores)
    raw = [math.exp((value - top) / temperature) for value in scores]
    total = sum(raw)
    return [value / total for value in raw]


def systematic_resample(weights: Any, draw: float) -> list:
    """One stratified sweep: lower variance than independent draws, and deterministic given `draw`."""
    values = [_finite(value, "reward_invalid", "a particle weight") for value in weights]
    if not 0 <= draw < 1:
        raise ImprovementError("no_samples", f"the resampling draw must be in [0, 1), got {draw}")
    total = sum(values)
    if total <= 0 or any(value < 0 for value in values):
        raise ImprovementError("no_samples", "particle weights must be non-negative and sum above zero")
    count = len(values)
    cumulative, running = [], 0.0
    for value in values:
        running += value / total
        cumulative.append(running)
    picked, cursor = [], 0
    for index in range(count):
        position = (draw + index) / count
        while cursor < count - 1 and position > cumulative[cursor]:
            cursor += 1
        picked.append(cursor)
    return picked


def smc_checkpoints(total_steps: int, count: int) -> list:
    """Where to score and resample along the chain; the end is never a checkpoint, it is the answer."""
    if count <= 0:
        return []
    return branch_points(total_steps, "uniform", count)


# ---------------------------------------------------------------- C3 remasking polish


def lowest_confidence_positions(confidences: Any, fraction: float) -> list:
    """The positions a polish pass remasks: the least confident ones, capped by `fraction`."""
    values = [_finite(value, "reward_invalid", "a confidence") for value in confidences]
    if not 0 <= fraction < 1:
        raise ImprovementError("weights_invalid", f"polish_fraction must be in [0, 1), got {fraction}")
    budget = int(len(values) * fraction)
    if budget <= 0:
        return []
    order = sorted(range(len(values)), key=lambda index: (values[index], index))
    return sorted(order[:budget])


def apply_polish(sequence: str, replacements: Any) -> str:
    """Write re-predicted bases back into a sequence, leaving every other position untouched."""
    bases = list(sequence)
    for position, base in dict(replacements).items():
        if not 0 <= position < len(bases):
            raise ImprovementError("weights_invalid", f"polish position {position} is outside a sequence of {len(bases)}")
        if base not in IMP_BASES:
            raise ImprovementError("weights_invalid", f"polish produced '{base}', which is not one of {IMP_BASES}")
        bases[position] = base
    return "".join(bases)


# ---------------------------------------------------------------- C4 the frontier, and the gates


def pareto_front(points: Any, x_key: str, y_key: str) -> list:
    """The non-dominated points, both axes higher-is-better, ordered along x."""
    rows = [dict(point) for point in points]
    front = []
    for row in rows:
        if not any(
            other is not row and other[x_key] >= row[x_key] and other[y_key] >= row[y_key]
            and (other[x_key] > row[x_key] or other[y_key] > row[y_key])
            for other in rows
        ):
            front.append(row)
    return sorted(front, key=lambda row: (row[x_key], row[y_key]))


def curve_dominates(challenger: Any, baseline: Any, x_key: str, y_key: str) -> dict:
    """The document's test: every baseline point matched or beaten, and at least one strictly beaten.

    A single point beating a single point is not evidence at three seeds; a dominating curve is.
    """
    if not list(challenger) or not list(baseline):
        raise ImprovementError("no_samples", "both curves need at least one point")
    # Compare fronts, not raw points: a point its own curve already dominates is not evidence of anything.
    challengers = pareto_front(challenger, x_key, y_key)
    baselines = pareto_front(baseline, x_key, y_key)
    covered, strict = [], False
    for row in baselines:
        matches = [
            other for other in challengers if other[x_key] >= row[x_key] and other[y_key] >= row[y_key]
        ]
        covered.append(bool(matches))
        strict = strict or any(
            other[x_key] > row[x_key] or other[y_key] > row[y_key] for other in matches
        )
    return {"dominates": all(covered) and strict, "covered": sum(covered), "of": len(baselines), "strict": strict}


def gate_status(metrics: Any, *, baseline: Any = None, reference: Any = None) -> dict:
    """Where a result sits against the three gates, with the two distribution metrics as guardrails."""
    values = dict(metrics)
    baseline = dict(IMP_BASELINE_DNA if baseline is None else baseline)
    reference = dict(SDPO_PAPER_DNA if reference is None else reference)
    missing = [name for name in list(IMP_GATE_METRICS) + list(IMP_GUARDRAILS) if name not in values]
    if missing:
        raise ImprovementError("reward_invalid", f"the result is missing {missing}")
    guardrails = {name: values[name] >= floor for name, floor in IMP_GUARDRAILS.items()}
    intact = all(guardrails.values())
    gate_one = intact and all(values[name] >= baseline[name] for name in IMP_GATE_METRICS)
    gate_two = intact and all(values[name] >= reference[name] for name in IMP_GATE_METRICS)
    gate_three = intact and all(values[name] > reference[name] for name in IMP_GATE_METRICS)
    return {
        "guardrails": guardrails,
        "guardrails_intact": intact,
        "gate_1_off_the_dominated_point": gate_one,
        "gate_2_matches_the_reference": gate_two,
        "gate_3_beats_the_reference": gate_three,
        "deltas_vs_baseline": {name: values[name] - baseline[name] for name in IMP_GATE_METRICS},
        "deltas_vs_reference": {name: values[name] - reference[name] for name in IMP_GATE_METRICS},
    }
