"""BL-014 / BL-015 B2 branch points and step weights, the stepwise preference loss, B1 beta control and B3 rounds (notebook cell 30).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import math
from dataclasses import dataclass, field
from typing import Any, Optional

from ..config import ResolvedConfig, Settings
from .reward import _finite, ImprovementError


IMP_BRANCH_KINDS = ("off", "uniform", "early", "middle", "late")


# ---------------------------------------------------------------- B2 branch points and step weights


def branch_points(total_steps: int, kind: str, count: int) -> list:
    """Where to split a chain into two continuations. Points are interior, so both halves do work."""
    if not isinstance(total_steps, int) or isinstance(total_steps, bool) or total_steps < 2:
        raise ImprovementError("branch_invalid", f"a branched chain needs at least 2 steps, got {total_steps!r}")
    if kind not in IMP_BRANCH_KINDS:
        raise ImprovementError("branch_invalid", f"unknown branch schedule '{kind}'")
    if kind == "off":
        return []
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ImprovementError("branch_invalid", f"branch count must be a positive integer, got {count!r}")
    low, high = 1, total_steps - 1
    if kind == "early":
        high = max(low, total_steps // 3)
    elif kind == "middle":
        low, high = max(1, total_steps // 3), max(1, 2 * total_steps // 3)
    elif kind == "late":
        low = min(high, max(1, 2 * total_steps // 3))
    if count == 1:
        return [(low + high) // 2]
    span = high - low
    points = sorted({low + round(span * index / (count - 1)) for index in range(count)})
    return points


def branch_cost_chains(branch_at: int, total_steps: int, continuations: int = 2) -> dict:
    """What a branched pair costs against two independent chains, in whole-chain units.

    A shared prefix of f of the chain plus `continuations` tails costs f + c(1 - f); independent pairs cost c.
    """
    if not 0 <= branch_at <= total_steps or total_steps <= 0:
        raise ImprovementError("branch_invalid", f"branch point {branch_at} is outside a chain of {total_steps} steps")
    if continuations < 2:
        raise ImprovementError("branch_invalid", f"a pair needs at least 2 continuations, got {continuations}")
    fraction = branch_at / total_steps
    branched = fraction + continuations * (1 - fraction)
    return {
        "fraction": fraction,
        "branched_chains": branched,
        "independent_chains": float(continuations),
        "saving": 1 - branched / continuations,
    }


def cosine_commit_schedule(length: int, steps: int) -> list:
    """How many tokens each step commits under a cosine mask schedule, summing to the full length.

    The real backend reports its own counts; this is the fallback, and it is what makes the two
    weighting bases below differ: a cosine schedule commits few tokens early and many late.
    """
    if not isinstance(length, int) or isinstance(length, bool) or length <= 0:
        raise ImprovementError("weights_invalid", f"sequence length must be a positive integer, got {length!r}")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
        raise ImprovementError("weights_invalid", f"step count must be a positive integer, got {steps!r}")
    remaining = [round(length * math.cos(math.pi * index / (2 * steps))) for index in range(steps)] + [0]
    counts = [max(0, remaining[index] - remaining[index + 1]) for index in range(steps)]
    counts[-1] += length - sum(counts)
    return counts


def step_weights(committed: Any, length: int, gamma: float, basis: str = "commit") -> list:
    """Weight each step by how much it decides. Gamma 0 is the uniform weighting used before B2.

    Two bases, because the document's formula and its reasoning do not pick the same steps:
    `commit` follows the written formula and weights a step by the tokens it writes, which under a
    cosine schedule favours the late, local steps. `mask` weights a step by how much is still masked
    when it runs, which favours the early steps that fix the global layout. Ablate the two.
    """
    if basis not in ("commit", "mask"):
        raise ImprovementError("weights_invalid", f"unknown step weight basis '{basis}'")
    counts = [value for value in committed]
    if not counts:
        raise ImprovementError("weights_invalid", "a trajectory has no steps to weight")
    if not isinstance(length, int) or isinstance(length, bool) or length <= 0:
        raise ImprovementError("weights_invalid", f"sequence length must be a positive integer, got {length!r}")
    if gamma < 0 or not math.isfinite(gamma):
        raise ImprovementError("weights_invalid", f"step_weight_gamma must be a finite number at least 0, got {gamma}")
    for count in counts:
        if isinstance(count, bool) or not isinstance(count, int) or count < 0 or count > length:
            raise ImprovementError("weights_invalid", f"committed tokens must be integers in [0, {length}], got {count!r}")
    if basis == "commit":
        basis_counts = counts
    else:
        masked, basis_counts = length, []
        for count in counts:
            basis_counts.append(masked)
            masked -= count
    raw = [(value / length) ** gamma if count > 0 and value > 0 else 0.0 for value, count in zip(basis_counts, counts)]
    total = sum(raw)
    if total <= 0:
        raise ImprovementError("weights_invalid", "every step committed nothing, so no step can be weighted")
    return [value / total for value in raw]


def logsigmoid(value: float) -> float:
    """log(1 / (1 + exp(-x))), written so large magnitudes do not overflow."""
    if value >= 0:
        return -math.log1p(math.exp(-value))
    return value - math.log1p(math.exp(value))


def preference_logits(policy_win: Any, policy_lose: Any, reference_win: Any, reference_lose: Any, beta: float) -> list:
    """The per-step preference logit: beta times the policy-minus-reference advantage of winner over loser.

    The same expression applies elementwise to tensors, so the training backend reuses it unchanged.
    """
    parts = [list(series) for series in (policy_win, policy_lose, reference_win, reference_lose)]
    lengths = {len(series) for series in parts}
    if len(lengths) != 1:
        raise ImprovementError("weights_invalid", f"the four log-probability series have lengths {sorted(lengths)}")
    if beta <= 0 or not math.isfinite(beta):
        raise ImprovementError("beta_invalid", f"beta must be a finite positive number, got {beta}")
    win, lose, ref_win, ref_lose = parts
    return [beta * ((win[t] - ref_win[t]) - (lose[t] - ref_lose[t])) for t in range(len(win))]


def stepwise_preference_loss(logits: Any, weights: Any) -> float:
    """B2: the weighted stepwise loss. Only the steps after the branch are passed in, so only they learn."""
    logit_list, weight_list = list(logits), list(weights)
    if len(logit_list) != len(weight_list):
        raise ImprovementError("weights_invalid", f"{len(logit_list)} logits against {len(weight_list)} weights")
    if not logit_list:
        raise ImprovementError("weights_invalid", "no steps to take a loss over")
    total = sum(weight_list)
    if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ImprovementError("weights_invalid", f"weights must sum to 1, they sum to {total}")
    return -sum(weight * logsigmoid(logit) for logit, weight in zip(logit_list, weight_list))


# ---------------------------------------------------------------- B1 beta control


@dataclass
class BetaController:
    """Move beta so the measured log-likelihood tracks a target, with the step size clamped both ways."""

    target: float
    gain: float
    lower: float
    upper: float
    max_factor: float
    beta: float
    history: list = field(default_factory=list)

    def __post_init__(self) -> None:
        for name, value in (("gain", self.gain), ("beta", self.beta), ("lower", self.lower), ("upper", self.upper)):
            if value <= 0 or not math.isfinite(value):
                raise ImprovementError("beta_invalid", f"{name} must be a finite positive number, got {value}")
        if self.max_factor <= 1 or not math.isfinite(self.max_factor):
            raise ImprovementError("beta_invalid", f"control_max_factor must be greater than 1, got {self.max_factor}")
        if self.lower > self.upper:
            raise ImprovementError("beta_invalid", f"beta bounds are inverted: [{self.lower}, {self.upper}]")
        self.beta = min(max(self.beta, self.lower), self.upper)

    def observe(self, measured: float) -> float:
        """One control step. Likelihood below target raises beta, which pulls the policy back."""
        value = _finite(measured, "loglik_invalid", "the measured log-likelihood")
        factor = math.exp(self.gain * (self.target - value))
        factor = min(max(factor, 1 / self.max_factor), self.max_factor)
        before = self.beta
        self.beta = min(max(before * factor, self.lower), self.upper)
        self.history.append(
            {"measured": value, "target": self.target, "factor": factor, "beta_before": before, "beta_after": self.beta}
        )
        return self.beta


def make_beta_controller(config: "ResolvedConfig") -> Optional[BetaController]:
    """A controller only when B1 is switched on and a target is recorded; otherwise beta stays fixed."""
    training = config.settings.training
    if training.beta_control == "off":
        return None
    if training.loglik_target is None:
        raise ImprovementError("beta_invalid", "training.beta_control is on but training.loglik_target is unset")
    lower, upper = training.beta_bounds
    return BetaController(
        target=training.loglik_target,
        gain=training.control_gain,
        lower=lower,
        upper=upper,
        max_factor=training.control_max_factor,
        beta=training.beta,
    )


# ---------------------------------------------------------------- B3 rounds


@dataclass(frozen=True)
class RoundPlan:
    """How one run is split. Total steps are held against the single-pass budget so ablations stay matched."""

    rounds: int
    steps_per_round: int
    samples_per_round: int
    requested_steps: int

    @property
    def total_steps(self) -> int:
        return self.rounds * self.steps_per_round

    @property
    def matches_budget(self) -> bool:
        return self.total_steps == self.requested_steps


def plan_rounds(settings: "Settings") -> RoundPlan:
    training = settings.training
    per_round = training.steps_per_round
    if per_round is None:
        per_round = max(1, math.ceil(training.optimizer_steps / training.rounds))
    return RoundPlan(training.rounds, per_round, training.samples_per_round, training.optimizer_steps)
