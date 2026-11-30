"""BL-013 backend seam, A1 strand-symmetric pessimistic reward, A3 saturating reward and A2 preference pairs (notebook cell 29).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import math
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional

from ..config import ResolvedConfig, sanitize_value


IMP_SCHEMA_VERSION = 1
IMP_STAGE = "stage1_train"
IMP_FAMILY = "improve"
IMP_FILE_NAME = "improvement.json"
IMP_ROUNDS_FILE_NAME = "rounds.json"
IMP_DIAGNOSTICS_FILE_NAME = "diagnostics.json"
IMP_BASES = "ACGT"
IMP_COMPLEMENT = str.maketrans("ACGT", "TGCA")
# Shifts are tried in this order after the identity and the reverse complement, so M fixes the view set.
IMP_SHIFT_LADDER = (5, -5, 10, -10, 20, -20)
IMP_MAX_VIEWS = 2 + len(IMP_SHIFT_LADDER)
IMP_REASONS = (
    "backend_incomplete",
    "no_samples",
    "no_pairs",
    "reward_invalid",
    "loglik_invalid",
    "branch_invalid",
    "weights_invalid",
    "beta_invalid",
    "round_failed",
    "resume_mismatch",
)


class ImprovementError(RuntimeError):
    """A proposal step could not run. The reason names the step, never a path or a URL."""

    def __init__(self, reason: str, message: str) -> None:
        if reason not in IMP_REASONS:
            raise ValueError(f"unknown improvement error reason {reason!r}")
        super().__init__(sanitize_value(f"{IMP_STAGE} [{reason}] {message}"))
        self.reason = reason
        self.stage = IMP_STAGE


# ---------------------------------------------------------------- the backend seam
# Every proposal talks to this interface and never imports torch, so the checks below drive the
# whole pipeline with a fake. BL-004 (the clone) and BL-005 (the path patches) supply the real one.

IMP_BACKEND_METHODS = {
    "seed": "seed every library before a round",
    "sample": "sample a batch of sequences through the full chain",
    "score": "fine-tuning oracle scores, no_grad, one float per sequence",
    "approx_loglik": "approximate log-likelihood under the frozen pretrained model",
    "train_on_pairs": "one optimizer step on weighted preference pairs",
}
IMP_BACKEND_OPTIONAL = {
    "sample_prefix": "B2: denoise part of the chain and return the partial state",
    "sample_from": "B2: continue a partial state to the end, returning the trajectory",
    "step_logps": "B2: per-step log-probabilities for a trajectory, policy and reference",
    "set_adapters": "B4: enable or disable LoRA adapters in place",
    "confidences": "C3: per-position confidence for the polish pass",
    "partial_value": "C2: score a partial state for resampling",
}


def backend_gaps(backend: Any, wanted: Any = ()) -> list:
    """Name the methods a backend is missing, required ones first, so a live cell can say why it stops."""
    missing = [f"{name} ({why})" for name, why in IMP_BACKEND_METHODS.items() if not callable(getattr(backend, name, None))]
    for name in wanted:
        why = IMP_BACKEND_OPTIONAL.get(name, "optional capability")
        if not callable(getattr(backend, name, None)):
            missing.append(f"{name} ({why})")
    return missing


def require_backend(backend: Any, wanted: Any = ()) -> None:
    gaps = backend_gaps(backend, wanted)
    if gaps:
        raise ImprovementError("backend_incomplete", "the backend does not provide " + "; ".join(gaps))


# ---------------------------------------------------------------- A1 reward views


def reverse_complement(sequence: str) -> str:
    """The reverse complement, which leaves true enhancer activity unchanged."""
    return sequence.translate(IMP_COMPLEMENT)[::-1]


def circular_shift(sequence: str, offset: int) -> str:
    """Rotate a sequence; a small rotation keeps its motif content and their spacing."""
    if not sequence:
        return sequence
    offset %= len(sequence)
    return sequence[offset:] + sequence[:offset]


def augment_views(sequence: str, count: int) -> list:
    """The first `count` activity-preserving views: identity, reverse complement, then fixed shifts."""
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= IMP_MAX_VIEWS:
        raise ImprovementError("reward_invalid", f"augmentations must be an integer in [1, {IMP_MAX_VIEWS}], got {count!r}")
    views = [sequence]
    if count >= 2:
        views.append(reverse_complement(sequence))
    for offset in IMP_SHIFT_LADDER[: max(0, count - 2)]:
        views.append(circular_shift(sequence, offset))
    return views


def _finite(value: Any, reason: str, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ImprovementError(reason, f"{what} must be a finite number, got {value!r}")
    return float(value)


def pessimistic_reward(view_scores: Any, pessimism_lambda: float) -> float:
    """Mean minus lambda times the spread across views: a score that only one view likes is penalised."""
    scores = [_finite(value, "reward_invalid", "a view score") for value in view_scores]
    if not scores:
        raise ImprovementError("reward_invalid", "a sequence has no view scores")
    if pessimism_lambda < 0:
        raise ImprovementError("reward_invalid", f"pessimism_lambda must be at least 0, got {pessimism_lambda}")
    if len(scores) == 1:
        return scores[0]
    return statistics.fmean(scores) - pessimism_lambda * statistics.pstdev(scores)


def nearest_rank_quantile(values: Any, quantile: float) -> float:
    """The nearest-rank quantile: stable on small samples and never interpolates past the data."""
    ordered = sorted(_finite(value, "reward_invalid", "a natural activity value") for value in values)
    if not ordered:
        raise ImprovementError("reward_invalid", "no values to take a quantile of")
    if not 0 < quantile <= 1:
        raise ImprovementError("reward_invalid", f"quantile must be in (0, 1], got {quantile}")
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def saturating_reward(reward: float, cap: Optional[float]) -> float:
    """A3: bend the reward toward a ceiling taken from natural activity, so drift stops paying."""
    value = _finite(reward, "reward_invalid", "a reward")
    if cap is None:
        return value
    if cap <= 0 or not math.isfinite(cap):
        raise ImprovementError("reward_invalid", f"the reward cap must be a finite positive number, got {cap}")
    return cap * math.tanh(value / cap)


@dataclass(frozen=True)
class RewardShaper:
    """A1 and A3 as one callable: views, pessimism, then the cap. Defaults reproduce the plain score."""

    augmentations: int = 1
    pessimism_lambda: float = 0.0
    cap: Optional[float] = None

    @classmethod
    def from_config(cls, config: "ResolvedConfig", cap: Optional[float] = None) -> "RewardShaper":
        reward = config.settings.reward
        return cls(reward.augmentations, reward.pessimism_lambda, cap)

    @property
    def is_identity(self) -> bool:
        return self.augmentations == 1 and self.pessimism_lambda == 0.0 and self.cap is None

    def view_batch(self, sequences: Any) -> tuple:
        """Flatten every sequence's views into one scoring batch; the oracle sees one list, not many calls."""
        flat, spans, cursor = [], [], 0
        for sequence in sequences:
            views = augment_views(sequence, self.augmentations)
            flat.extend(views)
            spans.append((cursor, cursor + len(views)))
            cursor += len(views)
        return flat, spans

    def reduce(self, flat_scores: Any, spans: Any) -> list:
        scores = list(flat_scores)
        expected = spans[-1][1] if spans else 0
        if len(scores) != expected:
            raise ImprovementError("reward_invalid", f"the oracle returned {len(scores)} scores for {expected} views")
        return [saturating_reward(pessimistic_reward(scores[start:stop], self.pessimism_lambda), self.cap) for start, stop in spans]

    def score(self, sequences: Any, scorer: Callable) -> list:
        """Score every sequence under its views in one oracle call, then reduce."""
        sequences = list(sequences)
        if not sequences:
            return []
        flat, spans = self.view_batch(sequences)
        return self.reduce(scorer(flat), spans)


# ---------------------------------------------------------------- A2 labelling and pairs


@dataclass(frozen=True)
class PreferencePair:
    """One comparison: the winner's index, the loser's index, and the gap in label units."""

    win: int
    lose: int
    gap: float


def label_rewards(rewards: Any, labeling: str) -> list:
    """Put rewards on a comparable scale: raw margins, z-scores, or ranks in [0, 1]."""
    values = [_finite(value, "reward_invalid", "a reward") for value in rewards]
    if not values:
        raise ImprovementError("no_pairs", "no rewards to label")
    if labeling == "margin":
        return values
    if labeling == "zscore":
        spread = statistics.pstdev(values)
        if spread == 0:
            return [0.0 for _ in values]
        mean = statistics.fmean(values)
        return [(value - mean) / spread for value in values]
    if labeling == "rank":
        if len(values) == 1:
            return [0.5]
        order = sorted(range(len(values)), key=lambda index: values[index])
        ranks = [0.0] * len(values)
        position = 0
        while position < len(order):
            stop = position
            while stop + 1 < len(order) and values[order[stop + 1]] == values[order[position]]:
                stop += 1
            shared = (position + stop) / 2 / (len(values) - 1)
            for index in order[position : stop + 1]:
                ranks[index] = shared
            position = stop + 1
        return ranks
    raise ImprovementError("no_pairs", f"unknown labeling '{labeling}'")


def gap_threshold(gaps: Any, min_gap_quantile: float) -> float:
    """The smallest gap a pair may have: that quantile of the gaps actually seen in this batch.

    A quantile rather than an absolute gap, so the rule means the same under every labeling and every
    reward variant in A1 and A3. 0 keeps every pair, which is the behaviour before this change.
    """
    if not 0 <= min_gap_quantile < 1:
        raise ImprovementError("no_pairs", f"min_gap_quantile must be in [0, 1), got {min_gap_quantile}")
    positive = [value for value in gaps if value > 0]
    if min_gap_quantile == 0 or not positive:
        return 0.0
    return nearest_rank_quantile(positive, min_gap_quantile)


def filter_pairs(pairs: Any, min_gap_quantile: float) -> list:
    """Drop the ambiguous middle, keeping the ends of the batch where the preference is clear."""
    kept = [pair for pair in pairs if pair.gap > 0]
    threshold = gap_threshold([pair.gap for pair in kept], min_gap_quantile)
    return [pair for pair in kept if pair.gap >= threshold]


def fold_pairs(rewards: Any, *, labeling: str = "margin") -> list:
    """Fold the batch: best against worst, second against second worst. Folding maximises every gap."""
    labels = label_rewards(rewards, labeling)
    order = sorted(range(len(labels)), key=lambda index: labels[index])
    pairs = []
    for position in range(len(order) // 2):
        low, high = order[position], order[-1 - position]
        pairs.append(PreferencePair(high, low, labels[high] - labels[low]))
    return pairs


def form_pairs(rewards: Any, *, labeling: str = "margin", min_gap_quantile: float = 0.0) -> list:
    """The independent-sample road: fold the batch into pairs, then drop the ambiguous middle."""
    return filter_pairs(fold_pairs(rewards, labeling=labeling), min_gap_quantile)


def pair_from_branch(rewards: Any, indices: Any, *, labeling: str = "margin") -> Optional[PreferencePair]:
    """B2 fixes the pair, so A2 only measures its gap here; the round filters by quantile afterwards."""
    labels = label_rewards(rewards, labeling)
    chosen = list(indices)
    if len(chosen) != 2:
        raise ImprovementError("no_pairs", f"a branch pair needs exactly two continuations, got {len(chosen)}")
    first, second = chosen
    win, lose = (first, second) if labels[first] >= labels[second] else (second, first)
    gap = labels[win] - labels[lose]
    return None if gap <= 0 else PreferencePair(win, lose, gap)
