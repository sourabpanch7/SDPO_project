"""BL-013 to BL-018 offline checks against a fake backend (notebook cell 35).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import csv
import inspect
import json
import math
import random
import statistics
import tempfile
import textwrap
from typing import Any, Optional

from ..config import OverrideDomainError, OverrideTypeError, resolve_config, ResolvedConfig
from ..data_assets import AssetError
from ..improvements.diagnostics import (
    diagnostics_report, duplicate_rate, format_diagnostics, identity, kmer_correlation, kmer_entropy,
    kmer_frequencies, max_pairwise_identity, motif_copies, oracle_agreement, pearson, top_fraction_overlap,
)
from ..improvements.inference import (
    adapters_disabled, apply_polish, best_of_n, curve_dominates, effective_sample_size, gate_status,
    IMP_BASELINE_DNA, lora_memory_plan, lora_parameter_count, LoraSpec, lowest_confidence_positions,
    pareto_front, smc_checkpoints, softmax_weights, systematic_resample,
)
from ..improvements.objective import (
    BetaController, branch_cost_chains, branch_points, cosine_commit_schedule, logsigmoid,
    make_beta_controller, plan_rounds, preference_logits, step_weights, stepwise_preference_loss,
)
from ..improvements.reward import (
    augment_views, circular_shift, filter_pairs, fold_pairs, form_pairs, gap_threshold, IMP_BASES,
    IMP_FILE_NAME, IMP_MAX_VIEWS, IMP_ROUNDS_FILE_NAME, ImprovementError, label_rewards,
    nearest_rank_quantile, pair_from_branch, pessimistic_reward, reverse_complement, RewardShaper,
    saturating_reward,
)
from ..improvements.runner import (
    collect_branched_pairs, collect_folded_pairs, improvement_tracking_record, run_improvement_rounds,
)
from ..improvements.variants import (
    _training_file, IMPROVEMENT_VARIANT_NOTES, IMPROVEMENT_VARIANTS, natural_activity_cap, natural_reference,
    stream_training_rows, variant_config, variant_overrides, variant_table,
)
from ..tracking import SDPO_PAPER_DNA
from ..verification import (
    CHECK_NOT_RUN, CheckSkipped, expect_error, LEGACY_PATH_MARKERS, run_check, RUN_MANIFEST, source_mentions,
    VERIFICATION_TABLE,
)
from .data_assets_checks import unguarded_union_annotations


IMP_FAKE_MOTIF = "GGGG"
# A sequence that opens with this scores well under the identity view only: a reverse complement or a
# shift breaks it. It stands in for the oracle artefacts that A1's pessimism is meant to remove.
IMP_FAKE_ARTEFACT = "AAAACCCC"


class _FakeImprovementBackend:
    """Stands in for the upstream model: no torch, no GPU, no network, and deterministic.

    Reward rises with copies of a planted motif. Training raises the motif rate and drifts the
    log-likelihood down, and a larger beta slows that drift, so the B1 controller has something to control.
    """

    def __init__(
        self,
        *,
        length: int = 200,
        steps: int = 16,
        motif_rate: float = 0.5,
        artefact_rate: float = 0.0,
        flat_scores: bool = False,
        drift_per_step: float = 0.4,
        base_loglik: float = -246.0,
        fail_on_round: Optional[int] = None,
        adapters: bool = True,
    ) -> None:
        self.length, self.steps = length, steps
        self.motif_rate, self.artefact_rate = motif_rate, artefact_rate
        self.flat_scores = flat_scores
        self.drift_per_step, self.base_loglik = drift_per_step, base_loglik
        self.fail_on_round, self.adapters = fail_on_round, adapters
        self.drift = 0.0
        self.calls: list = []
        self.adapter_states: list = []
        self.train_batches: list = []
        self.rounds_seen = 0

    # -- helpers -------------------------------------------------------
    def _draw(self, seed: int) -> Any:
        return random.Random((seed * 2654435761) % (2**32))

    def _sequence(self, rng: Any) -> str:
        bases = [rng.choice(IMP_BASES) for _ in range(self.length)]
        if rng.random() < self.motif_rate:
            at = rng.randrange(0, self.length - len(IMP_FAKE_MOTIF))
            bases[at : at + len(IMP_FAKE_MOTIF)] = list(IMP_FAKE_MOTIF)
        if rng.random() < self.artefact_rate:
            bases[: len(IMP_FAKE_ARTEFACT)] = list(IMP_FAKE_ARTEFACT)
        return "".join(bases)

    # -- required surface ----------------------------------------------
    def seed(self, seed: int) -> None:
        self.calls.append(("seed", seed))
        self.rounds_seen += 1
        if self.fail_on_round is not None and self.rounds_seen > self.fail_on_round:
            raise ImprovementError("round_failed", f"the fake backend was told to fail after round {self.fail_on_round}")

    def sample(self, *, num_steps: int, batch: int, seed: int = 0) -> list:
        self.calls.append(("sample", num_steps, batch))
        rng = self._draw(seed)
        return [self._sequence(rng) for _ in range(batch)]

    def score(self, sequences: Any) -> list:
        self.calls.append(("score", len(list(sequences))))
        scores = []
        for sequence in sequences:
            if self.flat_scores:
                scores.append(1.0)
                continue
            # Counting both strands makes the score strand-symmetric, as a real activity oracle is.
            copies = sequence.count(IMP_FAKE_MOTIF) + reverse_complement(sequence).count(IMP_FAKE_MOTIF)
            artefact = 5.0 if sequence.startswith(IMP_FAKE_ARTEFACT) else 0.0
            scores.append(copies + artefact + (sum(map(ord, sequence)) % 1000) / 10000)
        return scores

    def approx_loglik(self, sequences: Any) -> list:
        items = list(sequences)
        self.calls.append(("approx_loglik", len(items)))
        return [self.base_loglik - self.drift + (index % 5) * 0.1 for index, _ in enumerate(items)]

    def train_on_pairs(self, pairs: Any, *, beta: float) -> dict:
        batch = list(pairs)
        self.train_batches.append(batch)
        self.drift += self.drift_per_step / max(beta, 1e-6)
        self.motif_rate = min(1.0, self.motif_rate + 0.02 * len(batch))
        return {"loss": max(0.01, 0.7 - 0.01 * len(self.train_batches)), "pairs": len(batch)}

    # -- optional surface ----------------------------------------------
    def sample_prefix(self, *, num_steps: int, seed: int = 0) -> dict:
        self.calls.append(("sample_prefix", num_steps))
        schedule = cosine_commit_schedule(self.length, self.steps)
        committed = sum(schedule[:num_steps])
        rng = self._draw(seed)
        return {"steps_done": num_steps, "committed_tokens": committed, "bases": "".join(rng.choice(IMP_BASES) for _ in range(committed)), "seed": seed}

    def sample_from(self, state: Any, *, num_steps: int, seed: int = 0) -> dict:
        self.calls.append(("sample_from", num_steps))
        schedule = cosine_commit_schedule(self.length, self.steps)
        done = state["steps_done"]
        committed = schedule[done : done + num_steps]
        shortfall = self.length - state["committed_tokens"] - sum(committed)
        if committed and shortfall:
            committed = list(committed)
            committed[-1] += shortfall
        rng = self._draw(seed)
        tail = self._sequence(rng)[state["committed_tokens"] :]
        return {"sequence": state["bases"] + tail, "committed": list(committed)}

    def step_logps(self, sequence: str, *, reference: bool = False) -> list:
        rng = self._draw(len(sequence) + (7 if reference else 0))
        return [-abs(rng.gauss(0.5, 0.1)) for _ in range(self.steps)]

    def set_adapters(self, enabled: bool) -> None:
        self.adapters = bool(enabled)
        self.adapter_states.append(bool(enabled))

    def confidences(self, sequence: str) -> list:
        rng = self._draw(len(sequence))
        return [rng.random() for _ in sequence]

    def partial_value(self, states: Any) -> list:
        return [float(state["committed_tokens"]) for state in states]

IMP_CHECK_STEPS = 16
IMP_CHECK_LENGTH = 200


def _imp_config(workspace: Any, **sections: Any) -> "ResolvedConfig":
    """A throwaway configuration whose defaults reproduce the single offline pass (variant R0)."""
    overrides = {
        "tracking": {"experiment_name": "improvement-check"},
        "sampling": {"diffusion_steps": IMP_CHECK_STEPS},
        "training": {"optimizer_steps": 6, "samples_per_round": 24, "control_samples": 8},
    }
    for group, values in sections.items():
        merged = dict(overrides.get(group, {}))
        merged.update(values)
        overrides[group] = merged
    return resolve_config(base_path=workspace, overrides=overrides, environ={})


def _imp_objects() -> list:
    """The improvement functions whose source the scans below read."""
    return [
        reverse_complement, augment_views, pessimistic_reward, saturating_reward, RewardShaper,
        label_rewards, fold_pairs, filter_pairs, gap_threshold, branch_points, branch_cost_chains,
        cosine_commit_schedule, step_weights, preference_logits, stepwise_preference_loss,
        BetaController, make_beta_controller, plan_rounds, lora_parameter_count, lora_memory_plan,
        adapters_disabled, best_of_n, effective_sample_size, systematic_resample,
        lowest_confidence_positions, apply_polish, pareto_front, curve_dominates, gate_status,
        kmer_frequencies, pearson, duplicate_rate, kmer_entropy, oracle_agreement,
        collect_folded_pairs, collect_branched_pairs, run_improvement_rounds, improvement_tracking_record,
        natural_reference, natural_activity_cap, variant_config,
    ]


# ---------------------------------------------------------------- A1 to A3


def check_reward_views() -> None:
    # A real 200 bp sequence: at that length the shift ladder gives distinct views, which a 10-mer cannot.
    draw = random.Random(11)
    sequence = "".join(draw.choice(IMP_BASES) for _ in range(IMP_CHECK_LENGTH))
    assert reverse_complement("ACGTTTGGCA") == "TGCCAAACGT"
    assert reverse_complement(reverse_complement(sequence)) == sequence
    assert circular_shift(sequence, 0) == sequence and circular_shift(sequence, len(sequence)) == sequence
    assert circular_shift(circular_shift(sequence, 3), -3) == sequence
    views = augment_views(sequence, 4)
    assert len(views) == 4 and views[0] == sequence and views[1] == reverse_complement(sequence)
    assert len(set(views)) == 4, "the four views must differ, or the spread is zero by construction"
    assert augment_views(sequence, 1) == [sequence]
    for bad in (0, -1, IMP_MAX_VIEWS + 1, 2.0, True):
        try:
            augment_views(sequence, bad)
        except ImprovementError as exc:
            assert exc.reason == "reward_invalid"
        else:
            raise AssertionError(f"augmentations {bad!r} was accepted")


def check_pessimism_removes_artefacts() -> None:
    backend = _FakeImprovementBackend()
    genuine = "T" * 50 + IMP_FAKE_MOTIF + "T" * 46 + IMP_FAKE_MOTIF + "T" * 96
    artefact = IMP_FAKE_ARTEFACT + "T" * 92 + IMP_FAKE_MOTIF + "T" * 96
    plain = RewardShaper(augmentations=1, pessimism_lambda=0.0)
    assert plain.is_identity and plain.score([genuine], backend.score) == backend.score([genuine])
    mean_only = RewardShaper(augmentations=4, pessimism_lambda=0.0).score([genuine, artefact], backend.score)
    pessimistic = RewardShaper(augmentations=4, pessimism_lambda=1.0).score([genuine, artefact], backend.score)
    penalty = [before - after for before, after in zip(mean_only, pessimistic)]
    assert penalty[1] > penalty[0], f"the artefact must lose more than the genuine motif, got {penalty}"
    assert pessimistic[0] > pessimistic[1], "after the penalty the genuine sequence must win"
    assert math.isclose(pessimistic[0], mean_only[0], rel_tol=0.35), "a motif that survives every view keeps its score"
    try:
        pessimistic_reward([1.0, float("inf")], 0.0)
    except ImprovementError as exc:
        assert exc.reason == "reward_invalid"
    else:
        raise AssertionError("a non-finite view score was accepted")


def check_reward_cap() -> None:
    assert saturating_reward(3.0, None) == 3.0
    cap = 10.0
    assert saturating_reward(100.0, cap) < cap, "a reward ten times the cap is still bent below it"
    assert saturating_reward(1000.0, cap) <= cap, "the cap is a limit, and float arithmetic reaches it"
    assert saturating_reward(100.0, cap) > saturating_reward(20.0, cap), "the cap must keep the order"
    assert math.isclose(saturating_reward(0.5, cap), cap * math.tanh(0.05))
    assert saturating_reward(-4.0, cap) < 0, "a negative reward stays negative"
    for bad in (0.0, -1.0, float("inf")):
        try:
            saturating_reward(1.0, bad)
        except ImprovementError as exc:
            assert exc.reason == "reward_invalid"
        else:
            raise AssertionError(f"cap {bad} was accepted")
    values = list(range(1, 11))
    assert nearest_rank_quantile(values, 0.9) == 9 and nearest_rank_quantile(values, 1.0) == 10
    assert nearest_rank_quantile(values, 0.01) == 1


def check_labelling_and_pairs() -> None:
    rewards = [5.0, 1.0, 3.0, 3.0]
    assert label_rewards(rewards, "margin") == rewards
    ranks = label_rewards(rewards, "rank")
    assert ranks == [1.0, 0.0, 0.5, 0.5], f"ties must share a rank, got {ranks}"
    zscores = label_rewards(rewards, "zscore")
    assert math.isclose(statistics.fmean(zscores), 0.0, abs_tol=1e-12)
    assert math.isclose(statistics.pstdev(zscores), 1.0, rel_tol=1e-12)
    assert label_rewards([2.0, 2.0], "zscore") == [0.0, 0.0], "a flat batch must not divide by zero"
    folded = fold_pairs([5.0, 1.0, 3.0, 4.0])
    assert [(pair.win, pair.lose) for pair in folded] == [(0, 1), (3, 2)], "folding pairs the ends inward"
    assert folded[0].gap > folded[1].gap, "the first fold must hold the widest gap"
    gaps = [9.0, 5.0, 1.0]
    assert gap_threshold(gaps, 0.0) == 0.0 and gap_threshold(gaps, 0.5) == 5.0
    kept = form_pairs([10.0, 1.0, 5.0, 6.0, 7.0, 2.0], min_gap_quantile=0.5)
    assert len(kept) == 2 and min(pair.gap for pair in kept) >= 5.0, "the ambiguous middle must go"
    assert len(form_pairs([10.0, 1.0, 5.0, 6.0, 7.0, 2.0])) == 3, "quantile 0 keeps every pair"
    assert form_pairs([4.0, 4.0, 4.0, 4.0]) == [], "a batch with no signal yields no pair"
    for bad in (-0.1, 1.0, 2.0):
        try:
            gap_threshold(gaps, bad)
        except ImprovementError as exc:
            assert exc.reason == "no_pairs"
        else:
            raise AssertionError(f"min_gap_quantile {bad} was accepted")
    pair = pair_from_branch([2.0, 7.0], [0, 1])
    assert pair is not None and (pair.win, pair.lose, pair.gap) == (1, 0, 5.0)
    assert pair_from_branch([3.0, 3.0], [0, 1]) is None, "a tie teaches nothing"


# ---------------------------------------------------------------- B2


def check_branch_points() -> None:
    assert branch_points(16, "off", 3) == []
    for kind in ("uniform", "early", "middle", "late"):
        points = branch_points(16, kind, 3)
        assert points and all(1 <= point <= 15 for point in points), f"{kind} left the chain: {points}"
        assert points == sorted(set(points)), f"{kind} repeated or unordered: {points}"
    assert max(branch_points(16, "early", 3)) <= 16 // 3 + 1
    assert min(branch_points(16, "late", 3)) >= 2 * 16 // 3
    assert branch_points(16, "uniform", 1) == [8], "one point sits in the middle of its band"
    for steps, kind, count in ((1, "uniform", 2), (16, "nope", 2), (16, "uniform", 0)):
        try:
            branch_points(steps, kind, count)
        except ImprovementError as exc:
            assert exc.reason == "branch_invalid"
        else:
            raise AssertionError(f"branch_points({steps}, {kind!r}, {count}) was accepted")


def check_branch_cost() -> None:
    half = branch_cost_chains(8, 16)
    assert math.isclose(half["branched_chains"], 1.5) and math.isclose(half["saving"], 0.25)
    assert math.isclose(branch_cost_chains(0, 16)["branched_chains"], 2.0), "branching at the start is two chains"
    assert math.isclose(branch_cost_chains(16, 16)["branched_chains"], 1.0), "branching at the end is one"
    assert branch_cost_chains(12, 16, 4)["branched_chains"] < 4.0
    for at, steps in ((-1, 16), (17, 16), (1, 0)):
        try:
            branch_cost_chains(at, steps)
        except ImprovementError as exc:
            assert exc.reason == "branch_invalid"
        else:
            raise AssertionError(f"branch_cost_chains({at}, {steps}) was accepted")


def check_step_weights() -> None:
    schedule = cosine_commit_schedule(IMP_CHECK_LENGTH, 8)
    assert sum(schedule) == IMP_CHECK_LENGTH and all(count > 0 for count in schedule)
    assert schedule[0] < schedule[-1], "a cosine schedule commits little early and much late"
    uniform = step_weights(schedule, IMP_CHECK_LENGTH, 0.0)
    assert all(math.isclose(weight, 1 / len(schedule)) for weight in uniform), "gamma 0 is the old behaviour"
    commit = step_weights(schedule, IMP_CHECK_LENGTH, 1.0, "commit")
    mask = step_weights(schedule, IMP_CHECK_LENGTH, 1.0, "mask")
    for weights in (uniform, commit, mask):
        assert math.isclose(sum(weights), 1.0, rel_tol=1e-12)
    assert commit[-1] > commit[0], "the commit basis follows the written formula and favours late steps"
    assert mask[0] > mask[-1], "the mask basis favours the early steps that fix the layout"
    assert step_weights([0, 5, 5], 10, 1.0)[0] == 0.0, "a step that commits nothing earns no weight"
    for counts, length, gamma in (([], 10, 1.0), ([1], 0, 1.0), ([1], 10, -1.0), ([11], 10, 1.0), ([0], 10, 1.0)):
        try:
            step_weights(counts, length, gamma)
        except ImprovementError as exc:
            assert exc.reason == "weights_invalid"
        else:
            raise AssertionError(f"step_weights({counts}, {length}, {gamma}) was accepted")


def check_stepwise_loss() -> None:
    for value in (-40.0, -1.0, 0.0, 1.0, 40.0):
        assert math.isclose(logsigmoid(value), math.log(1 / (1 + math.exp(-value))), abs_tol=1e-9)
    assert logsigmoid(-800.0) < -700, "a large negative logit must not overflow"
    tied = stepwise_preference_loss([0.0, 0.0], [0.5, 0.5])
    assert math.isclose(tied, math.log(2)), f"an even pair costs log 2, got {tied}"
    ahead = preference_logits([0.0, 0.0], [-1.0, -1.0], [0.0, 0.0], [0.0, 0.0], 1.0)
    assert ahead == [1.0, 1.0] and stepwise_preference_loss(ahead, [0.5, 0.5]) < tied
    assert preference_logits([0.0], [-1.0], [0.0], [0.0], 2.0) == [2.0], "beta scales the logit"
    reference_shift = preference_logits([1.0], [0.0], [1.0], [0.0], 1.0)
    assert reference_shift == [0.0], "a winner the reference likes equally earns nothing"
    weighted = stepwise_preference_loss([5.0, -5.0], [1.0, 0.0])
    assert weighted < stepwise_preference_loss([5.0, -5.0], [0.0, 1.0]), "weights must move the loss"
    for logits, weights, reason in (([0.0], [0.4], "weights_invalid"), ([0.0, 0.0], [1.0], "weights_invalid"), ([], [], "weights_invalid")):
        try:
            stepwise_preference_loss(logits, weights)
        except ImprovementError as exc:
            assert exc.reason == reason
        else:
            raise AssertionError(f"stepwise_preference_loss({logits}, {weights}) was accepted")
    try:
        preference_logits([0.0], [0.0], [0.0], [0.0], 0.0)
    except ImprovementError as exc:
        assert exc.reason == "beta_invalid"
    else:
        raise AssertionError("beta 0 was accepted")


# ---------------------------------------------------------------- B1 and B3


def check_beta_controller() -> None:
    controller = BetaController(target=-246.0, gain=0.02, lower=0.05, upper=5.0, max_factor=2.0, beta=0.5)
    below = controller.observe(-256.0)
    assert below > 0.5, "likelihood under the target must raise beta and pull the policy back"
    assert math.isclose(below, 0.5 * math.exp(0.2)), f"the controller must follow its own formula, got {below}"
    above = controller.observe(-240.0)
    assert above < below, "likelihood above the target buys more reward"
    assert len(controller.history) == 2 and controller.history[0]["target"] == -246.0
    clamped = BetaController(target=0.0, gain=1.0, lower=0.05, upper=5.0, max_factor=2.0, beta=1.0)
    assert clamped.observe(-100.0) == 2.0, "one step may not move beta by more than max_factor"
    assert clamped.observe(-100.0) == 4.0 and clamped.observe(-100.0) == 5.0, "beta stops at its upper bound"
    floored = BetaController(target=-100.0, gain=1.0, lower=0.5, upper=5.0, max_factor=2.0, beta=0.6)
    assert floored.observe(0.0) == 0.5, "beta stops at its lower bound"
    try:
        controller.observe(float("nan"))
    except ImprovementError as exc:
        assert exc.reason == "loglik_invalid"
    else:
        raise AssertionError("a non-finite measurement was accepted")
    for bad in ({"gain": 0.0}, {"max_factor": 1.0}, {"lower": 9.0}):
        arguments = {"target": -246.0, "gain": 0.02, "lower": 0.05, "upper": 5.0, "max_factor": 2.0, "beta": 0.5}
        arguments.update(bad)
        try:
            BetaController(**arguments)
        except ImprovementError as exc:
            assert exc.reason == "beta_invalid"
        else:
            raise AssertionError(f"BetaController({bad}) was accepted")


def check_controller_from_config() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        assert make_beta_controller(_imp_config(workspace)) is None, "B1 is off by default"
        on = _imp_config(workspace, training={"beta_control": "target", "loglik_target": -246.0})
        controller = make_beta_controller(on)
        assert controller is not None and controller.target == -246.0
        assert (controller.lower, controller.upper) == tuple(on.settings.training.beta_bounds)
        try:
            make_beta_controller(_imp_config(workspace, training={"beta_control": "target"}))
        except ImprovementError as exc:
            assert exc.reason == "beta_invalid" and "loglik_target" in str(exc)
        else:
            raise AssertionError("control was switched on with no target")


def check_round_plan() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        single = plan_rounds(_imp_config(workspace, training={"optimizer_steps": 736}).settings)
        assert (single.rounds, single.steps_per_round, single.total_steps) == (1, 736, 736)
        assert single.matches_budget, "the default must be the single offline pass, step for step"
        three = plan_rounds(_imp_config(workspace, training={"optimizer_steps": 736, "rounds": 3}).settings)
        assert three.steps_per_round == 246 and three.total_steps == 738
        assert not three.matches_budget, "3 x 246 overshoots 736, and the ablation must say so"
        exact = plan_rounds(_imp_config(workspace, training={"optimizer_steps": 736, "rounds": 2, "steps_per_round": 368}).settings)
        assert exact.total_steps == 736 and exact.matches_budget


# ---------------------------------------------------------------- B4 and C


def check_lora_plan() -> None:
    shapes = {"blocks.0.attn.qkv": (768, 768), "blocks.0.mlp.fc": (3072, 768), "embed.tokens": (5, 768)}
    assert lora_parameter_count(shapes, LoraSpec(rank=0)) == 0, "rank 0 is full fine-tuning"
    spec = LoraSpec(rank=8, alpha=16.0, targets=("attn", "mlp"))
    assert lora_parameter_count(shapes, spec) == 8 * (768 + 768) + 8 * (3072 + 768)
    assert lora_parameter_count(shapes, LoraSpec(rank=8, targets=("attn",))) < lora_parameter_count(shapes, spec)
    assert math.isclose(spec.scaling, 2.0) and LoraSpec(rank=0).scaling == 0.0
    base = 10_000_000
    full = lora_memory_plan(base, 0)
    toggled = lora_memory_plan(base, 100_000)
    assert full["adapter_toggle_bytes"] == full["full_finetune_bytes"], "rank 0 saves nothing"
    assert toggled["saved_bytes"] > 0 and 0.6 < toggled["saved_fraction"] < 0.8
    assert toggled["trainable_parameters"] == 100_000
    try:
        lora_memory_plan(-1, 0)
    except ImprovementError as exc:
        assert exc.reason == "weights_invalid"
    else:
        raise AssertionError("a negative parameter count was accepted")


def check_adapter_toggle() -> None:
    backend = _FakeImprovementBackend()
    with adapters_disabled(backend) as reference:
        assert reference.adapters is False, "the reference policy is the base weights"
    assert backend.adapters is True and backend.adapter_states == [False, True]
    try:
        with adapters_disabled(backend):
            raise RuntimeError("a training step failed")
    except RuntimeError:
        pass
    assert backend.adapters is True, "the adapters must come back even when the body raises"
    try:
        with adapters_disabled(object()):
            pass
    except ImprovementError as exc:
        assert exc.reason == "backend_incomplete" and "set_adapters" in str(exc)
    else:
        raise AssertionError("a backend with no toggle was accepted")


def check_best_of_n() -> None:
    sequences = [f"seq{index}" for index in range(8)]
    rewards = [1.0, 9.0, 2.0, 3.0, 8.0, 0.5, 4.0, 1.5]
    logliks = [-250.0, -280.0, -249.0, -248.0, -246.0, -300.0, -247.0, -251.0]
    plain = best_of_n(sequences, rewards, logliks, best_of=1)
    assert plain["sequences"] == sequences, "N = 1 changes nothing"
    picked = best_of_n(sequences, rewards, logliks, best_of=4)
    assert picked["indices"] == [1, 4], "without mu the highest reward in each slot wins"
    assert picked["selected_reward_median"] > picked["candidate_reward_median"]
    natural = best_of_n(sequences, rewards, logliks, best_of=4, mu=0.5)
    assert natural["indices"] == [3, 4], "mu trades reward for naturalness in the first slot"
    assert natural["selected_loglik_median"] >= picked["selected_loglik_median"]
    for bad in ({"best_of": 3}, {"best_of": 0}):
        try:
            best_of_n(sequences, rewards, logliks, **bad)
        except ImprovementError as exc:
            assert exc.reason == "no_samples"
        else:
            raise AssertionError(f"best_of_n({bad}) was accepted")


def check_particles() -> None:
    assert math.isclose(effective_sample_size([1, 1, 1, 1]), 4.0)
    assert effective_sample_size([1, 0, 0, 0]) == 1.0
    assert 1 < effective_sample_size([5, 1, 1, 1]) < 4
    weights = softmax_weights([1000.0, 1001.0])
    assert math.isclose(sum(weights), 1.0) and weights[1] > weights[0], "softmax must not overflow"
    assert softmax_weights([1.0, 2.0], 0.01)[1] > 0.99, "a low temperature sharpens the weights"
    picked = systematic_resample([0.7, 0.2, 0.1], 0.5)
    assert len(picked) == 3 and picked.count(0) >= 2, "the heavy particle must be copied"
    assert systematic_resample([0.7, 0.2, 0.1], 0.5) == picked, "resampling is deterministic given the draw"
    assert systematic_resample([1, 1, 1, 1], 0.5) == [0, 1, 2, 3], "equal weights keep every particle"
    assert smc_checkpoints(16, 0) == [] and len(smc_checkpoints(16, 3)) == 3
    for weights, draw in (([0, 0], 0.5), ([1, 1], 1.0), ([-1, 2], 0.5)):
        try:
            systematic_resample(weights, draw)
        except ImprovementError as exc:
            assert exc.reason == "no_samples"
        else:
            raise AssertionError(f"systematic_resample({weights}, {draw}) was accepted")


def check_polish() -> None:
    confidences = [0.9, 0.1, 0.8, 0.2, 0.95]
    assert lowest_confidence_positions(confidences, 0.0) == [], "polish off touches nothing"
    assert lowest_confidence_positions(confidences, 0.4) == [1, 3], "the least confident positions go first"
    assert len(lowest_confidence_positions(confidences, 0.6)) == 3
    assert apply_polish("ACGTA", {1: "G", 3: "C"}) == "AGGCA"
    assert apply_polish("ACGTA", {}) == "ACGTA"
    for replacements in ({9: "A"}, {0: "X"}):
        try:
            apply_polish("ACGTA", replacements)
        except ImprovementError as exc:
            assert exc.reason == "weights_invalid"
        else:
            raise AssertionError(f"apply_polish with {replacements} was accepted")
    try:
        lowest_confidence_positions(confidences, 1.0)
    except ImprovementError as exc:
        assert exc.reason == "weights_invalid"
    else:
        raise AssertionError("a polish fraction of 1 was accepted")


def check_frontier_and_gates() -> None:
    points = [{"x": 1.0, "y": 1.0}, {"x": 2.0, "y": 0.5}, {"x": 0.5, "y": 0.5}]
    front = pareto_front(points, "x", "y")
    assert {(row["x"], row["y"]) for row in front} == {(1.0, 1.0), (2.0, 0.5)}
    assert front[0]["x"] < front[1]["x"], "the front is ordered along x"
    better = [{"x": 1.2, "y": 1.1}, {"x": 2.2, "y": 0.6}]
    assert curve_dominates(better, points, "x", "y")["dominates"]
    assert not curve_dominates(points, better, "x", "y")["dominates"]
    assert not curve_dominates([{"x": 3.0, "y": 0.1}], points, "x", "y")["dominates"], "one high point is not a curve"
    assert not curve_dominates(points, points, "x", "y")["dominates"], "a tie is not an improvement"
    baseline_gates = gate_status(IMP_BASELINE_DNA)
    assert baseline_gates["guardrails_intact"] and baseline_gates["gate_1_off_the_dominated_point"]
    assert not baseline_gates["gate_2_matches_the_reference"], "the baseline is the dominated point, not a match"
    matched = dict(IMP_BASELINE_DNA)
    matched.update(SDPO_PAPER_DNA)
    assert gate_status(matched)["gate_2_matches_the_reference"]
    assert not gate_status(matched)["gate_3_beats_the_reference"], "equal is not better"
    beaten = {name: value + abs(value) * 0.01 for name, value in matched.items()}
    beaten["app_log_lik_median"] = -240.0
    assert gate_status(beaten)["gate_3_beats_the_reference"]
    broken = dict(beaten)
    broken["kmer3_corr"] = 0.5
    assert not gate_status(broken)["gate_1_off_the_dominated_point"], "a broken guardrail fails every gate"
    try:
        gate_status({"pred_activity_median": 6.0})
    except ImprovementError as exc:
        assert exc.reason == "reward_invalid"
    else:
        raise AssertionError("an incomplete result was gated")


# ---------------------------------------------------------------- Tier-0 diagnostics


def check_diagnostics() -> None:
    frequencies = kmer_frequencies(["ACGT" * 10], 3)
    assert len(frequencies) == 64 and math.isclose(sum(frequencies.values()), 1.0)
    assert frequencies["ACG"] > 0 and frequencies["AAA"] == 0.0
    assert math.isclose(pearson([1, 2, 3], [2, 4, 6]), 1.0)
    assert math.isclose(pearson([1, 2, 3], [6, 4, 2]), -1.0)
    assert pearson([1, 1, 1], [1, 2, 3]) is None, "a constant series has no correlation"
    natural = ["ACGT" * 50, "ACGTAC" * 33 + "AC"]
    assert kmer_correlation(["ACGT" * 50], natural) > 0.5
    assert duplicate_rate(["a", "a", "b", "c"]) == 0.25 and duplicate_rate(["a", "b"]) == 0.0
    assert identity("ACGT", "ACGA") == 0.75
    assert max_pairwise_identity(["AAAA", "AAAT", "CCCC"]) == 0.75
    draws = [random.Random(seed) for seed in range(5)]
    varied = kmer_entropy(["".join(rng.choice(IMP_BASES) for _ in range(400)) for rng in draws])
    collapsed = kmer_entropy(["ACGTAC" * 60] * 5)
    assert varied > collapsed, f"a collapsed set must lose entropy: {varied:.2f} against {collapsed:.2f}"
    counts = motif_copies(["AAAA", "AAAAA", "CGCG"], "AA")
    assert (counts["max"], counts["median"]) == (4, 3), "overlapping copies count"
    assert top_fraction_overlap([5, 4, 3, 2, 1] * 2, [5, 4, 3, 2, 1] * 2, 0.5) == 1.0
    assert top_fraction_overlap([1, 2, 3, 4], [4, 3, 2, 1], 0.5) == 0.0
    agreement = oracle_agreement([1, 2, 3, 4], [1, 2, 3, 4])
    assert math.isclose(agreement["pearson"], 1.0) and agreement["count"] == 4
    report = diagnostics_report(["ACGT" * 50, "ACGT" * 50, "TGCA" * 50], natural=natural,
                                finetuning_scores=[1.0, 2.0, 3.0], evaluation_scores=[1.0, 2.5, 2.0],
                                logliks=[-250.0, -255.0, -260.0], motif="ACGT")
    assert report["duplicate_rate"] > 0 and report["oracle_agreement"]["pearson"] is not None
    assert report["motif"]["mean"] > 0 and "reward against ELBO" in format_diagnostics(report)


# ---------------------------------------------------------------- the round, end to end


def check_round_defaults_are_the_baseline() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        config = _imp_config(workspace)
        backend = _FakeImprovementBackend(steps=IMP_CHECK_STEPS)
        mark = len(RUN_MANIFEST)
        report = run_improvement_rounds(config, backend, variant="R0")
        del RUN_MANIFEST[mark:]
        assert report["status"] == "pass" and len(report["rounds"]) == 1, "the default is one offline pass"
        round_zero = report["rounds"][0]
        assert round_zero["beta_before"] == round_zero["beta_after"] == config.settings.training.beta
        assert round_zero["branched"] is False and round_zero["optimizer_steps"] == config.settings.training.optimizer_steps
        assert report["metrics"]["sampling_saving"] == 0.0, "nothing is saved when nothing branches"
        assert all(item["weights"] is None for batch in backend.train_batches for item in batch)
        assert report["report_path"].is_file() and report["rounds_path"].is_file()
        stored = json.loads(report["report_path"].read_text(encoding="utf-8"))
        assert stored["variant"] == "R0" and stored["status"] == "pass"
        text = report["report_path"].read_text(encoding="utf-8")
        for marker in LEGACY_PATH_MARKERS:
            assert marker not in text, f"the report holds '{marker}'"
        record = improvement_tracking_record(report)
        assert record["run_status"] == "FINISHED" and record["tags"]["variant"] == "R0"
        assert record["params"]["total_steps"] == config.settings.training.optimizer_steps
        assert [step for step, _ in record["metric_series"]["beta_after"]] == [0]


def check_round_branches_and_saves() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        config = _imp_config(
            workspace,
            preference={"branch_schedule": "uniform", "step_weight_gamma": 1.0, "min_gap_quantile": 0.25},
            training={"beta_control": "target", "loglik_target": -246.0, "rounds": 2},
        )
        backend = _FakeImprovementBackend(steps=IMP_CHECK_STEPS)
        controller = make_beta_controller(config)
        mark = len(RUN_MANIFEST)
        report = run_improvement_rounds(config, backend, controller=controller, variant="R5")
        del RUN_MANIFEST[mark:]
        assert len(report["rounds"]) == 2 and all(item["branched"] for item in report["rounds"])
        assert report["metrics"]["chains_spent"] < report["metrics"]["chains_if_independent"]
        assert 0 < report["metrics"]["sampling_saving"] < 0.5, "a branched pair saves, but never half"
        first, second = report["rounds"]
        assert first["beta_after"] > first["beta_before"], "the fake drifts below target, so beta must rise"
        assert second["beta_after"] > first["beta_after"], "and keep rising while it stays below"
        assert first["pairs_kept"] <= first["pairs_formed"], "the gap filter may only remove pairs"
        weights = [item["weights"] for batch in backend.train_batches for item in batch]
        assert weights and all(math.isclose(sum(series), 1.0, rel_tol=1e-9) for series in weights)
        assert any(series[-1] > series[0] for series in weights), "gamma must tilt the weights"
        assert improvement_tracking_record(report)["tags"]["branched"] == "true"


def check_round_resumes() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        config = _imp_config(workspace, training={"rounds": 3, "beta_control": "target", "loglik_target": -246.0})
        mark = len(RUN_MANIFEST)
        partial = _FakeImprovementBackend(steps=IMP_CHECK_STEPS, fail_on_round=1)
        try:
            run_improvement_rounds(config, partial, controller=make_beta_controller(config), variant="R6")
        except ImprovementError as exc:
            assert exc.reason == "round_failed"
        else:
            raise AssertionError("the fake backend did not stop the run")
        stopped = json.loads((config.path("outputs") / RUN_MANIFEST[-1]["run_key"] / IMP_ROUNDS_FILE_NAME).read_text(encoding="utf-8"))
        assert len(stopped["rounds"]) == 1, "a failed run keeps the rounds it finished"
        resumed = run_improvement_rounds(
            config, _FakeImprovementBackend(steps=IMP_CHECK_STEPS), controller=make_beta_controller(config),
            variant="R6", resume=stopped["rounds"],
        )
        del RUN_MANIFEST[mark:]
        assert len(resumed["rounds"]) == 3 and resumed["resumed_from_round"] == 1
        assert [item["round"] for item in resumed["rounds"]] == [0, 1, 2]
        assert resumed["rounds"][1]["beta_before"] == stopped["rounds"][0]["beta_after"], "beta carries across the resume"
        try:
            run_improvement_rounds(config, _FakeImprovementBackend(), variant="R6", resume=resumed["rounds"], write=False)
        except ImprovementError as exc:
            assert exc.reason == "resume_mismatch"
        else:
            raise AssertionError("a finished run was resumed")


def check_round_failures_are_named() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        config = _imp_config(workspace)
        try:
            run_improvement_rounds(config, object(), variant="R0", write=False)
        except ImprovementError as exc:
            assert exc.reason == "backend_incomplete" and "train_on_pairs" in str(exc)
        else:
            raise AssertionError("an empty backend was accepted")
        branched = _imp_config(workspace, preference={"branch_schedule": "uniform"})
        partial = _FakeImprovementBackend()
        partial.sample_prefix = None
        try:
            run_improvement_rounds(branched, partial, variant="R5", write=False)
        except ImprovementError as exc:
            assert exc.reason == "backend_incomplete" and "sample_prefix" in str(exc)
        else:
            raise AssertionError("branching was accepted without a prefix sampler")
        flat = _FakeImprovementBackend(steps=IMP_CHECK_STEPS, flat_scores=True)
        mark = len(RUN_MANIFEST)
        try:
            run_improvement_rounds(_imp_config(workspace), flat, variant="R0")
        except ImprovementError as exc:
            assert exc.reason == "no_pairs", f"an all-equal batch gave {exc.reason}"
        else:
            raise AssertionError("a batch with no preference signal produced pairs")
        finally:
            del RUN_MANIFEST[mark:]
        failed = json.loads((config.path("outputs") / RUN_MANIFEST[-1]["run_key"] / IMP_FILE_NAME).read_text(encoding="utf-8")) if False else None


def check_improvement_settings() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        settings = _imp_config(workspace).settings
        assert settings.reward.augmentations == 1 and settings.reward.pessimism_lambda == 0.0
        assert settings.preference.branch_schedule == "off" and settings.preference.step_weight_gamma == 0.0
        assert settings.training.beta_control == "off" and settings.training.lora_rank == 0
        assert settings.inference.best_of_n == 1 and settings.inference.polish_steps == 0
        assert tuple(settings.training.beta_bounds) == (0.05, 5.0)
        assert tuple(settings.training.lora_targets) == ("attn", "mlp")
        cases = [
            (OverrideDomainError, "reward.pessimism_lambda", {"reward": {"pessimism_lambda": -1}}),
            (OverrideDomainError, "reward.augmentations", {"reward": {"augmentations": 0}}),
            (OverrideDomainError, "reward.cap_quantile", {"reward": {"cap_quantile": 1.5}}),
            (OverrideDomainError, "preference.labeling", {"preference": {"labeling": "nope"}}),
            (OverrideDomainError, "preference.min_gap_quantile", {"preference": {"min_gap_quantile": 1.0}}),
            (OverrideDomainError, "preference.branch_schedule", {"preference": {"branch_schedule": "sometimes"}}),
            (OverrideDomainError, "preference.branches_per_prefix", {"preference": {"branches_per_prefix": 1}}),
            (OverrideDomainError, "training.beta_bounds", {"training": {"beta_bounds": [1.0]}}),
            (OverrideDomainError, "training.beta_bounds", {"training": {"beta_bounds": [2.0, 1.0]}}),
            (OverrideTypeError, "training.beta_bounds", {"training": {"beta_bounds": ["a", "b"]}}),
            (OverrideDomainError, "training.control_max_factor", {"training": {"control_max_factor": 1.0}}),
            (OverrideDomainError, "training.lora_rank", {"training": {"lora_rank": -1}}),
            (OverrideDomainError, "training.lora_targets", {"training": {"lora_targets": ["nope"]}}),
            (OverrideTypeError, "training.lora_targets", {"training": {"lora_targets": [1]}}),
            (OverrideDomainError, "inference.polish_fraction", {"inference": {"polish_fraction": 1.0}}),
            (OverrideDomainError, "inference.temperatures", {"inference": {"temperatures": [0.0]}}),
        ]
        for error_type, key, overrides in cases:
            expect_error(error_type, key, base_path=workspace, overrides=overrides, environ={})
        tuned = resolve_config(base_path=workspace, overrides={"training": {"beta_bounds": [0.1, 2.0]}}, environ={})
        assert tuned.settings.training.beta_bounds == (0.1, 2.0)
        assert tuned.effective_dict()["training"]["beta_bounds"] == [0.1, 2.0], "a snapshot stays JSON-pure"


def check_variant_table() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        config = _imp_config(workspace)
        assert set(IMPROVEMENT_VARIANTS) == set(IMPROVEMENT_VARIANT_NOTES), "every run in the table needs a note"
        plain = variant_config(config, "R0")
        assert plain.effective_dict()["reward"] == resolve_config(base_path=workspace, environ={}).effective_dict()["reward"]
        assert plain.settings.preference.branch_schedule == "off", "R0 must be the recipe as it stands"
        assert plain.settings.seed == config.seed and plain.base_path == config.base_path
        for name in IMPROVEMENT_VARIANTS:
            resolved = variant_config(config, name)
            assert resolved.experiment_name == config.experiment_name, f"{name} lost the experiment name"
            assert plan_rounds(resolved.settings).rounds >= 1
            if name >= "R2":
                assert resolved.settings.training.beta_control == "target", f"{name} should control beta"
                assert make_beta_controller(resolved) is not None
        assert variant_config(config, "R5").settings.preference.branch_schedule == "uniform"
        assert variant_config(config, "R6").settings.training.rounds == 3
        assert variant_config(config, "R3").settings.reward.pessimism_lambda == 1.0
        assert variant_overrides("R0") is not IMPROVEMENT_VARIANTS["R0"], "the table must not be edited in place"
        tuned = variant_config(config, "R5", sampling={"diffusion_steps": 8})
        assert tuned.settings.sampling.diffusion_steps == 8
        try:
            variant_config(config, "R99")
        except ImprovementError as exc:
            assert exc.reason == "round_failed" and "R99" in str(exc)
        else:
            raise AssertionError("an unknown variant was accepted")
        assert "branched" in variant_table() and "R7" in variant_table()


def check_natural_reference_reads_the_dataset() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        config = _imp_config(workspace)
        rel_path, path = _training_file(config)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [("ACGT" * 50, 9.5), ("TTTT" * 50, 0.5), ("GGCC" * 50, 7.5), ("AATT" * 50, 2.5)]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["seq", "hepg2", "k562", "sknsh"])
            for sequence, value in rows:
                writer.writerow([sequence, value, 0.0, 0.0])
        assert [value for _seq, value in stream_training_rows(config)] == [9.5, 0.5, 7.5, 2.5]
        assert natural_reference(config, 2) == ["ACGT" * 50, "GGCC" * 50], "the reference is the top of the file"
        assert natural_activity_cap(config, 1.0) == 9.5 and natural_activity_cap(config, 0.5) == 2.5
        assert natural_activity_cap(config) is None, "no cap_quantile means no cap"
        capped = _imp_config(workspace, reward={"cap_quantile": 0.75})
        assert natural_activity_cap(capped) == 7.5
        path.unlink()
        try:
            natural_reference(config, 2)
        except AssetError as exc:
            assert exc.reason == "missing"
        else:
            raise AssertionError("a missing training file was accepted")


def check_python39_safe_improvement_cells() -> None:
    try:
        sources = [inspect.getsource(item) for item in _imp_objects()]
    except (OSError, TypeError, IndexError) as exc:
        raise CheckSkipped(CHECK_NOT_RUN, f"notebook source is unavailable here: {exc}") from exc
    offenders = [line for source in sources for line in unguarded_union_annotations(textwrap.dedent(source))]
    assert not offenders, f"unguarded X | Y annotations at relative lines {offenders}"


def check_no_tracking_in_improvement_core() -> None:
    try:
        sources = {item.__name__: inspect.getsource(item) for item in _imp_objects()}
    except (OSError, TypeError, IndexError) as exc:
        raise CheckSkipped(CHECK_NOT_RUN, f"notebook source is unavailable here: {exc}") from exc
    offenders = [name for name, source in sources.items() if source_mentions(source, "mlflow")]
    assert not offenders, f"tracking-store references in {offenders}"


def run_improvement_checks() -> None:
    """Run the B13-B18 checks and print their rows."""
    run_check("B13-AC1", "activity-preserving views", "reverse complement and shifts round-trip; bad counts named",
              "reward views", "BL-012, BL-021", check_reward_views)
    run_check("B13-AC2", "pessimism removes an artefact", "a one-view artefact loses more than a real motif",
              "reward", "BL-021", check_pessimism_removes_artefacts)
    run_check("B13-AC3", "satisficing reward", "the cap bends without reordering; bad caps named",
              "reward", "BL-021", check_reward_cap)
    run_check("B13-AC4", "labelling and pairs", "ranks share ties; folding maximises gaps; the middle is dropped",
              "preference pairs", "BL-021", check_labelling_and_pairs)
    run_check("B14-AC1", "branch points", "interior, ordered, inside each band; bad schedules named",
              "branch plan", "BL-021", check_branch_points)
    run_check("B14-AC2", "branch cost", "a mid-chain branch costs 1.5 chains against 2, a 25% saving",
              "cost model", "BL-010", check_branch_cost)
    run_check("B14-AC3", "step weights", "gamma 0 is uniform; commit and mask bases tilt opposite ways",
              "step weights", "BL-021", check_step_weights)
    run_check("B14-AC4", "stepwise preference loss", "an even pair costs log 2; beta and weights move it; stable at large logits",
              "loss", "BL-021", check_stepwise_loss)
    run_check("B15-AC1", "beta controller", "below target raises beta, clamped by factor and bounds",
              "beta series", "BL-021", check_beta_controller)
    run_check("B15-AC2", "controller from configuration", "off by default; a target is required when on",
              "configuration", "BL-021", check_controller_from_config)
    run_check("B15-AC3", "round plan", "one round of the full budget by default; a mismatch is reported",
              "round plan", "BL-010", check_round_plan)
    run_check("B16-AC1", "LoRA plan", "rank 0 saves nothing; adapters cut the copy and the optimizer state",
              "memory plan", "BL-010", check_lora_plan)
    run_check("B16-AC2", "adapter-toggle reference", "the reference is the base weights; adapters return after an error",
              "reference policy", "BL-021", check_adapter_toggle)
    run_check("B16-AC3", "best-of-N", "N = 1 changes nothing; mu trades reward for naturalness",
              "selection", "BL-022", check_best_of_n)
    run_check("B16-AC4", "particles", "effective sample size, overflow-safe weights, deterministic resampling",
              "resampling", "BL-022", check_particles)
    run_check("B16-AC5", "remasking polish", "the least confident positions, capped; bad writes named",
              "polish", "BL-022", check_polish)
    run_check("B16-AC6", "frontier and gates", "a curve must dominate; the guardrails gate every result",
              "frontier", "BL-037", check_frontier_and_gates)
    run_check("B17-AC1", "Tier-0 diagnostics", "k-mer, duplicate, entropy, motif and oracle-agreement readings",
              "diagnostics.json", "BL-021", check_diagnostics)
    run_check("B18-AC1", "defaults reproduce the baseline", "one unbranched round, beta fixed, nothing saved",
              "improvement.json", "BL-037", check_round_defaults_are_the_baseline)
    run_check("B18-AC2", "branched rounds with control", "pairs branch, chains are saved, beta tracks the target",
              "improvement.json", "BL-037", check_round_branches_and_saves)
    run_check("B18-AC3", "a round resumes", "a failed run keeps its rounds and continues with the same beta",
              "rounds.json", "BL-014", check_round_resumes)
    run_check("B18-AC4", "failures are named", "an incomplete backend, a missing brancher and an empty batch each named",
              "error", "BL-034", check_round_failures_are_named)
    run_check("B18-AC5", "improvement settings", "defaults are the baseline; every invalid override names its key",
              "configuration", "BL-001", check_improvement_settings)
    run_check("B18-AC6", "the run table", "R0 is the current recipe; every row resolves and keeps the seed and experiment",
              "variant table", "BL-037", check_variant_table)
    run_check("B18-AC7", "natural activity from the dataset", "the cap and the reference set are read from the verified file",
              "gosai_all.csv", "BL-006", check_natural_reference_reads_the_dataset)
    run_check("B18-BL003", "Python 3.9-safe annotations", "no unguarded X | Y annotation in the improvement cells",
              "source scan", "BL-003", check_python39_safe_improvement_cells)
    run_check("B18-NOMLFLOW", "no tracking-store call in the core", "the proposal code hands records to BL-012, it does not log",
              "source scan", "BL-012", check_no_tracking_in_improvement_core)
    for row in VERIFICATION_TABLE[-27:]:
        suffix = f" -> {row['detail']}" if row["detail"] else ""
        print(f"{row['criterion']:<14} {row['status']:<8} {row['check']}{suffix}")
