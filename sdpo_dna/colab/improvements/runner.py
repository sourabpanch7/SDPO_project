"""BL-018 improvement rounds and their tracking record (notebook cell 33).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import math
import statistics
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, Optional

from ..config import _atomic_write_json, MAX_SEED, new_run_key, ResolvedConfig, sanitize_value, SnapshotError
from ..data_assets import DATA_MANIFEST, parse_manifest
from ..verification import RUN_MANIFEST
from .objective import BetaController, branch_cost_chains, branch_points, plan_rounds, RoundPlan, step_weights
from .reward import (
    _finite, fold_pairs, gap_threshold, IMP_FAMILY, IMP_FILE_NAME, IMP_ROUNDS_FILE_NAME, IMP_SCHEMA_VERSION,
    IMP_STAGE, ImprovementError, require_backend, RewardShaper,
)


IMP_METHOD = "sdpo"
IMP_CONTROL_METRIC = "app_log_lik_median"


def _chunk(items: Any, parts: int) -> list:
    """Spread items over `parts` batches as evenly as possible; every batch holds at least one."""
    items = list(items)
    if not items:
        return []
    size = max(1, math.ceil(len(items) / parts))
    return [items[start : start + size] for start in range(0, len(items), size)]


def _round_seed(seed: int, index: int) -> int:
    return (seed + 7919 * (index + 1)) % (MAX_SEED + 1)


def collect_branched_pairs(
    backend: Any, *, shaper: RewardShaper, config: "ResolvedConfig", steps: int, length: int, count: int, seed: int
) -> dict:
    """B2: one shared prefix, several continuations, and a pair whose gap is caused by the steps after it."""
    preference = config.settings.preference
    continuations = preference.branches_per_prefix
    prefixes = max(1, count // continuations)
    points = branch_points(steps, preference.branch_schedule, min(8, prefixes))
    sequences: list = []
    committed: list = []
    groups: list = []
    costs: list = []
    for index in range(prefixes):
        branch_at = points[index % len(points)]
        state = backend.sample_prefix(num_steps=branch_at, seed=_round_seed(seed, index))
        group = []
        for leaf in range(continuations):
            tail = backend.sample_from(state, num_steps=steps - branch_at, seed=_round_seed(seed, index * 97 + leaf + 1))
            group.append(len(sequences))
            sequences.append(tail["sequence"])
            committed.append(list(tail["committed"]))
        groups.append({"branch_at": branch_at, "members": group})
        costs.append(branch_cost_chains(branch_at, steps, continuations)["branched_chains"])
    rewards = shaper.score(sequences, backend.score)
    pairs: list = []
    for group in groups:
        members = group["members"]
        local = fold_pairs([rewards[index] for index in members], labeling=preference.labeling)
        for pair in local:
            win, lose = members[pair.win], members[pair.lose]
            pairs.append(
                {
                    "win": sequences[win],
                    "lose": sequences[lose],
                    "gap": pair.gap,
                    "branch_at": group["branch_at"],
                    "weights": step_weights(committed[win], length, preference.step_weight_gamma, preference.step_weight_basis),
                }
            )
    return {
        "sequences": sequences,
        "rewards": rewards,
        "pairs": pairs,
        "branched": True,
        "chains_spent": sum(costs),
        "chains_if_independent": float(len(groups) * continuations),
    }


def collect_folded_pairs(
    backend: Any, *, shaper: RewardShaper, config: "ResolvedConfig", steps: int, count: int, seed: int
) -> dict:
    """The road before B2: independent samples, folded into pairs on reward alone."""
    sequences = list(backend.sample(num_steps=steps, batch=count, seed=seed))
    rewards = shaper.score(sequences, backend.score)
    pairs = [
        {"win": sequences[pair.win], "lose": sequences[pair.lose], "gap": pair.gap, "branch_at": None, "weights": None}
        for pair in fold_pairs(rewards, labeling=config.settings.preference.labeling)
    ]
    return {
        "sequences": sequences,
        "rewards": rewards,
        "pairs": pairs,
        "branched": False,
        "chains_spent": float(len(sequences)),
        "chains_if_independent": float(len(sequences)),
    }


def run_improvement_rounds(
    config: "ResolvedConfig",
    backend: Any,
    *,
    cap: Optional[float] = None,
    plan: Optional[RoundPlan] = None,
    controller: Optional[BetaController] = None,
    logger: Optional[Callable] = None,
    variant: str = "R0",
    resume: Optional[Any] = None,
    write: bool = True,
    clock: Callable = time.perf_counter,
) -> dict:
    """Run B3's rounds end to end: sample, label, update, control, checkpoint. A round is the unit of loss.

    Every proposal is switched on through the configuration, and the defaults reproduce the single
    offline pass the reproduction ran, so R0 is this function with nothing turned on.
    """
    wanted = ("sample_prefix", "sample_from") if config.settings.preference.branch_schedule != "off" else ()
    require_backend(backend, wanted)
    plan = plan or plan_rounds(config.settings)
    shaper = RewardShaper.from_config(config, cap)
    steps = config.settings.sampling.diffusion_steps
    length = parse_manifest(DATA_MANIFEST).sequence_length
    seed = config.stage_seeds[IMP_STAGE]
    beta = config.settings.training.beta if controller is None else controller.beta

    run_key = new_run_key(IMP_STAGE, IMP_METHOD, seed)
    run_dir = config.snapshot_path(run_key).parent
    if write:
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            raise SnapshotError(f"could not create run directory for '{run_key}': {exc}") from exc
    entry = {"run_key": run_key, "kind": IMP_STAGE, "status": "started"}
    RUN_MANIFEST.append(entry)

    rounds: list = list(resume or [])
    if rounds:
        if len(rounds) >= plan.rounds:
            raise ImprovementError("resume_mismatch", f"the resumed run already holds {len(rounds)} of {plan.rounds} rounds")
        beta = rounds[-1]["beta_after"]
        if controller is not None:
            controller.beta = beta
    report = {
        "schema_version": IMP_SCHEMA_VERSION,
        "stage": IMP_STAGE,
        "family": IMP_FAMILY,
        "method": IMP_METHOD,
        "variant": variant,
        "run_key": run_key,
        "run_name": f"{IMP_STAGE}-{variant}-seed{seed}",
        "seed": seed,
        "status": "started",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "resumed_from_round": len(rounds) or None,
        "plan": {
            "rounds": plan.rounds,
            "steps_per_round": plan.steps_per_round,
            "samples_per_round": plan.samples_per_round,
            "total_steps": plan.total_steps,
            "requested_steps": plan.requested_steps,
            "matches_budget": plan.matches_budget,
        },
        "reward": {"augmentations": shaper.augmentations, "pessimism_lambda": shaper.pessimism_lambda, "cap": shaper.cap},
        "beta_control": config.settings.training.beta_control,
        "rounds": rounds,
        "failure": None,
    }
    report_path = run_dir / IMP_FILE_NAME
    rounds_path = run_dir / IMP_ROUNDS_FILE_NAME

    def store() -> None:
        if write:
            _atomic_write_json(rounds_path, sanitize_value({"run_key": run_key, "rounds": report["rounds"]}))
            _atomic_write_json(report_path, sanitize_value(report))

    try:
        for index in range(len(rounds), plan.rounds):
            started = clock()
            backend.seed(_round_seed(seed, index))
            if config.settings.preference.branch_schedule == "off":
                harvest = collect_folded_pairs(
                    backend, shaper=shaper, config=config, steps=steps, count=plan.samples_per_round, seed=_round_seed(seed, index)
                )
            else:
                harvest = collect_branched_pairs(
                    backend,
                    shaper=shaper,
                    config=config,
                    steps=steps,
                    length=length,
                    count=plan.samples_per_round,
                    seed=_round_seed(seed, index),
                )
            threshold = gap_threshold([item["gap"] for item in harvest["pairs"]], config.settings.preference.min_gap_quantile)
            pairs = [item for item in harvest["pairs"] if item["gap"] > 0 and item["gap"] >= threshold]
            if not pairs:
                raise ImprovementError("no_pairs", f"round {index} produced no pair above the minimum gap")
            losses = []
            for batch in _chunk(pairs, plan.steps_per_round):
                outcome = backend.train_on_pairs(batch, beta=beta)
                losses.append(_finite(dict(outcome)["loss"], "round_failed", "a training loss"))
            control_sequences = list(backend.sample(num_steps=steps, batch=config.settings.training.control_samples, seed=_round_seed(seed, 1000 + index)))
            loglik = statistics.median([_finite(value, "loglik_invalid", "a log-likelihood") for value in backend.approx_loglik(control_sequences)])
            beta_before = beta
            if controller is not None and (index + 1) % config.settings.training.control_interval == 0:
                beta = controller.observe(loglik)
            report["rounds"].append(
                {
                    "round": index,
                    "seconds": round(clock() - started, 3),
                    "samples": len(harvest["sequences"]),
                    "pairs_formed": len(harvest["pairs"]),
                    "pairs_kept": len(pairs),
                    "optimizer_steps": len(losses),
                    "loss_mean": statistics.fmean(losses),
                    "reward_mean": statistics.fmean(harvest["rewards"]),
                    "reward_median": statistics.median(harvest["rewards"]),
                    "gap_median": statistics.median([item["gap"] for item in pairs]),
                    "app_log_lik_median": loglik,
                    "beta_before": beta_before,
                    "beta_after": beta,
                    "branched": harvest["branched"],
                    "chains_spent": harvest["chains_spent"],
                    "chains_if_independent": harvest["chains_if_independent"],
                }
            )
            store()
    except Exception as exc:
        report["status"] = "failed"
        report["failure"] = {"type": type(exc).__name__, "message": str(exc)[:500]}
        entry["status"] = "failed"
        store()
        raise
    last = report["rounds"][-1]
    report["status"] = "pass"
    report["final_beta"] = last["beta_after"]
    report["metrics"] = {
        "final_app_log_lik_median": last["app_log_lik_median"],
        "final_reward_median": last["reward_median"],
        "final_loss_mean": last["loss_mean"],
        "optimizer_steps": sum(item["optimizer_steps"] for item in report["rounds"]),
        "chains_spent": sum(item["chains_spent"] for item in report["rounds"]),
        "chains_if_independent": sum(item["chains_if_independent"] for item in report["rounds"]),
    }
    report["metrics"]["sampling_saving"] = (
        1 - report["metrics"]["chains_spent"] / report["metrics"]["chains_if_independent"]
        if report["metrics"]["chains_if_independent"] else 0.0
    )
    entry["status"] = "completed"
    store()
    if logger is not None:
        logger(improvement_tracking_record(report), [report_path, rounds_path] if write else [])
    return {**report, "report_path": report_path, "rounds_path": rounds_path}


def improvement_tracking_record(report: Any) -> dict:
    """One MLflow run per variant: the knobs as parameters, the per-round curves as step series."""
    rounds = list(report["rounds"])
    tags = {
        "family": IMP_FAMILY,
        "method": IMP_METHOD,
        "stage": IMP_STAGE,
        "variant": report["variant"],
        "status": report["status"],
        "branched": str(bool(rounds and rounds[-1]["branched"])).lower(),
        "beta_control": report["beta_control"],
    }
    if report.get("failure"):
        tags["failed_type"] = report["failure"]["type"]
    params = {
        "seed": report["seed"],
        "rounds": report["plan"]["rounds"],
        "steps_per_round": report["plan"]["steps_per_round"],
        "samples_per_round": report["plan"]["samples_per_round"],
        "total_steps": report["plan"]["total_steps"],
        "matches_budget": report["plan"]["matches_budget"],
        "reward_augmentations": report["reward"]["augmentations"],
        "reward_pessimism_lambda": report["reward"]["pessimism_lambda"],
        "reward_cap": report["reward"]["cap"],
    }
    series = {
        name: [(item["round"], item[name]) for item in rounds]
        for name in ("loss_mean", "reward_median", "app_log_lik_median", "beta_after", "gap_median", "pairs_kept")
    }
    return {
        "run_name": report["run_name"],
        "tags": tags,
        "params": params,
        "metrics": dict(report.get("metrics") or {}),
        "metric_series": series if rounds else {},
        "context": {"resumed_from_round": report.get("resumed_from_round")},
        "run_status": "FAILED" if report["status"] != "pass" else "FINISHED",
    }


def format_improvement(report: Any) -> str:
    """One line per round: what it cost, what it learned, and where the controller moved beta."""
    lines = [f"{report['stage']} [{report['status']}] {report['run_name']} (variant {report['variant']}, seed {report['seed']})"]
    lines.append(f"  {'round':<6}{'pairs':>7}{'steps':>7}{'loss':>10}{'reward':>10}{'log-lik':>11}{'beta':>9}{'chains':>9}")
    for item in report["rounds"]:
        lines.append(
            f"  {item['round']:<6}{item['pairs_kept']:>7}{item['optimizer_steps']:>7}{item['loss_mean']:>10.4f}"
            f"{item['reward_median']:>10.3f}{item['app_log_lik_median']:>11.2f}{item['beta_after']:>9.3f}{item['chains_spent']:>9.1f}"
        )
    metrics = report.get("metrics") or {}
    if metrics.get("chains_if_independent"):
        lines.append(
            f"  sampling: {metrics['chains_spent']:.1f} chains against {metrics['chains_if_independent']:.1f} "
            f"for independent pairs ({metrics['sampling_saving'] * 100:.0f}% saved)"
        )
    if not report["plan"]["matches_budget"]:
        lines.append(
            f"  NOTE total steps {report['plan']['total_steps']} differ from the budgeted "
            f"{report['plan']['requested_steps']}: an ablation against R0 is not step-matched"
        )
    if report.get("failure"):
        lines.append(f"  FAIL {report['failure']['type']}: {report['failure']['message']}")
    return "\n".join(lines)
