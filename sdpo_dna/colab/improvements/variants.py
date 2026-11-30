"""Natural activity from the verified dataset, the R0-R7 run table and the upstream improvement backend (notebook cell 34).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import csv
import heapq
import json
from collections.abc import Iterator
from typing import Any, Optional

from ..config import resolve_config, ResolvedConfig
from ..data_assets import _asset_file, AssetError, DATA_MANIFEST, parse_manifest
from ..smoke import UpstreamBackend
from .reward import ImprovementError, nearest_rank_quantile


# ---------------------------------------------------------------- natural activity, read from the dataset

IMP_ACTIVITY_COLUMN = "hepg2"
IMP_NATURAL_COUNT = 2000


def _training_file(config: "ResolvedConfig") -> tuple:
    manifest = parse_manifest(DATA_MANIFEST)
    spec = next(item for item in manifest.assets if item.role == "train_data")
    return spec.rel_path, _asset_file(config.path("data_root"), spec.rel_path)


def stream_training_rows(config: "ResolvedConfig", column: str = IMP_ACTIVITY_COLUMN) -> Iterator[tuple]:
    """Yield (sequence, activity) from the verified training file, one row at a time.

    Streaming, because the file holds 735,156 rows and BL-008 measured the cost of holding it all.
    """
    rel_path, path = _training_file(config)
    if not path.is_file():
        raise AssetError("missing", rel_path, "the training file is absent; run the data_assets gate first")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or column not in reader.fieldnames:
            raise AssetError("schema", rel_path, f"column '{column}' is not in the training file")
        for row in reader:
            try:
                yield row["seq"], float(row[column])
            except (TypeError, ValueError):
                continue


def natural_activity_cap(config: "ResolvedConfig", quantile: Optional[float] = None, column: str = IMP_ACTIVITY_COLUMN) -> Optional[float]:
    """A3's ceiling: a high quantile of the activity the dataset actually contains."""
    quantile = config.settings.reward.cap_quantile if quantile is None else quantile
    if quantile is None:
        return None
    values = [value for _sequence, value in stream_training_rows(config, column)]
    return nearest_rank_quantile(values, quantile)


def natural_reference(config: "ResolvedConfig", count: int = IMP_NATURAL_COUNT, column: str = IMP_ACTIVITY_COLUMN) -> list:
    """The top-activity natural sequences: what the 3-mer metric and the Tier-0 panel compare against."""
    best: list = []
    for sequence, value in stream_training_rows(config, column):
        if len(best) < count:
            heapq.heappush(best, (value, sequence))
        elif value > best[0][0]:
            heapq.heapreplace(best, (value, sequence))
    return [sequence for _value, sequence in sorted(best, reverse=True)]


# ---------------------------------------------------------------- the run table from the experiment plan

IMPROVEMENT_VARIANTS = {
    "R0": {},
    "R1": {"training": {"lora_rank": 16}},
    "R2": {"training": {"lora_rank": 16, "beta_control": "target", "loglik_target": -246.0}},
    "R3": {
        "training": {"lora_rank": 16, "beta_control": "target", "loglik_target": -246.0},
        "reward": {"augmentations": 4, "pessimism_lambda": 1.0},
        "preference": {"labeling": "rank", "min_gap_quantile": 0.25},
    },
    "R4": {
        "training": {"lora_rank": 16, "beta_control": "target", "loglik_target": -246.0},
        "reward": {"cap_quantile": 0.99},
    },
    "R5": {
        "training": {"lora_rank": 16, "beta_control": "target", "loglik_target": -246.0},
        "reward": {"augmentations": 4, "pessimism_lambda": 1.0},
        "preference": {"labeling": "rank", "min_gap_quantile": 0.25, "branch_schedule": "uniform", "step_weight_gamma": 1.0},
    },
    "R6": {
        "training": {"lora_rank": 16, "beta_control": "target", "loglik_target": -246.0, "rounds": 3},
        "reward": {"augmentations": 4, "pessimism_lambda": 1.0},
        "preference": {"labeling": "rank", "min_gap_quantile": 0.25, "branch_schedule": "uniform", "step_weight_gamma": 1.0},
    },
    "R7": {
        "training": {"lora_rank": 16, "beta_control": "target", "loglik_target": -246.0, "rounds": 3},
        "reward": {"augmentations": 4, "pessimism_lambda": 1.0},
        "preference": {"labeling": "rank", "min_gap_quantile": 0.25, "branch_schedule": "uniform", "step_weight_gamma": 1.0},
        "inference": {"best_of_n": 4, "selection_mu": 0.02, "polish_steps": 8, "polish_fraction": 0.1},
    },
}
IMPROVEMENT_VARIANT_NOTES = {
    "R0": "the current recipe, re-run under the new logging; the baseline every other run is read against",
    "R1": "B4 only: LoRA with the adapter-toggle reference, to free VRAM without moving the metrics",
    "R2": "R1 plus B1: beta tracks the log-likelihood target",
    "R3": "R2 plus A1 and A2: pessimistic reward over four views, rank pairs, ambiguous middle dropped",
    "R4": "R2 plus A3: the reward capped at the 99th percentile of natural activity, an alternative to A1",
    "R5": "R3 plus B2: branch-point pairs with step weighting",
    "R6": "R5 plus B3: three on-policy rounds at matched total steps",
    "R7": "R6 plus C1 and C3 at evaluation only; report it beside its own base run, never instead of it",
}


def variant_overrides(variant: str) -> dict:
    if variant not in IMPROVEMENT_VARIANTS:
        raise ImprovementError("round_failed", f"unknown variant '{variant}'; the table holds {sorted(IMPROVEMENT_VARIANTS)}")
    return json.loads(json.dumps(IMPROVEMENT_VARIANTS[variant]))


def variant_config(config: "ResolvedConfig", variant: str, **extra: Any) -> "ResolvedConfig":
    """Rebuild the configuration with one row of the run table applied, keeping the root and the seed."""
    overrides = variant_overrides(variant)
    overrides.setdefault("seed", config.seed)
    overrides.setdefault("tracking", {})["experiment_name"] = config.settings.tracking.experiment_name
    for group, values in extra.items():
        merged = dict(overrides.get(group, {}))
        merged.update(values)
        overrides[group] = merged
    return resolve_config(base_path=config.base_path, sync_destination=config.sync_destination, overrides=overrides, environ={})


def variant_table() -> str:
    lines = [f"{'run':<5}{'what it adds':<78}{'branched':<10}{'rounds':<8}beta"]
    for name, note in IMPROVEMENT_VARIANT_NOTES.items():
        settings = IMPROVEMENT_VARIANTS[name]
        branched = settings.get("preference", {}).get("branch_schedule", "off")
        rounds = settings.get("training", {}).get("rounds", 1)
        control = settings.get("training", {}).get("beta_control", "off")
        lines.append(f"{name:<5}{note[:76]:<78}{branched:<10}{rounds:<8}{control}")
    return "\n".join(lines)

class UpstreamImprovementBackend:
    """The part of this interface that BL-009's `UpstreamBackend` already supports.

    Only `seed`, `sample` and `score` map onto the upstream surface as it stands. The rest need entry
    points BL-005 has not exposed yet, and they are deliberately absent rather than stubbed, so
    `require_backend` names exactly what is missing before a run starts:

      approx_loglik   an ELBO estimate for a batch, the same estimator the evaluation reports
      train_on_pairs  one optimizer step on weighted preference pairs
      sample_prefix   run part of the chain and hand back the partial state      (B2)
      sample_from     continue a partial state, reporting tokens committed per step (B2)
      step_logps      per-step log-probabilities, policy and reference            (B2)
      set_adapters    switch LoRA adapters off to read the reference policy       (B4)
      confidences     per-position confidence after sampling                      (C3)
      partial_value   a value estimate for a partial state                        (C2)

    Subclass this and add them once the clone exposes them; nothing else in the notebook changes.
    """

    def __init__(self, inner: Any, *, oracle_name: str = "oracle_ft") -> None:
        self.inner = inner
        self.oracle_name = oracle_name
        self._oracle: Any = None

    def seed(self, seed: int) -> None:
        self.inner.seed(seed)

    def sample(self, *, num_steps: int, batch: int, seed: int = 0) -> list:
        self.inner.seed(seed)
        return list(self.inner.detokenize(self.inner.sample(num_steps=num_steps, batch=batch)))

    def score(self, sequences: Any) -> list:
        """The fine-tuning oracle under no_grad. The evaluation oracle is never loaded here."""
        if self.oracle_name == "oracle_eval":
            raise ImprovementError("backend_incomplete", "the evaluation oracle is held out and must not score training")
        if self._oracle is None:
            self._oracle = self.inner.load_oracle(self.oracle_name)[0]
        values = self.inner.predict(self.oracle_name, self._oracle, list(sequences))
        return [float(row[0]) for row in values]


def build_improvement_backend(config: "ResolvedConfig") -> Any:
    """Wrap the BL-009 backend. It is incomplete on purpose until BL-004 and BL-005 land."""
    manifest = parse_manifest(DATA_MANIFEST)
    paths = {item.role: _asset_file(config.path("data_root"), item.rel_path) for item in manifest.assets}
    return UpstreamImprovementBackend(UpstreamBackend(config.path("clone"), paths))
