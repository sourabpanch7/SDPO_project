"""C-001 checks (notebook cell 5).

Extracted from the definition cells of sdpo_code_colab_execution.ipynb; the notebook imports this module.
"""

import functools
import json
import tempfile
from pathlib import Path

from ..config import (
    append_jsonl, build_snapshot, derive_seed, ENV_CONFIG_OVERRIDES, OverrideDomainError, OverrideTypeError,
    read_jsonl, resolve_config, UnknownOverrideError, UnsafePathError,
)
from ..verification import expect_error, run_check, VERIFICATION_TABLE


def check_config_defaults() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        config = resolve_config(base_path=workspace, environ={})
        assert config.seed == 0 and config.experiment_name == "sdpo_code"
        assert all(path.is_relative_to(config.base_path) for path in config.derived_paths().values())
        assert config.run_path("eval", "x.jsonl").is_relative_to(config.path("run_dir"))
        assert config.settings.sampler.steps == config.settings.sampler.max_new_tokens == 128
        assert config.settings.training.lora_target_modules == ("q_proj", "k_proj", "v_proj", "o_proj")
        env = {ENV_CONFIG_OVERRIDES: json.dumps({"rollout": {"group_size": 6}})}
        overridden = resolve_config(base_path=workspace, environ=env, overrides={"training": {"beta": 0.25}})
        assert overridden.settings.rollout.group_size == 6 and overridden.settings.training.beta == 0.25
        assert overridden.override_sources == ("defaults", f"env:{ENV_CONFIG_OVERRIDES}", "argument")
        snapshot = build_snapshot(overridden, "check-seed0", {"python_version": "x"})
        assert snapshot["effective_config"]["training"]["beta"] == 0.25
        assert snapshot["field_provenance"]["training.beta"]["provenance"] == "stage-1 train_summary.json"


def check_config_rejects_bad_overrides() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        resolve = functools.partial(resolve_config, base_path=workspace, environ={})
        expect_error(UnknownOverrideError, "training.betta", lambda: resolve(overrides={"training": {"betta": 1}}))
        expect_error(OverrideTypeError, "rollout.group_size", lambda: resolve(overrides={"rollout": {"group_size": "4"}}))
        expect_error(OverrideDomainError, "rollout.group_size", lambda: resolve(overrides={"rollout": {"group_size": 1}}))
        expect_error(OverrideDomainError, "training.t_min", lambda: resolve(overrides={"training": {"t_min": 1.0}}))
        expect_error(OverrideDomainError, "evaluation.benchmarks[0]",
                     lambda: resolve(overrides={"evaluation": {"benchmarks": ["apps"]}}))
        expect_error(OverrideDomainError, "run_label", lambda: resolve(overrides={"run_label": "../escape"}))
        expect_error(UnsafePathError, "paths.outputs", lambda: resolve(overrides={"paths": {"outputs": "/abs"}}))
        expect_error(UnsafePathError, "rescore.baseline_file",
                     lambda: resolve(overrides={"rescore": {"baseline_file": "../x.jsonl"}}))
        expect_error(OverrideDomainError, "non-finite",
                     lambda: resolve_config(base_path=workspace, environ={ENV_CONFIG_OVERRIDES: '{"seed": NaN}'}))


def check_jsonl_resume_helpers() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        path = Path(workspace, "rows.jsonl")
        append_jsonl(path, {"task_id": "a"})
        append_jsonl(path, {"task_id": "b"})
        with path.open("a", encoding="utf-8") as handle:
            handle.write('{"task_id": "c", "comp')  # a torn append from a disconnect
        assert [row["task_id"] for row in read_jsonl(path)] == ["a", "b"]
        assert derive_seed(0, "eval", "HumanEval/1") == derive_seed(0, "eval", "HumanEval/1") != derive_seed(1, "eval", "HumanEval/1")


def run_config_checks() -> None:
    """Run the C1 checks and print every row of the table."""
    run_check("C1-DEFAULTS", "configuration defaults and override sources", "defaults resolve; env then argument overrides apply",
              "resolved_config.json", "all stages", check_config_defaults)
    run_check("C1-REJECT", "invalid overrides fail early", "each bad key raises an error that names it",
              "error", "all stages", check_config_rejects_bad_overrides)
    run_check("C1-RESUME", "JSONL append/resume helpers", "a torn last line is ignored; derived seeds are stable",
              "*.jsonl", "B, O, T, E", check_jsonl_resume_helpers)
    for row in VERIFICATION_TABLE:
        print(f"{row['criterion']:<12} {row['status']:<8} {row['check']}" + (f" -> {row['detail']}" if row["detail"] else ""))
