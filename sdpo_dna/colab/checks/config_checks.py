"""BL-001 offline checks (notebook cell 7).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import dataclasses
import functools
import importlib.metadata
import inspect
import json
import os
import random
import re
import sys
import tempfile
from pathlib import Path

from ..config import (
    collect_runtime_info, compute_effective_budgets, ENV_CONFIG_OVERRIDES, ENV_TRACKING_URI, load_snapshot,
    new_run_key, OverrideDomainError, OverrideTypeError, PathsConfig, resolve_config, ResolvedConfig,
    seed_everything, seed_stage, Settings, snapshot_run, SnapshotError, STAGES, TrackingConfig,
    UnknownOverrideError, UnsafePathError, UPSTREAM_PINNED_SHA, write_snapshot,
)
from ..verification import (
    CHECK_NOT_RUN, CHECK_PENDING, CheckSkipped, CONSUMER_FILE_NAMES, expect_error, LEGACY_PATH_MARKERS,
    run_check, RUN_MANIFEST,
)


def check_single_root() -> None:
    default_paths = dataclasses.asdict(PathsConfig())
    default_paths["tracking_store"] = TrackingConfig().store_relative_path
    with tempfile.TemporaryDirectory() as workspace:
        sync = Path(workspace, "drive_sync")
        resolved = {}
        for name in ("root_a", "root_b"):
            root = Path(workspace, name).resolve()
            config = resolve_config(base_path=root, sync_destination=sync, environ={})
            expected = {key: root.joinpath(*relative.split("/")) for key, relative in default_paths.items()}
            assert config.derived_paths() == expected, f"paths differ under {name}"
            assert all(p.is_relative_to(root) for p in config.derived_paths().values())
            assert config.sync_destination == sync and not sync.is_relative_to(root)
            resolved[name] = config
        assert resolved["root_a"].relative_paths() == resolved["root_b"].relative_paths()
        assert not set(resolved["root_a"].derived_paths().values()) & set(
            resolved["root_b"].derived_paths().values()
        )
        moved = resolve_config(
            base_path=Path(workspace, "root_a"),
            overrides={"paths": {"dataset": "other/data"}},
            environ={},
        )
        assert moved.path("dataset") == Path(workspace, "root_a").resolve() / "other" / "data"
        expect_error(
            UnsafePathError, "sync_destination", base_path=workspace, sync_destination=workspace, environ={}
        )
        expect_error(
            UnsafePathError,
            "sync_destination",
            base_path=workspace,
            sync_destination="relative/dir",
            environ={},
        )


def check_seed_default_and_stage_map() -> None:
    config = resolve_config(environ={})
    assert config.seed == 0 and type(config.seed) is int
    assert set(config.stage_seeds) == set(STAGES)
    assert all(value == 0 for value in config.stage_seeds.values())
    changed = resolve_config(overrides={"seed": 7}, environ={})
    assert all(value == 7 for value in changed.stage_seeds.values())
    for stage in STAGES:
        assert seed_stage(changed, stage) == {"random": True}


def check_python_seeding() -> None:
    seed_everything(0)
    first = [random.random() for _ in range(5)]
    seed_everything(0)
    assert first == [random.random() for _ in range(5)]


def check_numpy_seeding() -> None:
    if importlib.util.find_spec("numpy") is None:
        raise CheckSkipped(CHECK_NOT_RUN, "numpy is not installed")
    import numpy

    assert seed_everything(0, ("numpy",)) == {"numpy": True}
    first = numpy.random.random(5)
    seed_everything(0, ("numpy",))
    assert (first == numpy.random.random(5)).all()


def check_torch_seeding() -> None:
    if importlib.util.find_spec("torch") is None:
        raise CheckSkipped(CHECK_NOT_RUN, "torch is not installed")
    import torch

    seed_everything(0, ("torch",))
    first = torch.rand(5)
    seed_everything(0, ("torch",))
    assert bool((first == torch.rand(5)).all())


def check_snapshots() -> None:
    secret_uri = "https://user:s3cr3t-value@tracking.example/path?token=s3cr3t-value"
    runtime = collect_runtime_info({ENV_TRACKING_URI: secret_uri})
    with tempfile.TemporaryDirectory() as workspace:
        approved = {"training": {"beta": 0.4}, "tracking": {"experiment_name": "example-experiment"}}
        first_config = resolve_config(base_path=workspace, environ={})
        second_config = resolve_config(base_path=workspace, overrides=approved, environ={})
        first_key = new_run_key("stage1_train", "sdpo", first_config.seed)
        second_key = new_run_key("stage1_train", "sdpo", second_config.seed)
        with snapshot_run(first_config, first_key, runtime) as first_path:
            pass
        failure_message = "simulated failure"
        try:
            with snapshot_run(second_config, second_key, runtime) as second_path:
                raise RuntimeError(failure_message)
        except RuntimeError:
            pass
        else:
            raise AssertionError("snapshot_run did not re-raise the failure")
        assert first_path != second_path and first_path.is_file() and second_path.is_file()
        first, second = load_snapshot(first_path), load_snapshot(second_path)
        assert first["effective_config"] == first_config.effective_dict()
        assert second["effective_config"] == second_config.effective_dict()
        assert second["effective_config"]["training"]["beta"] == 0.4
        assert first["status"] == "completed" and second["status"] == "failed"
        assert second["failure"] == {"type": "RuntimeError", "message": failure_message}
        assert second["override_sources"] == ["defaults", "argument"]
        assert first["project_revision"] == "unavailable"
        assert first["upstream_pinned_sha"] == UPSTREAM_PINNED_SHA
        assert first["stage_seeds"] == dict.fromkeys(STAGES, 0)
        for path in (first_path, second_path):
            text = path.read_text(encoding="utf-8")
            assert "s3cr3t-value" not in text, "secret leaked into snapshot"
            assert not path.with_name(path.name + ".tmp").exists()
        assert first["runtime"]["tracking_uri"] == "https://tracking.example/path"
        try:
            write_snapshot(first_config, first_key, runtime)
        except SnapshotError:
            pass
        else:
            raise AssertionError("an existing run key was overwritten")
        RUN_MANIFEST.extend(
            [
                {"run_key": first_key, "kind": "configuration snapshot", "status": first["status"]},
                {"run_key": second_key, "kind": "configuration snapshot", "status": second["status"]},
            ]
        )


def check_derivation_and_legacy_scan() -> None:
    config = resolve_config(environ={})
    relative = config.relative_paths()
    for name, path in config.derived_paths().items():
        assert path == config.base_path.joinpath(*relative[name].split("/")), name
    # The configuration classes live in the configuration module, so its source is scanned (no cell history needed).
    module_source = inspect.getsource(sys.modules[PathsConfig.__module__])
    sources = [
        module_source
        for pattern in (r"^class PathsConfig\b", r"^def seed_everything\b")
        if re.search(pattern, module_source, re.MULTILINE)
    ]
    assert len(sources) == 2, "configuration classes were not found in the configuration module"
    sources.append(json.dumps(config.effective_dict()))
    for marker in LEGACY_PATH_MARKERS:
        assert not any(marker in source for source in sources), f"legacy or developer root '{marker}'"


def check_consumer_path_sites(config: ResolvedConfig) -> None:
    clone = config.path("clone")
    found = [p for name in CONSUMER_FILE_NAMES for p in clone.rglob(name)] if clone.is_dir() else []
    if len(found) < len(CONSUMER_FILE_NAMES):
        raise CheckSkipped(CHECK_PENDING, "patched oracle.py and dataloader_gosai.py need BL-005")
    for path in found:
        text = path.read_text(encoding="utf-8", errors="replace")
        for marker in LEGACY_PATH_MARKERS:
            assert marker not in text, f"{path.name} contains '{marker}'"
    raise CheckSkipped(CHECK_PENDING, "hydra.run.dir patch needs BL-005 and BL-033")


INVALID_OVERRIDE_CASES = [
    ("unknown top-level key", UnknownOverrideError, "nope", {"nope": 1}),
    ("unknown nested key", UnknownOverrideError, "training.gamma", {"training": {"gamma": 1}}),
    ("base path through overrides", UnknownOverrideError, "base_path", {"base_path": "x"}),
    ("bool as int", OverrideTypeError, "training.epochs", {"training": {"epochs": True}}),
    ("float as int", OverrideTypeError, "training.epochs", {"training": {"epochs": 2.0}}),
    ("string as float", OverrideTypeError, "training.beta", {"training": {"beta": "0.5"}}),
    ("bool as float", OverrideTypeError, "training.beta", {"training": {"beta": True}}),
    ("group is not an object", OverrideTypeError, "training", {"training": 5}),
    ("null for required field", OverrideTypeError, "training.k", {"training": {"k": None}}),
    ("NaN", OverrideDomainError, "training.beta", {"training": {"beta": float("nan")}}),
    (
        "infinity",
        OverrideDomainError,
        "training.learning_rate",
        {"training": {"learning_rate": float("inf")}},
    ),
    ("negative beta", OverrideDomainError, "training.beta", {"training": {"beta": -1}}),
    ("zero epochs", OverrideDomainError, "training.epochs", {"training": {"epochs": 0}}),
    ("zero learning rate", OverrideDomainError, "training.learning_rate", {"training": {"learning_rate": 0}}),
    ("negative seed", OverrideDomainError, "seed", {"seed": -1}),
    ("seed above range", OverrideDomainError, "seed", {"seed": 2**32}),
    ("bool seed", OverrideTypeError, "seed", {"seed": True}),
    (
        "zero throughput",
        OverrideDomainError,
        "measured.seconds_per_sample",
        {"measured": {"seconds_per_sample": 0}},
    ),
    ("negative setup", OverrideDomainError, "measured.setup_seconds", {"measured": {"setup_seconds": -1}}),
    (
        "empty experiment name",
        OverrideDomainError,
        "tracking.experiment_name",
        {"tracking": {"experiment_name": " "}},
    ),
    ("absolute POSIX path", UnsafePathError, "paths.dataset", {"paths": {"dataset": "/etc/data"}}),
    ("Windows drive path", UnsafePathError, "paths.dataset", {"paths": {"dataset": "D:\\data"}}),
    ("Windows drive-relative path", UnsafePathError, "paths.dataset", {"paths": {"dataset": "D:data"}}),
    ("UNC path", UnsafePathError, "paths.dataset", {"paths": {"dataset": "\\\\host\\share\\data"}}),
    ("traversal", UnsafePathError, "paths.dataset", {"paths": {"dataset": "../data"}}),
    ("nested traversal", UnsafePathError, "paths.dataset", {"paths": {"dataset": "a/../../data"}}),
    ("backslash traversal", UnsafePathError, "paths.dataset", {"paths": {"dataset": "..\\data"}}),
    ("empty path", UnsafePathError, "paths.dataset", {"paths": {"dataset": ""}}),
    ("root itself", UnsafePathError, "paths.dataset", {"paths": {"dataset": "."}}),
    ("NUL in path", UnsafePathError, "paths.dataset", {"paths": {"dataset": "a\x00b"}}),
    ("path of wrong type", OverrideTypeError, "paths.dataset", {"paths": {"dataset": 5}}),
    ("duplicate child paths", OverrideDomainError, "distinct", {"paths": {"dataset": "outputs"}}),
]


def check_invalid_overrides() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        for label, error_type, key, overrides in INVALID_OVERRIDE_CASES:
            try:
                expect_error(error_type, key, base_path=workspace, overrides=overrides, environ={})
            except AssertionError as exc:
                raise AssertionError(f"{label}: {exc}") from exc
        environment_cases = [
            ("not JSON", OverrideTypeError, "invalid JSON", "{broken"),
            ("not an object", OverrideTypeError, "expected a JSON object", "[1]"),
            ("JSON NaN", OverrideDomainError, "NaN", '{"training": {"beta": NaN}}'),
            ("JSON overflow", OverrideDomainError, "training.beta", '{"training": {"beta": 1e999}}'),
        ]
        for label, error_type, key, text in environment_cases:
            try:
                expect_error(error_type, key, base_path=workspace, environ={ENV_CONFIG_OVERRIDES: text})
            except AssertionError as exc:
                raise AssertionError(f"environment {label}: {exc}") from exc
        environment = {ENV_CONFIG_OVERRIDES: '{"seed": 1, "training": {"beta": 0.4}}'}
        layered = resolve_config(base_path=workspace, overrides={"seed": 2}, environ=environment)
        assert layered.seed == 2 and layered.settings.training.beta == 0.4
        assert layered.override_sources == ("defaults", f"env:{ENV_CONFIG_OVERRIDES}", "argument")


def check_symlink_escape() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        root, outside = Path(workspace, "root"), Path(workspace, "outside")
        root.mkdir()
        outside.mkdir()
        try:
            (root / "link").symlink_to(outside, target_is_directory=True)
        except OSError as exc:
            if os.name != "nt":
                raise CheckSkipped(CHECK_NOT_RUN, f"symlinks unavailable here: {exc}") from exc
            # Windows junctions redirect like symlinks and need no special privilege.
            import _winapi

            _winapi.CreateJunction(str(outside), str(root / "link"))
        expect_error(
            UnsafePathError,
            "dataset",
            base_path=root,
            overrides={"paths": {"dataset": "link/data"}},
            environ={},
        )


def check_budget_arithmetic() -> None:
    unmeasured = compute_effective_budgets(Settings())
    assert unmeasured["status"] == "unmeasured" and unmeasured["fits_window"] is None
    assert unmeasured["total_seconds"] is None and len(unmeasured["missing_inputs"]) == 5
    measured = {
        "seconds_per_training_step": 0.5,
        "seconds_per_sample": 0.0625,
        "seconds_per_label": 0.03125,
        "setup_seconds": 60,
        "drive_sync_seconds": 30,
    }
    budgets = compute_effective_budgets(resolve_config(overrides={"measured": measured}, environ={}).settings)
    assert budgets["status"] == "measured"
    assert budgets["components_seconds"] == {
        "setup": 60.0,
        "stage1_training": 368.0,
        "sampling": 625.0,
        "labeling": 312.5,
        "drive_sync": 30.0,
    }
    assert budgets["total_seconds"] == 1395.5 and budgets["headroom_seconds"] == 5804.5
    assert budgets["fits_window"] is True and budgets["max_stage1_steps"] == 12345
    tight = resolve_config(overrides={"budget": {"window_seconds": 1000}, "measured": measured}, environ={})
    tight_budgets = compute_effective_budgets(tight.settings)
    assert tight_budgets["fits_window"] is False and tight_budgets["max_stage1_steps"] == 0
    assert tight_budgets["headroom_seconds"] == -395.5


def run_config_checks(config: ResolvedConfig) -> None:
    """Run the BL-001 checks and append one row per check to VERIFICATION_TABLE."""
    run_check("AC1", "single root under two roots", "all derived paths inside each root; sync excluded",
              "path table", "BL-006, BL-014", check_single_root)
    run_check("AC1", "symlink escape", "UnsafePathError naming the key", "error", "BL-006", check_symlink_escape)
    run_check("AC2", "default seed and stage map", "seed 0 reaches every stage", "stage-to-seed map",
              "all stages", check_seed_default_and_stage_map)
    run_check("AC2", "Python seeding", "identical draws after reseed", "draws", "all stages",
              check_python_seeding)
    run_check("AC2", "NumPy seeding", "identical draws after reseed", "draws", "all stages", check_numpy_seeding)
    run_check("AC2", "PyTorch seeding", "identical CPU draws after reseed", "draws", "training stages",
              check_torch_seeding)
    run_check("AC3", "per-run snapshots", "distinct, reloadable, sanitized; failed run retained",
              "resolved_config.json", "BL-011, BL-012", check_snapshots)
    run_check("AC4", "derivation and legacy scan", "paths built from schema; no legacy or developer root",
              "scan result", "BL-005", check_derivation_and_legacy_scan)
    run_check("AC4", "consumer path sites", "patched consumers derive paths from config", "scan result",
              "BL-005, BL-033", functools.partial(check_consumer_path_sites, config))
    run_check("Overrides", "invalid override suite", "named error that cites the key", "errors",
              "all stages", check_invalid_overrides)
    run_check("Budgets", "budget arithmetic", "exact values and no compliance claim when unmeasured",
              "budget dict", "BL-010", check_budget_arithmetic)
