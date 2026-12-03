"""The library behind the DNA Colab notebooks: every module imports, every offline check passes, and the tracking
code keeps artifacts of a portable store (relative artifact root) next to the database."""

import importlib
import json
import pkgutil
import sqlite3
import sys

import pytest

import sdpo_dna.colab as colab

# Checks whose verdict depends on the machine, not on the code:
# * B2-AC1 'GPU model policy' expects exactly one warning; below Python 3.14 env_check adds 'python-3.14-target-not-met'.
# * B8-AC3 'real breach raises' measures system-wide RAM; another process freeing memory in its 3 s window hides the breach.
ENVIRONMENT_DEPENDENT = {("B8-AC3", "real breach raises")}
if sys.version_info < (3, 14):
    ENVIRONMENT_DEPENDENT.add(("B2-AC1", "GPU model policy (logic only)"))


def test_every_module_imports():
    names = [module.name for module in pkgutil.walk_packages(colab.__path__, "sdpo_dna.colab.")]
    for name in names:
        importlib.import_module(name)
    assert len(names) >= 25


def test_offline_checks(tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    monkeypatch.setenv("RDSR_RUNTIME_ROOT", str(tmp_path / "root"))
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.chdir(tmp_path)
    from sdpo_dna.colab.checks import (acquisition_checks, config_checks, data_assets_checks, env_checks,
                                       improvement_checks, ram_checks, smoke_checks, tracking_checks)
    from sdpo_dna.colab.config import resolve_config
    from sdpo_dna.colab.verification import VERIFICATION_TABLE, reset_verification

    config = resolve_config(overrides={"tracking": {"experiment_name": "sdpo_dna"}})
    reset_verification()
    config_checks.run_config_checks(config)
    env_checks.run_env_checks()
    data_assets_checks.run_data_assets_checks(config)
    acquisition_checks.run_acquisition_checks()
    ram_checks.run_ram_checks(config)
    smoke_checks.run_smoke_checks()
    improvement_checks.run_improvement_checks()
    tracking_checks.run_tracking_checks()
    failed = [(r["criterion"], r["check"], r["detail"]) for r in VERIFICATION_TABLE
              if r["status"] == "FAIL" and (r["criterion"], r["check"]) not in ENVIRONMENT_DEPENDENT]
    assert len(VERIFICATION_TABLE) == 127
    assert not failed, failed


def test_relative_artifact_root_stays_next_to_the_store(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from sdpo_dna.colab.config import resolve_config
    from sdpo_dna.colab.tracking import log_tracking_record, setup_tracking

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    config = resolve_config(base_path=tmp_path / "base", overrides={"tracking": {"experiment_name": "sdpo_dna"}}, environ={})
    store = config.tracking_store_path
    store.parent.mkdir(parents=True)
    client = mlflow.MlflowClient(f"sqlite:///{store.as_posix()}")
    experiment_id = client.create_experiment("sdpo_dna")
    with sqlite3.connect(store) as connection:  # what the shipped mlflow.db holds
        connection.execute("UPDATE experiments SET artifact_location = 'mlruns/artifacts/sdpo_dna' WHERE experiment_id = ?",
                           (int(experiment_id),))
    session = setup_tracking(config, environ={}, log_code=True)
    assert session.artifacts_enabled and session.artifact_base == str(store.parent.resolve())
    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps({"ok": True}))
    run_id = log_tracking_record({"run_name": "portable", "metrics": {"x": 1.0}, "context": {"a": 1}}, [evidence],
                                 session=session, config=config)
    run = client.get_run(run_id)
    assert run.info.artifact_uri.startswith("mlruns/artifacts/sdpo_dna/")
    folder = store.parent / run.info.artifact_uri
    assert (folder / "evidence.json").is_file() and (folder / "context.json").is_file()
    assert (folder / "config" / "effective_config.json").is_file()
    manifest = json.loads((folder / "code" / "MANIFEST.json").read_text())
    assert "code/sdpo_dna/colab/tracking.py" in manifest["files"]
    assert "code/sdpo_dna/notebooks/sdpo_dna_colab_execution.ipynb" in manifest["files"]
    assert (folder / "code" / "sdpo_dna" / "colab" / "checks" / "tracking_checks.py").is_file()
    assert run.data.tags["code_sha256"] == manifest["code_sha256"]
    assert not any(elsewhere.iterdir()), "nothing may be written relative to the working directory"


def test_colab_log_parser_reads_every_checkpoint():
    from sdpo_dna.log_results import RESULTS_DIR, parse_colab_log

    parsed = parse_colab_log((RESULTS_DIR / "colab_jobs" / "log.txt").read_text(encoding="utf-8"))
    records = parsed["records"]
    assert sorted(records) == [(s, c) for s in (0, 1, 2) for c in ("pretrained", "stage1", "stage2", "stage3")]
    for seed in (0, 1, 2):
        curve = records[(seed, "stage1")]["train"]["curve"]
        assert len(curve) == 294 and curve[-1]["step"] == 294_000
        assert records[(seed, "stage2")]["relabeled_samples"] == 10_000
    assert parsed["facts"]["train_rows"] == 735_156
    assert set(parsed["facts"]["final_table"]["rows"]) == {"pred_activity_median", "atac_acc_percent", "kmer3_corr",
                                                          "app_log_lik_median"}
