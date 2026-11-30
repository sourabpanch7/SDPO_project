"""The library behind sdpo_code_colab_execution.ipynb: every module imports, every offline check passes (torch-only
checks report NOT RUN without torch), and a portable store keeps artifacts next to the database."""

import importlib
import json
import pkgutil
import sqlite3

import pytest

import sdpo_code.colab as colab


def test_every_module_imports():
    names = [module.name for module in pkgutil.walk_packages(colab.__path__, "sdpo_code.colab.")]
    for name in names:
        importlib.import_module(name)
    assert len(names) >= 17


def test_offline_checks(tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    monkeypatch.setenv("SDPO_CODE_RUNTIME_ROOT", str(tmp_path / "root"))
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.chdir(tmp_path)
    from sdpo_code.colab.checks import (config_checks, data_checks, grading_checks, model_checks, package_checks,
                                        train_checks)
    from sdpo_code.colab.verification import VERIFICATION_TABLE, reset_verification

    reset_verification()
    for runner in (config_checks.run_config_checks, grading_checks.run_grading_checks, data_checks.run_data_checks,
                   model_checks.run_model_checks, train_checks.run_train_checks, package_checks.run_package_checks):
        runner()
    assert len(VERIFICATION_TABLE) == 13
    failed = [(r["criterion"], r["detail"]) for r in VERIFICATION_TABLE if r["status"] == "FAIL"]
    assert not failed, failed


def test_relative_artifact_root_stays_next_to_the_store(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from sdpo_code.colab.config import resolve_config
    from sdpo_code.colab.tracking import log_tracking_record, setup_tracking

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    config = resolve_config(base_path=tmp_path / "base", environ={})
    store = config.tracking_store_path
    store.parent.mkdir(parents=True)
    client = mlflow.MlflowClient(f"sqlite:///{store.as_posix()}")
    experiment_id = client.create_experiment("sdpo_code")
    with sqlite3.connect(store) as connection:  # what the shipped mlflow.db holds
        connection.execute("UPDATE experiments SET artifact_location = 'mlruns/artifacts/sdpo_code' WHERE experiment_id = ?",
                           (int(experiment_id),))
    session = setup_tracking(config, environ={}, local_dir=tmp_path / "mirror", force_mirror=True, log_code=True)
    assert session.artifacts_enabled and session.artifact_base == str(store.parent.resolve())
    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps({"ok": True}))
    folder_artifact = tmp_path / "adapter"
    folder_artifact.mkdir()
    (folder_artifact / "weights.bin").write_bytes(b"0")
    run_id = log_tracking_record({"run_name": "portable", "metrics": {"x": 1.0}, "context": {"a": 1}},
                                 [evidence, (folder_artifact, "adapter")], session=session)
    run = mlflow.MlflowClient(session.tracking_uri).get_run(run_id)
    assert run.info.artifact_uri.startswith("mlruns/artifacts/sdpo_code/")
    folder = store.parent / run.info.artifact_uri
    assert (folder / "evidence.json").is_file() and (folder / "context.json").is_file()
    assert (folder / "adapter" / "weights.bin").is_file()
    manifest = json.loads((folder / "code" / "MANIFEST.json").read_text())
    assert "code/sdpo_code/colab/stages.py" in manifest["files"]
    assert "code/sdpo_code/notebooks/sdpo_code_colab_execution.ipynb" in manifest["files"]
    assert run.data.tags["code_sha256"] == manifest["code_sha256"]
    assert not any(elsewhere.iterdir()), "nothing may be written relative to the working directory"
