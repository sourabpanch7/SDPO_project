"""BL-011 / BL-012 offline checks against a temporary MLflow store (notebook cell 39).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import contextlib
import functools
import importlib.metadata
import io
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import DecisionUnresolvedError, ENV_TRACKING_URI, resolve_config, ResolvedConfig
from ..smoke import SMOKE_FAMILY, SMOKE_FILE_NAME, SMOKE_METHOD, SMOKE_STAGE
from ..tracking import (
    _close, foreign_artifact_root, load_mlflow, log_seed_summary, log_tracking_record, MLFLOW_REQUIREMENT,
    SEED_SUMMARY_FILE_NAME, SEED_SUMMARY_TAGS, setup_tracking, summarize_seed_metrics, tracking_uri_for,
    TrackingError, validate_seed_summary,
)
from ..verification import CHECK_NOT_RUN, CheckSkipped, run_check, VERIFICATION_TABLE


# BL-011 / BL-012 offline checks. They need mlflow, so they run after the dependency cell, against a
# throwaway SQLite store in a temporary BASE_PATH. The live store is not touched.
# The fixture is the reference average_seeds_summary.json; the expected run is the one create_mlflow_run.py logged.
SEED_SUMMARY_FIXTURE = {
    "seeds": [0, 1, 2],
    "metrics": {
        "pred_activity_median": {
            "mean": 5.766444365183513, "std": 0.280986111150868, "paper": 6.3,
            "per_seed": {"0": 5.814702033996582, "1": 6.08390474319458, "2": 5.400726318359375},
        },
        "atac_acc_percent": {
            "mean": 96.51041666666667, "std": 1.3521619776819969, "paper": 94.8,
            "per_seed": {"0": 96.25, "1": 98.28125, "2": 95.0},
        },
        "kmer3_corr": {
            "mean": 0.9278999444436439, "std": 0.009681302803393604, "paper": 0.9,
            "per_seed": {"0": 0.9314383434053023, "1": 0.9146764341783284, "2": 0.9375850557473008},
        },
        "app_log_lik_median": {
            "mean": -255.98932393391928, "std": 2.90917428137526, "paper": -246,
            "per_seed": {"0": -257.7023010253906, "1": -251.8933563232422, "2": -258.372314453125},
        },
    },
}
REFERENCE_SUMMARY_PARAMS = {
    "seeds": "0,1,2",
    "n_seeds": "3",
    "metric_names": "pred_activity_median,atac_acc_percent,kmer3_corr,app_log_lik_median",
    "source_file": "average_seeds_summary.json",
}
REFERENCE_SUMMARY_TAG_KEYS = {"dataset", "experiment_family", "aggregation", "run_timestamp_utc"}


def _tracking_workspace(workspace: str, name: str = "tracking-check") -> ResolvedConfig:
    return resolve_config(base_path=workspace, overrides={"tracking": {"experiment_name": name}}, environ={})


def _require_mlflow() -> Any:
    if importlib.util.find_spec("mlflow") is None:
        raise CheckSkipped(CHECK_NOT_RUN, f"mlflow is not installed; the dependency cell installs {MLFLOW_REQUIREMENT}")
    return load_mlflow()


def check_tracking_setup() -> None:
    _require_mlflow()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as workspace:
        unresolved = resolve_config(base_path=workspace, environ={})
        try:
            setup_tracking(unresolved, environ={})
        except DecisionUnresolvedError:
            assert not unresolved.tracking_store_path.exists(), "a store was created before the D2 check"
        else:
            raise AssertionError("an unresolved experiment name was accepted")
        config = _tracking_workspace(workspace)
        exported = os.environ.get(ENV_TRACKING_URI)
        first = setup_tracking(config, environ={})
        assert os.environ.get(ENV_TRACKING_URI) == exported, "setup changed MLFLOW_TRACKING_URI"
        second = setup_tracking(config, environ={})
        assert first.tracking_uri == f"sqlite:///{config.tracking_store_path.as_posix()}", first.tracking_uri
        assert config.tracking_store_path.is_file(), "the SQLite store was not created"
        assert first.experiment_id == second.experiment_id, "setup is not idempotent"
        assert first.artifacts_enabled and first.artifact_location.startswith("file:"), first.artifact_location
        assert "mlruns/artifacts/tracking-check" in first.artifact_location
        uri, source = tracking_uri_for(config, {ENV_TRACKING_URI: "http://tracking.example:5000"})
        assert (uri, source) == ("http://tracking.example:5000", f"env:{ENV_TRACKING_URI}")


def check_foreign_artifact_root() -> None:
    windows_roots = ("file:C:/runs/mlruns/1", "file:///C:/runs/mlruns/1", "C:\\runs\\mlruns\\1")
    for root in windows_roots:
        assert foreign_artifact_root(root, os_name="posix") is not None, root
        assert foreign_artifact_root(root, os_name="nt") is None, root
    assert foreign_artifact_root("file:///content/drive/mlruns/1", os_name="posix") is None
    assert foreign_artifact_root("file:///content/drive/mlruns/1", os_name="nt") is not None
    for remote in ("s3://bucket/mlruns/1", "mlflow-artifacts:/1", None, ""):
        assert foreign_artifact_root(remote, os_name="posix") is None, remote


def check_summary_validation() -> None:
    per_seed = {
        int(seed): {name: values["per_seed"][seed] for name, values in SEED_SUMMARY_FIXTURE["metrics"].items()}
        for seed in ("0", "1", "2")
    }
    rebuilt = summarize_seed_metrics(per_seed)
    validate_seed_summary(rebuilt)
    validate_seed_summary(SEED_SUMMARY_FIXTURE)
    assert rebuilt["seeds"] == SEED_SUMMARY_FIXTURE["seeds"]
    for name, values in SEED_SUMMARY_FIXTURE["metrics"].items():
        for field_name in ("mean", "std"):
            assert _close(rebuilt["metrics"][name][field_name], values[field_name]), (name, field_name)
        assert rebuilt["metrics"][name]["per_seed"] == values["per_seed"] and rebuilt["metrics"][name]["paper"] == values["paper"]
    cases = [
        ("summary_inconsistent", lambda s: s["metrics"]["kmer3_corr"].update(mean=0.95)),
        ("summary_inconsistent", lambda s: s["metrics"]["atac_acc_percent"].update(std=1.6560)),  # sample std, not ddof 0
        ("summary_invalid", lambda s: s["metrics"]["kmer3_corr"]["per_seed"].pop("2")),
        ("summary_invalid", lambda s: s["metrics"]["kmer3_corr"].update(paper=float("nan"))),
        ("summary_invalid", lambda s: s["metrics"]["kmer3_corr"].update(mean="0.93")),
        ("summary_invalid", lambda s: s.update(seeds=[0, 0, 1])),
        ("summary_invalid", lambda s: s["metrics"].update({"bad name!": s["metrics"]["kmer3_corr"]})),
    ]
    for reason, mutate in cases:
        tampered = json.loads(json.dumps(SEED_SUMMARY_FIXTURE))
        mutate(tampered)
        try:
            validate_seed_summary(tampered)
        except TrackingError as exc:
            assert exc.reason == reason, f"{exc.reason} instead of {reason}: {exc}"
        else:
            raise AssertionError(f"tampered summary accepted ({reason})")


def check_summary_run_matches_script() -> None:
    mlflow = _require_mlflow()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as workspace:
        config = _tracking_workspace(workspace)
        session = setup_tracking(config, environ={})
        path = Path(workspace, SEED_SUMMARY_FILE_NAME)
        path.write_text(json.dumps(SEED_SUMMARY_FIXTURE, indent=2), encoding="utf-8")
        moment = datetime(2026, 11, 25, 15, 18, 56, tzinfo=timezone.utc)
        ledger: list = []
        run_id, logged = log_seed_summary(path, session=session, ledger=ledger, now=moment)
        assert logged and ledger[0]["run_id"] == run_id and ledger[0]["kind"] == "seed_average_summary"
        client = mlflow.MlflowClient(tracking_uri=session.tracking_uri)
        run = client.get_run(run_id)
        assert run.info.run_name == "dna_25112026151856" and run.info.status == "FINISHED"
        params = dict(run.data.params)
        assert params.pop("python_version") == sys.version.split()[0]
        assert params == REFERENCE_SUMMARY_PARAMS, params
        assert REFERENCE_SUMMARY_TAG_KEYS <= set(run.data.tags), run.data.tags
        assert run.data.tags["run_timestamp_utc"] == moment.isoformat()
        assert {key: run.data.tags[key] for key in SEED_SUMMARY_TAGS} == SEED_SUMMARY_TAGS
        expected_latest = {}
        for name, values in SEED_SUMMARY_FIXTURE["metrics"].items():
            expected_latest.update({
                f"{name}_mean": values["mean"], f"{name}_std": values["std"], f"{name}_paper": float(values["paper"]),
                f"{name}_delta_vs_paper": values["mean"] - values["paper"], f"{name}_per_seed": values["per_seed"]["2"],
            })
            history = client.get_metric_history(run_id, f"{name}_per_seed")
            assert sorted((m.step, m.value) for m in history) == [(int(s), v) for s, v in values["per_seed"].items()], name
        assert run.data.metrics == expected_latest, set(run.data.metrics) ^ set(expected_latest)
        assert [item.path for item in client.list_artifacts(run_id)] == [SEED_SUMMARY_FILE_NAME]
        again_id, again_logged = log_seed_summary(path, session=session, ledger=ledger)
        assert (again_id, again_logged) == (run_id, False), "an identical summary was logged twice"
        forced_id, forced_logged = log_seed_summary(path, session=session, ledger=ledger, relog=True)
        assert forced_logged and forced_id != run_id and len(ledger) == 2


def check_stage_record_logging() -> None:
    mlflow = _require_mlflow()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as workspace:
        config = _tracking_workspace(workspace)
        session = setup_tracking(config, environ={})
        evidence = Path(workspace, SMOKE_FILE_NAME)
        evidence.write_text(json.dumps({"status": "failed"}), encoding="utf-8")
        record = {
            "run_name": "smoke-pretrained-seed0",
            "tags": {"family": SMOKE_FAMILY, "status": "failed", "method": SMOKE_METHOD, "stage": SMOKE_STAGE},
            "params": {"stage": SMOKE_STAGE, "seed": 0, "selected_k": None},
            "metrics": {"seconds_per_sample": 0.25, "runtime_seconds": float("nan")},
            "context": {"gpu_name": "Tesla T4"},
            "artifact_names": [SMOKE_FILE_NAME],
        }
        logger = functools.partial(log_tracking_record, session=session, config=config)
        run_id = logger(record, [evidence, Path(workspace, "absent.json")])
        client = mlflow.MlflowClient(tracking_uri=session.tracking_uri)
        run = client.get_run(run_id)
        assert run.info.status == "FAILED" and run.data.tags["family"] == SMOKE_FAMILY
        assert run.data.params["seed"] == "0" and "selected_k" not in run.data.params
        assert run.data.params["config.training.beta"] == str(config.settings.training.beta)
        assert run.data.params["config.tracking.experiment_name"] == "tracking-check"
        assert run.data.metrics == {"seconds_per_sample": 0.25}
        assert run.data.tags["metrics_skipped"] == "runtime_seconds" and run.data.tags["artifacts_missing"] == "absent.json"
        paths = sorted(item.path for item in client.list_artifacts(run_id))
        assert paths == ["config", "context.json", SMOKE_FILE_NAME], paths
        assert mlflow.active_run() is None, "a run was left active"
        stale = mlflow.start_run(experiment_id=session.experiment_id)
        with contextlib.redirect_stdout(io.StringIO()) as notice:
            recovered = logger({"run_name": "after-interrupt", "tags": {"family": "check"}})
        assert stale.info.run_id in notice.getvalue(), "the stale run was not reported"
        assert client.get_run(stale.info.run_id).info.status == "KILLED"
        assert client.get_run(recovered).info.status == "FINISHED"


def run_tracking_checks() -> None:
    """Run the B11/B12 checks and print their rows."""
    run_check("B11-AC1", "experiment setup", "SQLite store under BASE_PATH; one experiment; D2 enforced",
              "mlflow.db", "BL-012, BL-037", check_tracking_setup)
    run_check("B11-AC2", "foreign artifact root", "Windows root skipped on POSIX and the reverse; remote roots kept",
              "session", "BL-012", check_foreign_artifact_root)
    run_check("B12-AC1", "seed summary validation", "ddof-0 rebuild matches; tampered summaries rejected by reason",
              "average_seeds_summary.json", "BL-012", check_summary_validation)
    run_check("B12-AC2", "seed summary run vs create_mlflow_run.py", "same name, params, tags, metrics, steps, artifact; no duplicate",
              "MLflow run", "BL-037", check_summary_run_matches_script)
    run_check("B12-AC3", "stage record logging", "status, config params, skipped metrics, artifacts; no run left active",
              "MLflow run", "BL-009, BL-037", check_stage_record_logging)
    for row in VERIFICATION_TABLE[-5:]:
        print(f"{row['criterion']:<8} {row['status']:<8} {row['check']}" + (f" -> {row['detail']}" if row["detail"] else ""))
