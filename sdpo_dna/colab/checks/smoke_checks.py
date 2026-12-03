"""BL-009 offline checks against a fake backend (notebook cell 25).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import inspect
import json
import random
import sys
import tempfile
import textwrap
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

from ..config import (
    compute_effective_budgets, DecisionUnresolvedError, OverrideDomainError, OverrideTypeError, REDACTED,
    resolve_config, ResolvedConfig, seed_stage, SmokeConfig, STAGES,
)
from ..data_assets import _asset_file, AssetError, DATA_MANIFEST, parse_manifest
from ..env_check import GIB
from ..smoke import (
    _ladder_entry, _measurement, _new_smoke_report, _smoke_numpy, _smoke_outliers, check_finite,
    check_parameter_devices, check_patch_state, check_samples, check_step_result, convert_checkpoint_error,
    format_smoke_report, median_seconds, run_k_ladder, run_smoke_test, scrub_smoke_payload, scrub_smoke_text,
    SMOKE_CLONE_FILES, SMOKE_FILE_NAME, smoke_ladder, SMOKE_LEAK_PATTERN, SMOKE_ORACLE_WIDTHS,
    smoke_tracking_record, SmokeError, StepTiming, to_measured_overrides, UpstreamBackend,
)
from ..verification import (
    CHECK_NOT_RUN, CheckSkipped, expect_error, LEGACY_PATH_MARKERS, run_check, RUN_MANIFEST, source_mentions,
)
from .data_assets_checks import unguarded_union_annotations


class _FakeOom(RuntimeError):
    pass


class _FakeSmokeBackend:
    """Stands in for UpstreamBackend: no GPU, no torch, no network."""

    oom_error = _FakeOom

    def __init__(
        self,
        *,
        gpu: bool = True,
        oom_at: Optional[int] = None,
        token_value: Optional[int] = None,
        model_devices: tuple = ("cuda:0",),
        nan_loss: bool = False,
        param_dtype: str = "float32",
        oracle_nan: Optional[str] = None,
    ) -> None:
        self.gpu, self.oom_at, self.token_value = gpu, oom_at, token_value
        self.model_devices, self.nan_loss, self.param_dtype = model_devices, nan_loss, param_dtype
        self.oracle_nan = oracle_nan
        self.calls: list = []
        self._peak = 0

    def check_clone(self) -> None:
        pass

    def gpu_info(self) -> dict:
        if not self.gpu:
            return {"available": False, "detail": "CUDA is not available in this runtime"}
        return {"available": True, "name": "Fake T4", "free_bytes": 15 * GIB, "total_bytes": 16 * GIB}

    def versions(self) -> dict:
        return {"torch": "fake", "cuda": None}

    def reset_gpu(self) -> None:
        self._peak = 0

    def reset_peak(self) -> None:
        self._peak = 0

    def peak_allocated(self) -> int:
        return self._peak

    def peak_reserved(self) -> int:
        return self._peak * 2

    def synchronize(self) -> None:
        pass

    def cleanup(self) -> None:
        self.calls.append("cleanup")

    def compose_config(self) -> None:
        self.calls.append("compose")

    def seed(self, seed: int) -> None:
        self.calls.append(("seed", seed))

    def load_models(self, beta: float) -> None:
        self.calls.append("load_models")

    def parameter_devices(self) -> dict:
        return {"model": list(self.model_devices), "ref_model": ["cuda:0"]}

    def place_models(self) -> dict:
        return {"ref_model_moved_by_notebook": False, "model_moved_by_notebook": False}

    def sample(self, *, num_steps: int, batch: int) -> Any:
        self.calls.append("sample")
        tokens = _smoke_numpy().random.default_rng(0).integers(0, 4, size=(batch, 200))
        if self.token_value is not None and num_steps > 4:
            tokens[0, 0] = self.token_value
        return tokens

    def detokenize(self, tokens: Any) -> list:
        return ["".join("ACGT"[int(value)] for value in row) for row in tokens]

    def load_oracle(self, name: str) -> tuple:
        return name, 0.5, 1_000_000, ["cuda:0"]

    def predict(self, name: str, handle: Any, strings: list) -> Any:
        values = _smoke_numpy().ones((len(strings), SMOKE_ORACLE_WIDTHS[name]))
        if self.oracle_nan == name:
            values[0, 0] = float("nan")
        return values

    def build_optimizer(self, learning_rate: float) -> None:
        pass

    def prepare_batch(self, k: int) -> dict:
        self._peak = k * 1_000_000
        return {"k": k}

    def train_once(self, batch: dict) -> dict:
        if self.oom_at is not None and batch["k"] >= self.oom_at:
            raise _FakeOom("fake out of memory")
        return {
            "loss": float("nan") if self.nan_loss else 0.1,
            "grad_norm": 1.0,
            "loss_dtype": "float64",
            "param_dtypes": [self.param_dtype],
            "grad_dtypes": [self.param_dtype],
        }


def _smoke_tick(step: float = 0.01) -> Callable:
    now = [0.0]

    def tick() -> float:
        now[0] += step
        return now[0]

    return tick


def _smoke_ram_reader() -> tuple:
    return 32 * GIB, 24 * GIB, 1 * GIB, "scripted"


def _smoke_config(workspace: str, **sections: Any) -> ResolvedConfig:
    overrides = {
        "tracking": {"experiment_name": "smoke-check-experiment"},
        "training": {"k": 500},
        "smoke": {"k_ladder": [64, 250, 500], "timing_repeats": 1, "warmup_repeats": 1},
    }
    overrides.update(sections)
    return resolve_config(base_path=workspace, overrides=overrides, environ={})


def _smoke_files(config: ResolvedConfig) -> None:
    for item in parse_manifest(DATA_MANIFEST).assets:
        path = _asset_file(config.path("data_root"), item.rel_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def _smoke_run(workspace: str, *, config: Optional[ResolvedConfig] = None, **fake_options: Any) -> tuple:
    """Run the full runner against the fake. Returns (report or None, error or None, backend, config)."""
    config = _smoke_config(workspace) if config is None else config
    _smoke_files(config)
    backend = _FakeSmokeBackend(**fake_options)
    mark = len(RUN_MANIFEST)
    try:
        report = run_smoke_test(config, backend=backend, read_state=_smoke_ram_reader, clock=_smoke_tick())
        return report, None, backend, config
    except Exception as exc:
        return None, exc, backend, config
    finally:
        del RUN_MANIFEST[mark:]


def _smoke_stored(config: ResolvedConfig, report_or_error: Any) -> dict:
    report = getattr(report_or_error, "smoke_report", report_or_error)
    path = config.snapshot_path(report["run_key"]).parent / SMOKE_FILE_NAME
    return json.loads(path.read_text(encoding="utf-8"))


def _expect_smoke(reason: str, phase: str, call: Callable, *parts: str) -> SmokeError:
    try:
        call()
    except SmokeError as exc:
        assert exc.reason == reason and exc.phase == phase, f"{exc.reason}/{exc.phase} instead of {reason}/{phase}"
        for part in parts:
            assert part in str(exc), f"{part!r} is not in {exc}"
        return exc
    raise AssertionError(f"no SmokeError {reason} raised")


def _smoke_pass_report() -> dict:
    return {
        "status": "pass",
        "setup_seconds": 41.0,
        "sampling": {"seconds_per_sample": 0.05},
        "oracle": {"seconds_per_label_upstream_path": 0.2},
        "train": {"selected": {"k": 500, "seconds_median": 2.0}},
    }


def check_smoke_config() -> None:
    assert SmokeConfig().k_ladder == (64, 250, 500, 1000, 2000)
    config = resolve_config(environ={}, overrides={"smoke": {"k_ladder": [64, 250]}})
    assert config.settings.smoke.k_ladder == (64, 250) and config.effective_dict()["smoke"]["k_ladder"] == [64, 250]
    for bad in ([], [250, 64], [64, 64], [0], [-5, 3]):
        expect_error(OverrideDomainError, "smoke.k_ladder", overrides={"smoke": {"k_ladder": bad}}, environ={})
    for bad in ("64", [1.5], [True], 64):
        expect_error(OverrideTypeError, "smoke.k_ladder", overrides={"smoke": {"k_ladder": bad}}, environ={})
    expect_error(OverrideDomainError, "smoke.timing_repeats", overrides={"smoke": {"timing_repeats": 0}}, environ={})
    assert smoke_ladder((64, 250, 500, 1000, 2000), 2000) == (64, 250, 500, 1000, 2000)
    assert smoke_ladder((64, 250, 500, 1000, 2000), 1500) == (64, 250, 500, 1000, 1500)
    assert smoke_ladder((64, 250), 32) == (32,)
    assert "smoke_test" in STAGES and config.stage_seeds["smoke_test"] == config.seed
    seed_stage(config, "smoke_test")
    first = random.random()
    seed_stage(config, "smoke_test")
    assert random.random() == first, "the smoke_test stage seed is not stable"


def check_samples_rules() -> None:
    numpy = _smoke_numpy()
    good = numpy.random.default_rng(0).integers(0, 4, size=(64, 200))
    strings = ["ACGT" * 50] * 64
    assert check_samples(good, strings, expected_count=64, expected_length=200) == {"count": 64, "length": 200, "alphabet_ok": True}
    assert check_samples(good, expected_count=64, expected_length=200)["alphabet_ok"] is False
    masked, negative = good.copy(), good.copy()
    masked[3, 7], negative[3, 7] = 4, -1
    cases = {
        "shape": (good[:, :199], strings),
        "dtype": (good.astype(float), strings),
        "mask": (masked, strings),
        "negative": (negative, strings),
        "letters": (good, ["ACGT" * 49 + "ACGN"] + strings[1:]),
        "count": (good, strings[:63]),
    }
    messages = set()
    for tokens, texts in cases.values():
        error = _expect_smoke("sample_invalid", "sample_validity", lambda t=tokens, s=texts: check_samples(t, s, expected_count=64, expected_length=200))
        messages.add(str(error))
    assert len(messages) == len(cases), "each rejection needs its own message"
    for bad in (0, -1, True):
        try:
            check_samples(good, expected_count=bad, expected_length=200)
        except ValueError:
            continue
        raise AssertionError(f"expected_count={bad!r} was accepted")


def check_finite_rules() -> None:
    numpy = _smoke_numpy()
    for name, width in SMOKE_ORACLE_WIDTHS.items():
        values = numpy.ones((64, width))
        assert check_finite(name, values, expected_shape=(64, width)) == {"shape": [64, width], "finite": True}
        for poison in (float("nan"), float("inf"), float("-inf")):
            broken = values.copy()
            broken[2, 1] = poison
            _expect_smoke("oracle_nonfinite", "oracle_outputs", lambda b=broken, n=name, w=width: check_finite(n, b, expected_shape=(64, w)), name, "1 non-finite")
        _expect_smoke("oracle_nonfinite", "oracle_outputs", lambda n=name: check_finite(n, values[:10], expected_shape=(64, 3)), name, "shape")
    _expect_smoke("oracle_nonfinite", "oracle_outputs", lambda: check_finite("oracle_ft", [["a", "b", "c"]], expected_shape=(1, 3)), "oracle_ft", "not numeric")


def check_timing_rules() -> None:
    events, durations, now = [], iter([10.0, 1.0, 2.0, 3.0]), [0.0]

    def clock() -> float:
        events.append("clock")
        return now[0]

    def synchronize() -> None:
        events.append("sync")

    def run_once() -> None:
        events.append("run")
        now[0] += next(durations)

    median, timed, first = median_seconds(run_once, synchronize=synchronize, clock=clock, repeats=3, warmup=1)
    assert (median, timed, first) == (2.0, (1.0, 2.0, 3.0), 10.0), (median, timed, first)
    warm = ["clock", "run", "sync", "clock"]
    repeat = ["sync", "clock", "run", "sync", "clock"]
    assert events == warm + repeat * 3, events
    assert median_seconds(lambda: None, synchronize=lambda: None, clock=_smoke_tick(), repeats=1, warmup=0)[2] is None
    for repeats, warmup in ((0, 1), (1, -1), (True, 0), (1.5, 0)):
        try:
            median_seconds(lambda: None, synchronize=lambda: None, clock=_smoke_tick(), repeats=repeats, warmup=warmup)
        except ValueError:
            continue
        raise AssertionError(f"repeats={repeats!r}, warmup={warmup!r} was accepted")
    backwards = iter([5.0, 4.0])
    try:
        median_seconds(lambda: None, synchronize=lambda: None, clock=lambda: next(backwards), repeats=1, warmup=0)
    except ValueError as exc:
        assert "invalid duration" in str(exc)
    else:
        raise AssertionError("a backwards clock was accepted")


def _ladder_fixture(oom_at: Optional[int]) -> tuple:
    counts = {"cleanup": 0, "reset": 0}

    def run_step(k: int) -> StepTiming:
        if oom_at is not None and k >= oom_at:
            raise _FakeOom("injected")
        return StepTiming(k, k / 1000, (k / 1000,), 0.5, k * 1_000_000, k * 1_200_000, True)

    def cleanup() -> None:
        counts["cleanup"] += 1

    def reset() -> None:
        counts["reset"] += 1

    return run_step, counts, {"oom_error": _FakeOom, "cleanup": cleanup, "reset_peak": reset}


def check_ladder_rules() -> None:
    run_step, counts, hooks = _ladder_fixture(1000)
    outcome = run_k_ladder((64, 250, 500, 1000, 2000), run_step, **hooks)
    assert [entry["status"] for entry in outcome["ladder"]] == ["ok", "ok", "ok", "oom"], outcome["ladder"]
    assert outcome["selected"].k == 500 and outcome["oom_at_k"] == 1000 and outcome["largest_k_requested"] == 2000
    assert counts == {"cleanup": 1, "reset": 4}, counts
    assert outcome["slope"]["from_k"] == 250 and outcome["slope"]["to_k"] == 500
    assert abs(outcome["slope"]["seconds_per_sequence"] - 0.001) < 1e-12
    run_step, counts, hooks = _ladder_fixture(None)
    outcome = run_k_ladder((64, 250), run_step, **hooks)
    assert outcome["selected"].k == 250 and outcome["oom_at_k"] is None and counts["cleanup"] == 0
    run_step, counts, hooks = _ladder_fixture(64)
    _expect_smoke("gpu_oom", "train_step_ladder", lambda: run_k_ladder((64, 250), run_step, **hooks), "K=64")
    assert counts["cleanup"] == 1, "memory was not released after the failed first step"
    single = run_k_ladder((250,), _ladder_fixture(None)[0], **_ladder_fixture(None)[2])
    assert single["slope"] is None

    def other_error(k: int) -> StepTiming:
        raise KeyError(k)

    try:
        run_k_ladder((64,), other_error, **_ladder_fixture(None)[2])
    except KeyError:
        pass
    else:
        raise AssertionError("an error other than out-of-memory was swallowed")
    for bad in ((), (250, 64), (0,), (64, 64), (1.5,)):
        try:
            run_k_ladder(bad, _ladder_fixture(None)[0], **_ladder_fixture(None)[2])
        except ValueError:
            continue
        raise AssertionError(f"ladder {bad!r} was accepted")


def check_measured_overrides() -> None:
    result = to_measured_overrides(_smoke_pass_report())
    measured = result["overrides"]["measured"]
    assert sorted(measured) == ["seconds_per_label", "seconds_per_sample", "seconds_per_training_step", "setup_seconds"]
    assert "drive_sync_seconds" not in measured and result["selected_k"] == 500
    config = resolve_config(environ={}, overrides=result["overrides"])
    assert compute_effective_budgets(config.settings)["missing_inputs"] == ["drive_sync_seconds"]
    partial = _smoke_pass_report()
    del partial["sampling"]
    zero, nonfinite, negative = _smoke_pass_report(), _smoke_pass_report(), _smoke_pass_report()
    zero["train"]["selected"]["seconds_median"] = 0.0
    nonfinite["oracle"]["seconds_per_label_upstream_path"] = float("nan")
    negative["setup_seconds"] = -1.0
    for bad in ({**_smoke_pass_report(), "status": "failed"}, {**_smoke_pass_report(), "status": "started"}, partial, zero, nonfinite, negative, None):
        _expect_smoke("not_passed", "report", lambda b=bad: to_measured_overrides(b))
    ok_zero_setup = _smoke_pass_report()
    ok_zero_setup["setup_seconds"] = 0.0
    assert to_measured_overrides(ok_zero_setup)["overrides"]["measured"]["setup_seconds"] == 0.0


def check_checkpoint_format() -> None:
    for entry in ("ema", "loops"):
        error = convert_checkpoint_error(KeyError(entry))
        assert error.reason == "checkpoint_load" and "checkpoint format" in str(error) and repr(entry) in str(error), str(error)
    other = convert_checkpoint_error(RuntimeError("cannot read C:\\Users\\someone\\pretrained.ckpt"))
    assert other.reason == "checkpoint_load" and "RuntimeError" in str(other) and "Users" not in str(other)

    def loader(path: str, **kwargs: Any) -> Any:
        raise KeyError("loops")

    stub = types.SimpleNamespace(DiffusionSDPO=types.SimpleNamespace(load_from_checkpoint=loader))
    with tempfile.TemporaryDirectory() as workspace:
        saved_path = list(sys.path)
        try:
            backend = UpstreamBackend(Path(workspace), {"pretrained": Path(workspace, "pretrained.ckpt")}, import_module=lambda name: stub)
            _expect_smoke("checkpoint_load", "checkpoint_load", lambda: backend.load_models(0.5), "checkpoint format", "'loops'")
        finally:
            sys.path[:] = saved_path


def check_device_rules() -> None:
    check_parameter_devices({"model": ["cuda:0"], "ref_model": ["cuda:0", "cuda:0"]})
    _expect_smoke("device_placement", "device_placement", lambda: check_parameter_devices({"model": ["cpu", "cuda:0"]}), "model", "cpu")
    _expect_smoke("device_placement", "device_placement", lambda: check_parameter_devices({"ref_model": ["cuda:1"]}), "ref_model")
    _expect_smoke("device_placement", "device_placement", lambda: check_parameter_devices({"oracle_ft": []}), "oracle_ft")
    with tempfile.TemporaryDirectory() as workspace:
        report, error, backend, config = _smoke_run(workspace, model_devices=("cpu",))
        assert report is None and error.reason == "device_placement" and "sample" not in backend.calls
        stored = _smoke_stored(config, error)
        assert stored["status"] == "failed" and stored["failure"]["phase"] == "device_placement"
        assert stored["parameter_devices"]["after"]["model"] == ["cpu"] and stored["sampling"] is None


def check_no_gpu_before_metrics() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        report, error, backend, config = _smoke_run(workspace, gpu=False)
        assert report is None and isinstance(error, SmokeError) and error.reason == "no_gpu" and error.phase == "preflight"
        assert backend.calls == [], f"the backend was used before the GPU check: {backend.calls}"
        stored = _smoke_stored(config, error)
        assert stored["status"] == "failed" and stored["failure"]["reason"] == "no_gpu"
        assert all(stored[name] is None for name in ("sampling", "oracle", "train", "checkpoint", "gpu"))
        assert stored["phases"]["preflight"]["status"] == "fail" and stored["phases"]["sampling"]["status"] == "not_run"
        unresolved_root = tempfile.mkdtemp(dir=workspace)
        unresolved = resolve_config(base_path=unresolved_root, environ={})
        try:
            run_smoke_test(unresolved, backend=_FakeSmokeBackend(), read_state=_smoke_ram_reader)
        except DecisionUnresolvedError:
            assert not unresolved.path("outputs").exists(), "a run directory was created before the experiment name check"
        else:
            raise AssertionError("an unresolved experiment name was accepted")

    class _NoTorch:
        def __call__(self, name: str) -> Any:
            raise ImportError(name)

    info = UpstreamBackend(Path("."), {}, import_module=_NoTorch()).gpu_info()
    assert info["available"] is False and "torch" in info["detail"]


def check_step_failures() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        report, error, _backend, config = _smoke_run(workspace, nan_loss=True)
        assert report is None and error.reason == "loss_nonfinite" and error.phase == "train_step_ladder", error
        stored = _smoke_stored(config, error)
        assert stored["status"] == "failed" and stored["failure"]["phase"] == "train_step_ladder"
        assert stored["sampling"]["seconds_per_sample"] > 0 and stored["train"] is None and stored["precision"] is None
    with tempfile.TemporaryDirectory() as workspace:
        _report, error, _backend, _config = _smoke_run(workspace, param_dtype="float16")
        assert error.reason == "precision" and "float16" in str(error), error
    _expect_smoke("loss_nonfinite", "train_step_ladder", lambda: check_step_result({"loss": float("inf"), "grad_norm": 1.0, "param_dtypes": ["float32"], "grad_dtypes": ["float32"]}, k=64), "K=64")
    _expect_smoke("loss_nonfinite", "train_step_ladder", lambda: check_step_result({"loss": 1.0, "grad_norm": float("nan"), "param_dtypes": ["float32"], "grad_dtypes": ["float32"]}, k=64), "gradient norm")
    _expect_smoke("precision", "train_step_ladder", lambda: check_step_result({"loss": 1.0, "grad_norm": 1.0, "param_dtypes": ["float32", "bfloat16"], "grad_dtypes": ["float32"]}, k=64), "param_dtypes")


def check_sample_and_oracle_failures() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        _report, error, backend, config = _smoke_run(workspace, token_value=4)
        assert error.reason == "sample_invalid" and error.phase == "sample_validity", error
        stored = _smoke_stored(config, error)
        assert stored["oracle"] is None and stored["failure"]["phase"] == "sample_validity"
    with tempfile.TemporaryDirectory() as workspace:
        _report, error, _backend, config = _smoke_run(workspace, oracle_nan="oracle_eval")
        assert error.reason == "oracle_nonfinite" and "oracle_eval" in str(error), error
        stored = _smoke_stored(config, error)
        assert stored["failure"]["phase"] == "oracle_outputs" and stored["oracle"]["finite"] is False
        assert "oracle_ft" in stored["oracle"]["shapes"] and "oracle_eval" not in stored["oracle"]["shapes"]


def check_full_run() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        report, error, backend, config = _smoke_run(workspace)
        assert error is None, error
        assert report["status"] == "pass" and all(item["status"] == "pass" for item in report["phases"].values()), report["phases"]
        assert report["run_name"] == "smoke-pretrained-seed0" and report["family"] == "smoke" and report["precision"] == "fp32"
        for key, expected in (("batch_size", 64), ("count", 64), ("length", 200), ("alphabet_ok", True)):
            assert report["sampling"][key] == expected, key
        assert report["train"]["selected"]["k"] == 500 and report["train"]["oom_at_k"] is None
        assert [entry["k"] for entry in report["train"]["ladder"]] == [64, 250, 500]
        assert report["oracle"]["finite"] and set(report["oracle"]["shapes"]) == set(SMOKE_ORACLE_WIDTHS)
        assert report["oracle"]["seconds_per_label_upstream_path"] > report["oracle"]["seconds_per_label_preloaded"] > 0
        assert report["gpu"]["peak_allocated_bytes"] == 500 * 1_000_000 and report["ram"]["status"] == "pass"
        assert report["setup_seconds"] > 0 and ("seed", 0) in backend.calls
        assert _smoke_stored(config, report)["status"] == "pass"
        measured = to_measured_overrides(report)
        assert measured["selected_k"] == 500
        text = format_smoke_report(report)
        for part in ("K=500", "batch 64", "parameter device", "precision: fp32", "seconds per sample"):
            assert part in text, f"{part!r} missing from the printed report"
        record = smoke_tracking_record(report)
        assert record["run_name"] == "smoke-pretrained-seed0" and record["tags"]["family"] == "smoke" and record["tags"]["status"] == "pass"
        assert sorted(record["metrics"]) == ["peak_gpu_memory_bytes", "runtime_seconds", "seconds_per_sample", "seconds_per_training_step"]
    with tempfile.TemporaryDirectory() as workspace:
        report, error, _backend, _config = _smoke_run(workspace, oom_at=500)
        assert error is None and report["train"]["selected"]["k"] == 250 and report["train"]["oom_at_k"] == 500
        assert "out of memory at K=500" in format_smoke_report(report)
        assert to_measured_overrides(report)["selected_k"] == 250
    with tempfile.TemporaryDirectory() as workspace:
        _report, error, _backend, _config = _smoke_run(workspace, oom_at=64)
        assert error.reason == "gpu_oom" and error.phase == "train_step_ladder", error
        record = smoke_tracking_record(error.smoke_report)
        assert record["tags"]["status"] == "failed" and record["tags"]["failed_phase"] == "train_step_ladder"


def check_report_has_no_leaks() -> None:
    sample = "C:\\Users\\bob\\data\\x.ckpt /home/bob/y https://user:secret@host.example/path?token=1 /content/drive/z"
    cleaned = scrub_smoke_text(sample)
    assert SMOKE_LEAK_PATTERN.search(cleaned) is None and "bob" not in cleaned and "secret" not in cleaned, cleaned
    assert str(SmokeError("sample_invalid", "sampling", sample)).count("<redacted>") >= 3
    assert scrub_smoke_payload({"api_key": "x", "nested": [{"p": "/Users/me/file"}]}) == {"api_key": REDACTED, "nested": [{"p": "<redacted>"}]}
    with tempfile.TemporaryDirectory() as workspace:
        report, error, _backend, config = _smoke_run(workspace)
        assert error is None
        text = (config.snapshot_path(report["run_key"]).parent / SMOKE_FILE_NAME).read_text(encoding="utf-8")
        assert SMOKE_LEAK_PATTERN.search(text) is None, "a path or URL is stored in smoke_test.json"
        assert workspace not in text and str(Path.home()) not in text
        assert "NaN" not in text and "Infinity" not in text


def check_patch_state_rules() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        clone = Path(workspace, "SDPO_dna")
        assert "absent" in check_patch_state(clone)[0]
        clone.mkdir()
        assert len(check_patch_state(clone)) == len(SMOKE_CLONE_FILES)
        for name in SMOKE_CLONE_FILES:
            (clone / name).write_text("base_path = 'data_and_model/'\n", encoding="utf-8")
        assert check_patch_state(clone) == []
        (clone / "oracle.py").write_text(f"base_path = '{LEGACY_PATH_MARKERS[0]}'\n", encoding="utf-8")
        problems = check_patch_state(clone)
        assert len(problems) == 1 and "oracle.py" in problems[0] and "BL-005" in problems[0]
        try:
            UpstreamBackend(clone, {}).check_clone()
        except AssetError as exc:
            assert exc.reason == "missing" and "legacy" in str(exc)
        else:
            raise AssertionError("an unpatched clone was accepted")


def _smoke_objects() -> list:
    return [
        scrub_smoke_text, scrub_smoke_payload, SmokeError, StepTiming, _smoke_numpy, check_samples, check_finite,
        check_parameter_devices, check_step_result, convert_checkpoint_error, median_seconds, smoke_ladder, _ladder_entry,
        run_k_ladder, _measurement, to_measured_overrides, smoke_tracking_record, _smoke_outliers, format_smoke_report,
        check_patch_state, UpstreamBackend, _new_smoke_report, run_smoke_test,
    ]


def check_no_tracking_calls_smoke() -> None:
    try:
        sources = [inspect.getsource(item) for item in _smoke_objects()]
    except (OSError, TypeError) as exc:
        raise CheckSkipped(CHECK_NOT_RUN, f"notebook source is unavailable here: {exc}") from exc
    offenders = [item.__name__ for item, source in zip(_smoke_objects(), sources) if source_mentions(source, "mlflow")]
    assert not offenders, f"tracking-store references in {offenders}"


def check_python39_safe_smoke_cells() -> None:
    try:
        sources = [inspect.getsource(item) for item in _smoke_objects()]
    except (OSError, TypeError) as exc:
        raise CheckSkipped(CHECK_NOT_RUN, f"notebook source is unavailable here: {exc}") from exc
    offenders = [line for source in sources for line in unguarded_union_annotations(textwrap.dedent(source))]
    assert not offenders, f"unguarded X | Y annotations at relative lines {offenders}"


def run_smoke_checks() -> None:
    """Run the BL-009 checks."""
    run_check("B9-CFG", "smoke settings and seed stage", "k_ladder default, override, and invalid values rejected naming the key; smoke_test seed stable",
              "smoke.k_ladder", "BL-010", check_smoke_config)
    run_check("B9-AC2", "sample validity rules", "valid (64, 200) in 0-3 accepted; shape, dtype, mask 4, -1, non-ACGT, count each rejected",
              "check_samples", "BL-034", check_samples_rules)
    run_check("B9-AC3", "oracle outputs must be finite", "NaN, infinity, wrong shape rejected for [64, 3] and [64, 7]; the oracle is named",
              "check_finite", "BL-034", check_finite_rules)
    run_check("B9-AC4", "timing brackets and warm-up", "synchronise around every timed repeat; the warm-up is excluded from the median",
              "median_seconds", "BL-010", check_timing_rules)
    run_check("B9-AC4", "K ladder stops at out-of-memory", "earlier K kept; largest fitting K selected; gpu_oom when the first K fails",
              "run_k_ladder", "BL-010", check_ladder_rules)
    run_check("B9-AC4", "measured overrides from a passing report", "four fields, no drive_sync_seconds; failed or partial reports rejected",
              "to_measured_overrides", "BL-010", check_measured_overrides)
    run_check("B9-AC1", "wrong checkpoint format is named", "a missing ema or loops entry maps to checkpoint_load naming the format",
              "convert_checkpoint_error", "BL-034", check_checkpoint_format)
    run_check("B9-AC1", "parameter device placement", "all cuda:0 accepted; a CPU parameter rejected; the failed run keeps a partial report",
              "check_parameter_devices", "BL-021", check_device_rules)
    run_check("B9-ERR", "no GPU stops before any metric", "no_gpu from preflight; backend untouched; unresolved experiment name stops before a run directory",
              "SmokeError", "BL-034", check_no_gpu_before_metrics)
    run_check("B9-ERR", "non-finite loss and non-fp32 tensors", "loss_nonfinite and precision raised in train_step_ladder with a partial report",
              "SmokeError", "BL-034", check_step_failures)
    run_check("B9-ERR", "invalid samples and oracle outputs", "sample_invalid before the oracles load; oracle_nonfinite names the oracle",
              "SmokeError", "BL-034", check_sample_and_oracle_failures)
    run_check("B9-RUN", "full run against a fake backend", "ten phases pass; report, overrides, printed table, and log record agree",
              "smoke_test.json", "BL-012", check_full_run)
    run_check("B9-LOG", "no path or URL stored", "smoke_test.json and error text hold no path, URL, or home directory; no NaN",
              "smoke_test.json", "NFR-P6", check_report_has_no_leaks)
    run_check("B9-PATCH", "clone and patch state", "missing clone, missing files, and an unpatched legacy root are named",
              "check_patch_state", "BL-004, BL-005", check_patch_state_rules)
    run_check("B9-NOMLFLOW", "no tracking-store call", "BL-009 functions never reference the tracking library",
              "source scan", "BL-011", check_no_tracking_calls_smoke)
    run_check("B9-BL003", "Python 3.9-safe annotations", "no unguarded X | Y annotation in BL-009 cells",
              "source scan", "BL-003", check_python39_safe_smoke_cells)
