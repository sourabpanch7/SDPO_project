"""BL-008 offline checks (notebook cell 21).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import functools
import inspect
import json
import tempfile
import textwrap
import threading
import time
from pathlib import Path

from ..config import (
    field_provenance, load_snapshot, OverrideDomainError, OverrideTypeError, resolve_config, ResolvedConfig,
    Settings,
)
from ..data_assets import ASSET_REASONS, ASSET_STAGE, AssetError, run_data_assets
from ..env_check import EnvCheckError, GIB
from ..ram import (
    _breach_error, _store_ram_outputs, _token_facts, _train_file, format_ram_check, load_gosai_dataset_probe,
    RAM_LOG_FILE_NAME, RAM_LOG_MAX_POINTS, RAM_LOG_SCHEMA_VERSION, RAM_STAGE_LOAD, RAM_TRAIN_FILE_NAME,
    RAM_VARIANT_PINNED, RAM_VARIANT_UPSTREAM, RamSample, RamTracker, read_peak_rss, read_ram_state,
    resolve_loader_modules, run_ram_check, summarize_ram, track_ram,
)
from ..verification import CHECK_NOT_RUN, CheckSkipped, expect_error, run_check, source_mentions
from .data_assets_checks import (
    _assert_asset_error, _csv_bytes, _fixture_seq, _write_fixture, unguarded_union_annotations,
)


MIB = 1024**2
_PROBE_ROWS = 6


class _ScriptedReader:
    """A fake RAM reader: used GiB follow a script, the last value repeats, and chosen calls fail."""

    def __init__(self, used_gib=(2.0,), total_gib=16.0, rss_mib=500, fail_on=()):
        self.used = [int(value * GIB) for value in used_gib]
        self.total = int(total_gib * GIB)
        self.rss = rss_mib * MIB
        self.fail_on = set(fail_on)
        self.calls = 0
        self._lock = threading.Lock()

    def __call__(self):
        with self._lock:
            index = self.calls
            self.calls += 1
        if index in self.fail_on:
            raise EnvCheckError("ram_unavailable", "injected failure")
        used = self.used[min(index, len(self.used) - 1)]
        return self.total, self.total - used, self.rss, "injected"

    def wait_for_calls(self, minimum: int, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_s
        while self.calls < minimum and time.monotonic() < deadline:
            time.sleep(0.005)


def _passed_assets(workspace: str, **override_sections):
    """A config and a passed BL-006 result over the small fixture, so run_ram_check sees real files."""
    overrides = override_sections or None
    config = resolve_config(base_path=Path(workspace, "base"), overrides=overrides, environ={})
    raw = _write_fixture(config.path("data_root"))
    return config, run_data_assets(config, manifest_raw=raw)


def _real_reader_or_skip():
    try:
        total, available, rss, _ = read_ram_state()
    except EnvCheckError as exc:
        raise CheckSkipped(CHECK_NOT_RUN, f"no RAM reader is available: {exc.reason}") from exc
    if rss < 0:
        raise CheckSkipped(CHECK_NOT_RUN, "process RSS is unavailable")
    return total, available


def _touch_pages(block: bytearray) -> None:
    for offset in range(0, len(block), 4096):
        block[offset] = 1


def check_config_ceiling(config: ResolvedConfig) -> None:
    assert config.settings.data_assets.ram_ceiling_gib == 12.0
    override = resolve_config(overrides={"data_assets": {"ram_ceiling_gib": 8}}, environ={})
    assert override.settings.data_assets.ram_ceiling_gib == 8.0
    for bad, error in ((0, OverrideDomainError), ("x", OverrideTypeError), (float("inf"), OverrideDomainError)):
        expect_error(error, "data_assets.ram_ceiling_gib", overrides={"data_assets": {"ram_ceiling_gib": bad}}, environ={})
    assert field_provenance(Settings())["data_assets.ram_ceiling_gib"]["provenance"] == "prd"


def check_asset_error_stage() -> None:
    error = AssetError("ram_budget", RAM_STAGE_LOAD, "system RAM reached 13.00 GiB, ceiling 12.00 GiB", stage=RAM_STAGE_LOAD)
    assert error.stage == RAM_STAGE_LOAD and error.reason == "ram_budget"
    assert str(error).startswith("data_assets [ram_budget] dataset_load: ")
    assert AssetError("missing", "x", "y").stage == ASSET_STAGE and "ram_budget" in ASSET_REASONS


def check_tracker_logs_real_allocation() -> None:
    total, _ = _real_reader_or_skip()
    with track_ram(RAM_STAGE_LOAD, ceiling_bytes=total * 2, read_state=read_ram_state, interval_s=0.02) as tracker:
        block = bytearray(200 * MIB)
        _touch_pages(block)
        time.sleep(0.2)
        del block
    entry, peak = tracker.samples[0].rss_bytes, max(sample.rss_bytes for sample in tracker.samples)
    assert peak - entry >= 150 * MIB, f"peak RSS rose only {(peak - entry) / MIB:.0f} MiB above the entry sample"
    assert len(tracker.samples) >= 3 and tracker.sampler_error is None


def check_noop_log_shape() -> None:
    reader = _ScriptedReader(used_gib=(2.0,))
    with track_ram(RAM_STAGE_LOAD, ceiling_bytes=12 * GIB, read_state=reader) as tracker:
        pass
    assert len(tracker.samples) >= 2, "a no-op block must still log an entry and an exit sample"
    with tempfile.TemporaryDirectory() as workspace:
        config, assets = _passed_assets(workspace)
        result = run_ram_check(config, assets, load=lambda path: {"variant": "injected"}, read_state=_ScriptedReader())
        stored = load_snapshot(result["log_path"])
        expected = {"schema_version", "stage", "load", "variant", "ceiling_gib", "ram_total_bytes", "baseline", "peak",
                    "retained_rss_bytes", "headroom_gib", "source", "interval_seconds", "samples", "status", "seconds"}
        assert expected <= set(stored), sorted(expected - set(stored))
        assert stored["schema_version"] == RAM_LOG_SCHEMA_VERSION and stored["status"] == "pass"
        assert len(stored["samples"]) >= 2 and all(len(row) == 3 for row in stored["samples"])
        assert "dataset_load" in format_ram_check(result) and "GiB" in format_ram_check(result)


def check_below_ceiling_passes() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        config, assets = _passed_assets(workspace)
        reader = _ScriptedReader(used_gib=(2.0, 2.0, 3.0, 4.0), total_gib=16.0)
        result = run_ram_check(
            config, assets, load=lambda path: reader.wait_for_calls(8) or {"variant": "injected"}, read_state=reader,
            interval_s=0.01,
        )
        assert result["status"] == "pass" and result["ceiling_gib"] == 12.0
        assert result["peak"]["used_bytes"] == 4 * GIB and abs(result["headroom_gib"] - 8.0) < 1e-6, result["headroom_gib"]
        stored = load_snapshot(result["report_path"])
        assert stored["ram"]["status"] == "pass" and stored["ram"]["headroom_gib"] == result["headroom_gib"]
        assert "headroom 8.00 GiB" in format_ram_check(result)
        assert "proxy for upstream class" in format_ram_check({**result, "variant": RAM_VARIANT_PINNED})


def check_real_breach() -> None:
    total, available = _real_reader_or_skip()
    ceiling = total - available + 100 * MIB
    if ceiling + 400 * MIB >= total:
        raise CheckSkipped(CHECK_NOT_RUN, "too little free RAM to stage a real breach safely")
    try:
        with track_ram(RAM_STAGE_LOAD, ceiling_bytes=ceiling, read_state=read_ram_state, interval_s=0.02):
            block = bytearray(300 * MIB)
            _touch_pages(block)
            for _ in range(150):
                time.sleep(0.02)
    except AssetError as exc:
        assert exc.reason == "ram_budget" and exc.stage == RAM_STAGE_LOAD, (exc.reason, exc.stage)
        return
    raise AssetError("ram_budget", RAM_STAGE_LOAD, "no breach was raised by a real 300 MiB allocation")


def check_injected_breach_names_stage() -> None:
    reader = _ScriptedReader(used_gib=(2.0, 2.0, 13.0), total_gib=16.0)
    try:
        with track_ram(RAM_STAGE_LOAD, ceiling_bytes=12 * GIB, read_state=reader, interval_s=0.01):
            for _ in range(200):
                time.sleep(0.01)
    except AssetError as exc:
        text = str(exc)
        assert exc.reason == "ram_budget" and exc.stage == RAM_STAGE_LOAD
        assert RAM_STAGE_LOAD in text and "13.00 GiB" in text and "12.00 GiB" in text, text
        assert "://" not in text and str(Path.home()) not in text and "\\" not in text and "/" not in text
    else:
        raise AssertionError("no ram_budget error was raised above the ceiling")
    assert not [t for t in threading.enumerate() if t.name == "ram-sampler"], "sampler thread leaked"
    with tempfile.TemporaryDirectory() as workspace:
        config, assets = _passed_assets(workspace, data_assets={"ram_ceiling_gib": 8})
        late = _ScriptedReader(used_gib=(2.0, 2.0, 9.0), total_gib=32.0)
        failure = _assert_asset_error(
            "ram_budget", lambda: run_ram_check(config, assets, load=lambda path: late.wait_for_calls(8), read_state=late, interval_s=0.01)
        )
        assert failure.stage == RAM_STAGE_LOAD
        stored = load_snapshot(assets["report_path"].with_name(RAM_LOG_FILE_NAME))
        assert stored["status"] == "fail" and stored["failure"]["reason"] == "ram_budget"
        assert stored["failure"]["stage"] == RAM_STAGE_LOAD and load_snapshot(assets["report_path"])["ram"]["status"] == "fail"


def check_low_ram_before_load() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        config, assets = _passed_assets(workspace)
        calls: list = []
        low = _ScriptedReader(used_gib=(12.0,), total_gib=16.0)
        failure = _assert_asset_error(
            "ram_budget", lambda: run_ram_check(config, assets, load=lambda path: calls.append(path), read_state=low)
        )
        assert failure.stage == RAM_STAGE_LOAD and "before the load" in str(failure)
        assert not calls, "the load ran although free RAM was below the minimum"
        stored = load_snapshot(assets["report_path"].with_name(RAM_LOG_FILE_NAME))
        assert stored["status"] == "fail" and stored["failure"]["stage"] == RAM_STAGE_LOAD


def check_reader_failures() -> None:
    before = {thread.ident for thread in threading.enumerate()}
    try:
        with track_ram(RAM_STAGE_LOAD, ceiling_bytes=12 * GIB, read_state=_ScriptedReader(fail_on=(0,))):
            raise AssertionError("the block ran although the reader failed at entry")
    except EnvCheckError as exc:
        assert exc.reason == "ram_unavailable"
    transient = _ScriptedReader(fail_on=(1,))
    with track_ram(RAM_STAGE_LOAD, ceiling_bytes=12 * GIB, read_state=transient, interval_s=0.01) as tracker:
        transient.wait_for_calls(2)
        time.sleep(0.05)
    assert isinstance(tracker.sampler_error, EnvCheckError) and len(tracker.samples) >= 2
    persistent = _ScriptedReader()
    persistent.fail_on = set(range(1, 10_000))
    try:
        with track_ram(RAM_STAGE_LOAD, ceiling_bytes=12 * GIB, read_state=persistent, interval_s=0.01):
            persistent.wait_for_calls(2)
    except EnvCheckError as exc:
        assert exc.reason == "ram_unavailable"
    else:
        raise AssertionError("an unreadable exit sample must raise ram_unavailable")
    assert {thread.ident for thread in threading.enumerate()} <= before, "a sampler thread leaked"


def check_argument_validation() -> None:
    for kwargs in ({"interval_s": 0}, {"interval_s": -1}, {"interval_s": float("nan")}, {"ceiling_bytes": 0},
                   {"ceiling_bytes": -5}, {"ceiling_bytes": True}):
        arguments = {"ceiling_bytes": 12 * GIB, "read_state": _ScriptedReader(), **kwargs}
        try:
            with track_ram(RAM_STAGE_LOAD, **arguments):
                pass
        except ValueError:
            continue
        raise AssertionError(f"{kwargs} was accepted")
    sample = RamSample(0.0, 1, 1)
    for bad in ([], [RamSample(-1.0, 1, 1)], [RamSample(0.0, 1, -1)], [RamSample(float("nan"), 1, 1)]):
        try:
            summarize_ram(bad, ceiling_bytes=GIB, total_bytes=GIB, source="x", interval_s=0.1)
        except ValueError:
            continue
        raise AssertionError(f"{bad} was accepted")
    try:
        summarize_ram([sample], ceiling_bytes=0, total_bytes=GIB, source="x", interval_s=0.1)
    except ValueError:
        return
    raise AssertionError("a zero ceiling was accepted")


def check_user_interrupt_and_body_errors() -> None:
    try:
        with track_ram(RAM_STAGE_LOAD, ceiling_bytes=12 * GIB, read_state=_ScriptedReader()):
            raise KeyboardInterrupt
    except KeyboardInterrupt:
        pass
    except AssetError as exc:
        raise AssertionError(f"a user interrupt was converted: {exc}") from exc
    else:
        raise AssertionError("the user interrupt was swallowed")
    reader = _ScriptedReader(used_gib=(2.0, 13.0), total_gib=16.0)
    try:
        with track_ram(RAM_STAGE_LOAD, ceiling_bytes=12 * GIB, read_state=reader, interval_s=0.01, interrupt=False):
            reader.wait_for_calls(4)
            raise ZeroDivisionError("body failure")
    except ZeroDivisionError:
        return
    raise AssertionError("a real body error must propagate unchanged, even when a breach was recorded")


def check_summary_downsampling() -> None:
    samples = [RamSample(index * 0.1, 100 + index, 1000 + (5000 + index if index == 321 else index)) for index in range(1000)]
    summary = summarize_ram(samples, ceiling_bytes=10_000, total_bytes=20_000, source="x", interval_s=0.1)
    kept = summary["samples"]
    assert len(kept) <= RAM_LOG_MAX_POINTS and summary["sample_count"] == 1000
    assert kept[0][0] == 0.0 and kept[-1][2] == samples[-1].used_bytes
    assert any(row[2] == 6321 for row in kept) and summary["peak"]["used_bytes"] == 6321
    assert summary["retained_rss_bytes"] == samples[-1].rss_bytes and summary["status"] == "pass"
    assert summarize_ram(samples, ceiling_bytes=6000, total_bytes=20_000, source="x", interval_s=0.1)["status"] == "fail"


def check_log_has_no_leaks() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        config, assets = _passed_assets(workspace)
        result = run_ram_check(config, assets, load=lambda path: {"variant": "injected"}, read_state=_ScriptedReader())
        for path in (result["log_path"], result["report_path"]):
            text = path.read_text(encoding="utf-8")
            for forbidden in ("://", workspace, json.dumps(workspace)[1:-1], str(Path.home())):
                assert forbidden not in text, f"'{forbidden}' leaked into {path.name}"
            assert not path.with_name(path.name + ".tmp").exists()
        text = format_ram_check(result)
        assert workspace not in text and "://" not in text


def _fixture_csv(directory: str) -> Path:
    path = Path(directory, RAM_TRAIN_FILE_NAME)
    rows = [[index, _fixture_seq(index, 200), 0.1, 0.2, 0.3] for index in range(_PROBE_ROWS)]
    path.write_bytes(_csv_bytes(["", "seq", "hepg2", "k562", "sknsh"], rows))
    return path


def check_probe_on_fixture() -> None:
    modules = resolve_loader_modules()
    with tempfile.TemporaryDirectory() as workspace:
        facts = load_gosai_dataset_probe(_fixture_csv(workspace), loader_modules=modules)
    assert facts["variant"] == RAM_VARIANT_PINNED and facts["seqs_shape"] == (_PROBE_ROWS, 200), facts
    assert 0 <= facts["token_min"] and facts["token_max"] <= 3 and facts["classes_shape"] == (_PROBE_ROWS, 3)
    assert facts["seconds"] >= 0 and str(workspace) not in json.dumps(facts, default=str)


def check_probe_injected_variants() -> None:
    import numpy

    class StubDataset:
        seqs = numpy.zeros((4, 200), dtype="int64")
        clss = numpy.zeros((4, 3))

    facts = load_gosai_dataset_probe(Path("unused.csv"), upstream_class=StubDataset)
    assert facts["variant"] == RAM_VARIANT_UPSTREAM and facts["seqs_shape"] == (4, 200) and facts["token_max"] == 0

    class BadDataset(StubDataset):
        seqs = numpy.full((4, 200), 7, dtype="int64")

    _assert_asset_error("alphabet", lambda: load_gosai_dataset_probe(Path("unused.csv"), upstream_class=BadDataset))

    def missing_torch(name):
        raise ImportError(f"no module named {name}", name=name)

    try:
        resolve_loader_modules(import_module=missing_torch)
    except CheckSkipped as skipped:
        assert skipped.status == CHECK_NOT_RUN and "torch is not installed" in str(skipped)
    else:
        raise AssertionError("a missing torch must report NOT RUN, never PASS")


def check_no_tracking_calls() -> None:
    objects = [read_ram_state, read_peak_rss, RamTracker, track_ram, summarize_ram, resolve_loader_modules,
               load_gosai_dataset_probe, run_ram_check, format_ram_check, _store_ram_outputs, _train_file, _breach_error]
    try:
        sources = [inspect.getsource(item) for item in objects]
    except (OSError, TypeError) as exc:
        raise CheckSkipped(CHECK_NOT_RUN, f"notebook source is unavailable here: {exc}") from exc
    offenders = [item.__name__ for item, source in zip(objects, sources) if source_mentions(source, "mlflow")]
    assert not offenders, f"tracking-store references in {offenders}"


def check_python39_safe_ram_cells() -> None:
    objects = [RamSample, read_ram_state, read_peak_rss, RamTracker, track_ram, summarize_ram, resolve_loader_modules,
               _token_facts, load_gosai_dataset_probe, run_ram_check, format_ram_check, _store_ram_outputs]
    try:
        sources = [inspect.getsource(item) for item in objects]
    except (OSError, TypeError) as exc:
        raise CheckSkipped(CHECK_NOT_RUN, f"notebook source is unavailable here: {exc}") from exc
    offenders = [line for source in sources for line in unguarded_union_annotations(textwrap.dedent(source))]
    assert not offenders, f"unguarded X | Y annotations at relative lines {offenders}"


def run_ram_checks(config: ResolvedConfig) -> None:
    """Run the BL-008 checks."""
    run_check("B8-CFG", "ram ceiling setting", "default 12.0; override 8; 0, 'x', inf rejected naming the key",
              "data_assets.ram_ceiling_gib", "BL-009, BL-019", functools.partial(check_config_ceiling, config))
    run_check("B8-AC3", "asset error carries the stage", "ram_budget accepted; .stage readable; old errors unchanged",
              "AssetError", "BL-018", check_asset_error_stage)
    run_check("B8-AC1", "tracker logs a real allocation", "a 200 MiB allocation raises peak RSS by at least 150 MiB",
              "RamSample list", "BL-034", check_tracker_logs_real_allocation)
    run_check("B8-AC1", "no-op load log shape", "two or more samples; ram_log.json holds the documented keys",
              "ram_log.json", "BL-012", check_noop_log_shape)
    run_check("B8-AC2", "below the ceiling passes", "injected reader below 12 GiB passes; headroom reported",
              "ram_log.json", "BL-034", check_below_ceiling_passes)
    run_check("B8-AC3", "real breach raises", "300 MiB allocation above a tight ceiling raises ram_budget for dataset_load",
              "AssetError", "BL-034", check_real_breach)
    run_check("B8-AC3", "injected breach names the stage", "message holds stage and two GiB values only; fail log written; no thread leak",
              "AssetError", "BL-018", check_injected_breach_names_stage)
    run_check("B8-AC3", "low RAM before the load", "ram_budget raised before the load callable runs",
              "AssetError", "BL-018", check_low_ram_before_load)
    run_check("B8-ERR", "reader failures", "ram_unavailable at entry and exit; a mid-run failure lands in sampler_error; no leak",
              "EnvCheckError", "BL-034", check_reader_failures)
    run_check("B8-ERR", "argument validation", "non-positive or non-finite interval and ceiling raise ValueError",
              "ValueError", "BL-034", check_argument_validation)
    run_check("B8-ERR", "interrupts and body errors", "a user interrupt and a body error propagate unchanged",
              "KeyboardInterrupt", "BL-034", check_user_interrupt_and_body_errors)
    run_check("B8-LOG", "summary and downsampling", "at most 200 points keep first, peak, and last",
              "summarize_ram", "BL-012", check_summary_downsampling)
    run_check("B8-LOG", "no path or URL stored", "ram_log.json, data_assets.json, and the printed block hold none",
              "ram_log.json", "NFR-P6", check_log_has_no_leaks)
    run_check("B8-BL006", "load probe on a fixture", "seqs_shape (rows, 200); tokens 0 to 3; NOT RUN without torch or pandas",
              "load facts", "BL-034", check_probe_on_fixture)
    run_check("B8-BL006", "load probe variants", "upstream_class runs; bad tokens raise alphabet; missing torch is NOT RUN",
              "load facts", "BL-034", check_probe_injected_variants)
    run_check("B8-NOMLFLOW", "no tracking-store call", "BL-008 functions never reference the tracking library",
              "source scan", "BL-011", check_no_tracking_calls)
    run_check("B8-BL003", "Python 3.9-safe annotations", "no unguarded X | Y annotation in BL-008 cells",
              "scan result", "BL-003", check_python39_safe_ram_cells)
