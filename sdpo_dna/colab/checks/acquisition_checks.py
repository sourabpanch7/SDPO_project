"""BL-007 offline checks against a local HTTP server (notebook cell 18).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import contextlib
import http.server
import importlib.metadata
import inspect
import json
import os
import re
import shutil
import socket
import struct
import sys
import tempfile
import textwrap
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

from ..acquisition import (
    _copy_member, _drive_file_id, _fetch_range, _retry_wait, _safe_target, ACQUIRE_FILE_NAME,
    acquire_package, ACQUIRE_SCHEMA_VERSION, check_disk, download_with_resume, extract_members,
    finish_acquisition, format_acquisition, host_class, MANUAL_ACTIONS, MANUAL_STEPS_TEXT,
    MAX_MANUAL_ACTIONS, PACKAGE_SOURCE, PackageSource, plan_sources, probe_package, required_bytes,
    safe_reason, SourceUnavailable, StagedPackage,
)
from ..config import load_snapshot, resolve_config, ResolvedConfig
from ..data_assets import _asset_file, ASSET_REASONS, AssetError, CRC32_PATTERN, parse_manifest, verify_assets
from ..verification import CHECK_NOT_RUN, CheckSkipped, run_check, RUN_MANIFEST
from .data_assets_checks import (
    _assert_asset_error, _flip_first_byte, _rel, _write_fixture, unguarded_union_annotations,
)
from .env_checks import DiskUsage


FIXTURE_ETAG = "fixtureetag"
FAST_OPTIONS = {"chunk_bytes": 4096, "backoff_seconds": 0.0}


class _FixtureState:
    def __init__(self, payload: bytes, mode: str = "ok", etag: str = FIXTURE_ETAG) -> None:
        self.payload, self.mode, self.etag = payload, mode, etag
        self.requests: list = []
        self.truncated = False


def _fixture_handler(state: _FixtureState):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            return

        def _reply(self, status: int, headers=()):
            self.send_response(status)
            for name, value in headers:
                self.send_header(name, value)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _content(self):
            payload, total = state.payload, len(state.payload)
            start, end, partial = 0, total - 1, False
            spec = self.headers.get("Range")
            if spec and state.mode != "ignore_range":
                found = re.fullmatch(r"bytes=(\d+)-(\d*)", spec)
                if found:
                    start = int(found.group(1))
                    end = min(int(found.group(2)) if found.group(2) else total - 1, total - 1)
                    partial = True
                if start >= total:
                    return self._reply(416, [("Content-Range", f"bytes */{total}")])
            body = payload[start : end + 1]
            self.send_response(206 if partial else 200)
            for name, value in (("ETag", state.etag), ("Accept-Ranges", "bytes"), ("Content-Length", str(len(body)))):
                self.send_header(name, value)
            if partial:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.end_headers()
            if state.mode == "truncate_once" and not state.truncated and len(body) > 1:
                state.truncated = True
                self.wfile.write(body[: len(body) // 2])
                self.wfile.flush()
                self.close_connection = True
                return
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            state.requests.append((path, self.headers.get("Range")))
            try:
                if path == "/share":
                    if state.mode in ("status_403", "status_404", "status_429"):
                        code = int(state.mode[-3:])
                        return self._reply(code, [("Retry-After", "1")] if code == 429 else [])
                    return self._reply(302, [("Location", "/content/tok-SECRET-123")])
                if path.startswith("/content/"):
                    return self._content()
                return self._reply(404)
            except OSError:
                self.close_connection = True

    return Handler


@contextlib.contextmanager
def _fixture_server(payload: bytes, mode: str = "ok", etag: str = FIXTURE_ETAG):
    state = _FixtureState(payload, mode, etag)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _fixture_handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield state, server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _localized_opener(port: int):
    """Send every request to the local fixture while keeping the headers, so no real host is contacted."""
    director = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def opener(request, timeout=None):
        local = urllib.request.Request(f"http://127.0.0.1:{port}/share", headers=dict(request.header_items()))
        return director.open(local, timeout=timeout)

    return opener


def _forbidden_opener(request, timeout=None):
    raise AssertionError("the network was used")


def _test_source(**changes) -> PackageSource:
    return PackageSource(**{**PACKAGE_SOURCE, "etag": FIXTURE_ETAG, **changes})


def _fast_options(sleeps: Optional[list] = None, free_bytes: int = 10**12) -> dict:
    return {
        **FAST_OPTIONS,
        "sleep": (lambda seconds: None) if sleeps is None else sleeps.append,
        "disk_usage": lambda path: DiskUsage(free_bytes, 0, free_bytes),
    }


def _make_package(workspace: Path, *, drop: Optional[str] = None, extra_names: tuple = ()) -> tuple:
    """Build a small stored zip of the six fixture files under data_and_model/ and return (raw_manifest, zip_path)."""
    stage = Path(workspace, "stage")
    raw = _write_fixture(stage)
    zip_path = Path(workspace, "package", "DRAKES_data.zip")
    zip_path.parent.mkdir(parents=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as archive:
        for asset in raw["assets"]:
            if asset["role"] != drop:
                archive.writestr("data_and_model/" + asset["rel_path"], _asset_file(stage, asset["rel_path"]).read_bytes())
        archive.writestr("data_and_model/protein_data/extra.bin", b"x" * 10)
        archive.writestr("__MACOSX/data_and_model/._extra", b"y")
        for name in extra_names:
            archive.writestr(name, b"z")
    raw["zip_size_bytes"] = zip_path.stat().st_size
    return raw, zip_path


def _flip_zip_member_byte(zip_path: Path, member: str) -> None:
    with zipfile.ZipFile(zip_path) as archive:
        offset = archive.getinfo(member).header_offset
    with zip_path.open("r+b") as handle:
        handle.seek(offset + 26)
        name_length, extra_length = struct.unpack("<HH", handle.read(4))
        handle.seek(offset + 30 + name_length + extra_length)
        value = handle.read(1)
        handle.seek(-1, 1)
        handle.write(bytes([value[0] ^ 0x01]))


def _stage_on_drive(workspace: Path, zip_path: Path) -> str:
    mount = Path(workspace, "drive")
    target = mount / "MyDrive" / "sdpo_dna_colab" / "DRAKES_data.zip"
    target.parent.mkdir(parents=True)
    shutil.copyfile(zip_path, target)
    return str(mount)


def _workspace_config(workspace: str) -> ResolvedConfig:
    return resolve_config(base_path=Path(workspace, "base"), environ={})


def _no_part_files(base: Path) -> None:
    leftovers = [path.name for path in base.rglob("*.part")]
    assert not leftovers, f"partial files left behind: {leftovers}"


def _assert_no_leaks(text: str, workspace: str) -> None:
    for forbidden in ("://", "rlkey", "tok-SECRET", workspace, json.dumps(workspace)[1:-1], str(Path.home())):
        assert forbidden not in text, f"'{forbidden}' leaked into the output"


def check_reasons_extended() -> None:
    for reason in ("download_failed", "package_size", "package_unreadable", "member_missing", "member_crc", "no_source", "disk_space"):
        assert reason in ASSET_REASONS and AssetError(reason, "<package>", "x").reason == reason
    try:
        AssetError("not_a_reason", "<package>", "x")
    except ValueError:
        return
    raise AssertionError("an unknown reason was accepted")


def check_package_source_validation() -> None:
    source = PackageSource(**PACKAGE_SOURCE)
    assert source.etag == "1728258360437076d" and "rlkey" not in repr(source)
    bad = {
        "http url": {"share_url": PACKAGE_SOURCE["share_url"].replace("https://", "http://")},
        "off-list host": {"share_url": "https://example.com/x.zip"},
        "userinfo": {"share_url": "https://user:pw@www.dropbox.com/x.zip"},
        "empty etag": {"etag": " "},
        "parent path": {"drive_zip_rel_path": "../x.zip"},
        "absolute drive dir": {"drive_project_dir": "/MyDrive"},
        "nested local name": {"local_zip_name": "a/b.zip"},
        "bad drive link": {"drive_link": "https://example.com/d/" + "a" * 30},
        "non-bool flag": {"keep_package_zip": "yes"},
    }
    for label, change in bad.items():
        try:
            _assert_asset_error("manifest_invalid", lambda: PackageSource(**{**PACKAGE_SOURCE, **change}))
        except AssertionError as exc:
            raise AssertionError(f"{label}: {exc}") from exc
    assert PackageSource(**{**PACKAGE_SOURCE, "drive_link": "https://drive.google.com/file/d/" + "a" * 30 + "/view"}).drive_link
    assert _drive_file_id("a" * 30) == "a" * 30 and _drive_file_id("short") is None


def check_helpers_hide_urls() -> None:
    url = "https://dl.dropboxusercontent.com/cd/0/get/TOKEN123/file?rlkey=SECRETKEY&dl=1"
    assert host_class(url) == "dl.dropboxusercontent.com" and host_class("not a url") == "unknown"
    cases = [
        (urllib.error.HTTPError(url, 403, "Forbidden", {}, None), "http_403"),
        (urllib.error.URLError(ConnectionResetError(url)), "connection_reset"),
        (urllib.error.URLError(socket.timeout(url)), "timeout"),
        (TimeoutError(url), "timeout"),
        (http.client.IncompleteRead(b"x"), "short_read"),
        (OSError(url), "os_error"),
    ]
    for exc, expected in cases:
        reason = safe_reason(exc)
        assert reason == expected, f"{type(exc).__name__} mapped to {reason}"
        assert "TOKEN123" not in reason and "SECRETKEY" not in reason and "://" not in reason
    try:
        SourceUnavailable(url)
    except ValueError:
        return
    raise AssertionError("SourceUnavailable accepted free text")


def check_download_completes() -> None:
    """B7-AC1: the dropbox branch downloads, extracts exactly six members, and BL-006 verification accepts them."""
    with tempfile.TemporaryDirectory() as workspace:
        raw, zip_path = _make_package(Path(workspace))
        config = _workspace_config(workspace)
        payload = zip_path.read_bytes()
        with _fixture_server(payload) as (state, port):
            result = acquire_package(
                config, source=_test_source(), manifest_raw=raw, opener=_localized_opener(port), **_fast_options()
            )
        assert result["source"] == "dropbox" and result["status"] == "pass"
        assert result["zip_size_bytes_observed"] == len(payload) == result["zip_size_bytes_expected"]
        assert result["etag_match"] is True and result["final_host_class"] == "127.0.0.1"
        assert result["bytes_downloaded"] == len(payload) and result["attempts"] == 1
        root = config.path("data_root")
        assert set(verify_assets(root, parse_manifest(raw))) == {asset["rel_path"] for asset in raw["assets"]}
        assert not (root / "protein_data").exists(), "an unlisted member was extracted"
        assert len(result["crc32_by_member"]) == 6
        assert result["local_zip_path"].read_bytes() == payload
        _no_part_files(config.base_path)
        assert any(range_header == "bytes=0-0" for _, range_header in state.requests), "no probe was sent"


def check_resume_after_truncation() -> None:
    """B7-AC1: a truncated first response resumes from the .part size and completes with the right bytes."""
    with tempfile.TemporaryDirectory() as workspace:
        payload = os.urandom(200_000)
        destination = Path(workspace, "dl")
        with _fixture_server(payload, "truncate_once") as (state, port):
            result = download_with_resume(
                "https://www.dropbox.com/scl/fi/x/DRAKES_data.zip?dl=1",
                destination,
                "DRAKES_data.zip",
                len(payload),
                opener=_localized_opener(port),
                **_fast_options(),
            )
        assert result["attempts"] == 2, result
        assert (destination / "DRAKES_data.zip").read_bytes() == payload
        resumed = [r for _, r in state.requests if r and r != "bytes=0-" and r != "bytes=0-0"]
        assert resumed and int(resumed[0][len("bytes=") : -1]) > 0, state.requests
        assert not (destination / "DRAKES_data.zip.part").exists()


def check_range_ignored_restarts() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        payload = os.urandom(50_000)
        destination = Path(workspace, "dl")
        destination.mkdir()
        (destination / "DRAKES_data.zip.part").write_bytes(b"stale-bytes")
        with _fixture_server(payload, "ignore_range") as (state, port):
            download_with_resume(
                "https://www.dropbox.com/scl/fi/x/DRAKES_data.zip?dl=1", destination, "DRAKES_data.zip", len(payload),
                opener=_localized_opener(port), **_fast_options(),
            )
        assert (destination / "DRAKES_data.zip").read_bytes() == payload


def check_forbidden_falls_through() -> None:
    """B7-AC2: a 403 from Dropbox falls through to a Drive-staged zip without a prompt or a code edit."""
    with tempfile.TemporaryDirectory() as workspace:
        raw, zip_path = _make_package(Path(workspace))
        drive = _stage_on_drive(Path(workspace), zip_path)
        config = _workspace_config(workspace)
        with _fixture_server(zip_path.read_bytes(), "status_403") as (state, port):
            result = acquire_package(
                config, source=_test_source(), manifest_raw=raw, opener=_localized_opener(port), drive_mount_root=drive,
                **_fast_options(),
            )
        assert result["source"] == "drive_file" and result["local_zip_path"] is None and result["zip_kept"] is False
        assert "dropbox: http_403" in result["notes"], result["notes"]
        assert not (config.base_path / "DRAKES_data.zip").exists(), "the Drive zip was copied locally"
        verify_assets(config.path("data_root"), parse_manifest(raw))


def check_throttled_falls_through() -> None:
    """B7-AC2: a 429 waits once for Retry-After, then falls through."""
    with tempfile.TemporaryDirectory() as workspace:
        raw, zip_path = _make_package(Path(workspace))
        drive = _stage_on_drive(Path(workspace), zip_path)
        sleeps: list = []
        with _fixture_server(zip_path.read_bytes(), "status_429") as (state, port):
            result = acquire_package(
                _workspace_config(workspace), source=_test_source(), manifest_raw=raw, opener=_localized_opener(port),
                drive_mount_root=drive, **_fast_options(sleeps),
            )
        assert result["source"] == "drive_file" and "dropbox: http_429" in result["notes"], result["notes"]
        assert sleeps == [1.0], f"expected one Retry-After wait, saw {sleeps}"


def check_local_zip_used() -> None:
    """B7-AC2: a zip placed in BASE_PATH is used with zero requests; a wrong-size zip is an error."""
    with tempfile.TemporaryDirectory() as workspace:
        raw, zip_path = _make_package(Path(workspace))
        config = _workspace_config(workspace)
        config.base_path.mkdir(parents=True)
        shutil.copyfile(zip_path, config.base_path / "DRAKES_data.zip")
        result = acquire_package(config, source=_test_source(), manifest_raw=raw, opener=_forbidden_opener, **_fast_options())
        assert result["source"] == "local_zip" and result["zip_kept"] is True
        verify_assets(config.path("data_root"), parse_manifest(raw))
    with tempfile.TemporaryDirectory() as workspace:
        raw, zip_path = _make_package(Path(workspace))
        config = _workspace_config(workspace)
        config.base_path.mkdir(parents=True)
        (config.base_path / "DRAKES_data.zip").write_bytes(zip_path.read_bytes() + b"x")
        _assert_asset_error(
            "package_size",
            lambda: acquire_package(config, source=_test_source(), manifest_raw=raw, opener=_forbidden_opener, **_fast_options()),
        )


def check_no_source_raises() -> None:
    """B7-AC2: with nothing available, no_source carries the manual steps and no URL, and nothing prompts."""
    with tempfile.TemporaryDirectory() as workspace:
        raw, zip_path = _make_package(Path(workspace))
        config = _workspace_config(workspace)
        with _fixture_server(zip_path.read_bytes(), "status_403") as (state, port):
            error = _assert_asset_error(
                "no_source",
                lambda: acquire_package(
                    config, source=_test_source(), manifest_raw=raw, opener=_localized_opener(port),
                    drive_mount_root=str(Path(workspace, "no_drive")), **_fast_options(),
                ),
            )
        text = str(error)
        assert "DRAKES_data.zip" in text and "Drive project folder" in text and "drive_link" in text
        assert "dropbox: http_403" in text and "drive_file: drive_not_mounted" in text
        _assert_no_leaks(text, workspace)
        failed = next(config.path("outputs").glob("data_assets-acquire-*/acquisition.json"))
        stored = json.loads(failed.read_text(encoding="utf-8"))
        assert stored["status"] == "fail" and stored["failure"]["reason"] == "no_source"
        assert RUN_MANIFEST[-1]["status"] == "failed"
        _assert_no_leaks(failed.read_text(encoding="utf-8"), workspace)


def check_already_present_makes_no_requests() -> None:
    """B7-AC2: a present, correctly sized package makes zero requests and still writes a record."""
    with tempfile.TemporaryDirectory() as workspace:
        config = _workspace_config(workspace)
        raw = _write_fixture(config.path("data_root"))
        with _fixture_server(b"unused") as (state, port):
            result = acquire_package(
                config, source=_test_source(), manifest_raw=raw, opener=_localized_opener(port), **_fast_options()
            )
        assert state.requests == [], state.requests
        assert result["source"] == "already_present" and len(result["member_sizes_observed"]) == 6
        assert result["record_path"].is_file()


def check_hash_mismatch_never_redownloads() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        config = _workspace_config(workspace)
        raw = _write_fixture(config.path("data_root"))
        _flip_first_byte(_asset_file(config.path("data_root"), _rel("pretrained")))
        result = acquire_package(config, source=_test_source(), manifest_raw=raw, opener=_forbidden_opener, **_fast_options())
        assert result["source"] == "already_present"
        _assert_asset_error("checksum_mismatch", lambda: verify_assets(config.path("data_root"), parse_manifest(raw)))


def check_wrong_total_size_rejected() -> None:
    """B7-AC3: a different total raises package_size after the probe and before any download."""
    with tempfile.TemporaryDirectory() as workspace:
        raw, zip_path = _make_package(Path(workspace))
        raw["zip_size_bytes"] += 7
        config = _workspace_config(workspace)
        with _fixture_server(zip_path.read_bytes()) as (state, port):
            _assert_asset_error(
                "package_size",
                lambda: acquire_package(
                    config, source=_test_source(), manifest_raw=raw, opener=_localized_opener(port), **_fast_options()
                ),
            )
        assert all(range_header == "bytes=0-0" for path, range_header in state.requests if path.startswith("/content/"))
        assert not (config.base_path / "DRAKES_data.zip.part").exists() and not config.path("data_root").exists()


def check_bad_crc_rejected() -> None:
    """B7-AC3: a flipped stored byte raises member_crc with no partial file; a wrong manifest CRC fails before any write."""
    with tempfile.TemporaryDirectory() as workspace:
        raw, zip_path = _make_package(Path(workspace))
        _flip_zip_member_byte(zip_path, "data_and_model/" + _rel("pretrained"))
        config = _workspace_config(workspace)
        config.base_path.mkdir(parents=True)
        shutil.copyfile(zip_path, config.base_path / "DRAKES_data.zip")
        _assert_asset_error(
            "member_crc",
            lambda: acquire_package(config, source=_test_source(), manifest_raw=raw, opener=_forbidden_opener, **_fast_options()),
            _rel("pretrained"),
        )
        _no_part_files(config.base_path)
    with tempfile.TemporaryDirectory() as workspace:
        raw, zip_path = _make_package(Path(workspace))
        raw["assets"][0]["zip_crc32"] = "00000000"
        config = _workspace_config(workspace)
        config.base_path.mkdir(parents=True)
        shutil.copyfile(zip_path, config.base_path / "DRAKES_data.zip")
        _assert_asset_error(
            "member_crc",
            lambda: acquire_package(config, source=_test_source(), manifest_raw=raw, opener=_forbidden_opener, **_fast_options()),
        )
        assert not config.path("data_root").exists(), "a member was written before the CRC check"


def check_missing_member_rejected() -> None:
    """B7-AC3: a zip without one asset raises member_missing and writes nothing."""
    with tempfile.TemporaryDirectory() as workspace:
        raw, zip_path = _make_package(Path(workspace), drop="atac_oracle")
        config = _workspace_config(workspace)
        config.base_path.mkdir(parents=True)
        shutil.copyfile(zip_path, config.base_path / "DRAKES_data.zip")
        _assert_asset_error(
            "member_missing",
            lambda: acquire_package(config, source=_test_source(), manifest_raw=raw, opener=_forbidden_opener, **_fast_options()),
            _rel("atac_oracle"),
        )
        assert not config.path("data_root").exists()


def check_traversal_member_rejected() -> None:
    """B7-AC3: a ../ or absolute member name is rejected with a fixed message and nothing escapes the data root."""
    with tempfile.TemporaryDirectory() as workspace:
        raw, zip_path = _make_package(Path(workspace), extra_names=("../escape.bin",))
        config = _workspace_config(workspace)
        config.base_path.mkdir(parents=True)
        shutil.copyfile(zip_path, config.base_path / "DRAKES_data.zip")
        error = _assert_asset_error(
            "member_missing",
            lambda: acquire_package(config, source=_test_source(), manifest_raw=raw, opener=_forbidden_opener, **_fast_options()),
        )
        assert "unsafe" in str(error)
        assert not Path(workspace, "escape.bin").exists() and not config.path("data_root").exists()
        root = config.path("data_root")
        for name in ("data_and_model/../x", "/abs/x", "C:\\x", "data_and_model\\..\\x"):
            _assert_asset_error("member_missing", lambda: _safe_target(config.base_path, root, name))


def check_wrong_member_size_rejected() -> None:
    """B7-AC3: a member whose size differs from the manifest is rejected before any write."""
    with tempfile.TemporaryDirectory() as workspace:
        raw, zip_path = _make_package(Path(workspace))
        raw["assets"][2]["size"] += 1
        config = _workspace_config(workspace)
        config.base_path.mkdir(parents=True)
        shutil.copyfile(zip_path, config.base_path / "DRAKES_data.zip")
        _assert_asset_error(
            "size_mismatch",
            lambda: acquire_package(config, source=_test_source(), manifest_raw=raw, opener=_forbidden_opener, **_fast_options()),
            raw["assets"][2]["rel_path"],
        )
        assert not config.path("data_root").exists()


def check_low_disk_rejected() -> None:
    """B7-AC3: low free disk raises disk_space before any write, for the download and for the extraction."""
    with tempfile.TemporaryDirectory() as workspace:
        raw, zip_path = _make_package(Path(workspace))
        config = _workspace_config(workspace)
        with _fixture_server(zip_path.read_bytes()) as (state, port):
            _assert_asset_error(
                "disk_space",
                lambda: acquire_package(
                    config, source=_test_source(), manifest_raw=raw, opener=_localized_opener(port),
                    **{**_fast_options(), "disk_usage": lambda path: DiskUsage(10**6, 0, 10**6)},
                ),
            )
        _no_part_files(config.base_path)
        assert not (config.base_path / "DRAKES_data.zip").exists() and not config.path("data_root").exists()
    with tempfile.TemporaryDirectory() as workspace:
        raw, zip_path = _make_package(Path(workspace))
        config = _workspace_config(workspace)
        config.base_path.mkdir(parents=True)
        shutil.copyfile(zip_path, config.base_path / "DRAKES_data.zip")
        _assert_asset_error(
            "disk_space",
            lambda: acquire_package(
                config, source=_test_source(), manifest_raw=raw, opener=_forbidden_opener,
                **{**_fast_options(), "disk_usage": lambda path: DiskUsage(10**6, 0, 10**6)},
            ),
        )
        assert not config.path("data_root").exists()


def check_etag_mismatch_warns() -> None:
    """B7-AC3: a different ETag is a warning; the run continues and the record says so."""
    with tempfile.TemporaryDirectory() as workspace:
        raw, zip_path = _make_package(Path(workspace))
        with _fixture_server(zip_path.read_bytes(), etag="somethingelse") as (state, port):
            result = acquire_package(
                _workspace_config(workspace), source=_test_source(), manifest_raw=raw, opener=_localized_opener(port),
                **_fast_options(),
            )
        assert result["status"] == "pass" and result["etag_match"] is False and result["etag_observed"] == "somethingelse"
        assert any(note.startswith("etag:") for note in result["notes"]), result["notes"]


def check_acquisition_record_contents() -> None:
    """B7-AC3 and OI-3: acquisition.json holds source, sizes, ETag, six CRC rows, and disk figures, with no URL or path."""
    with tempfile.TemporaryDirectory() as workspace:
        raw, zip_path = _make_package(Path(workspace))
        config = _workspace_config(workspace)
        before = len(RUN_MANIFEST)
        with _fixture_server(zip_path.read_bytes()) as (state, port):
            result = acquire_package(
                config, source=_test_source(), manifest_raw=raw, opener=_localized_opener(port), **_fast_options()
            )
        text = result["record_path"].read_text(encoding="utf-8")
        stored = load_snapshot(result["record_path"])
        for key in ("schema_version", "source", "notes", "attempts", "bytes_downloaded", "elapsed_seconds", "final_host_class",
                    "zip_size_bytes_expected", "zip_size_bytes_observed", "etag_expected", "etag_observed", "etag_match",
                    "crc32_by_member", "free_disk_bytes_before", "free_disk_bytes_after", "required_bytes", "zip_kept"):
            assert key in stored, f"missing {key}"
        assert stored["schema_version"] == ACQUIRE_SCHEMA_VERSION and stored["status"] == "pass"
        assert set(stored["crc32_by_member"]) == {asset["rel_path"] for asset in raw["assets"]}
        for row in stored["crc32_by_member"].values():
            assert row["crc32_observed"] == row["crc32_manifest"] and CRC32_PATTERN.fullmatch(row["crc32_observed"])
        assert stored["required_bytes"] > raw["zip_size_bytes"] and stored["free_disk_bytes_before"] is not None
        _assert_no_leaks(text, workspace)
        assert not result["record_path"].with_name(ACQUIRE_FILE_NAME + ".tmp").exists()
        assert [item["status"] for item in RUN_MANIFEST[before:]] == ["completed"]


def check_zip_cleanup_after_verification() -> None:
    """B7 disk budget: the local zip is deleted after a pass unless kept; a Drive zip is never touched."""
    with tempfile.TemporaryDirectory() as workspace:
        raw, zip_path = _make_package(Path(workspace))
        payload = zip_path.read_bytes()
        outcomes = {}
        for label, options, verified in (
            ("passed", {}, True),
            ("failed", {}, False),
            ("kept", {"keep_package_zip": True}, True),
        ):
            config = resolve_config(base_path=Path(workspace, label), environ={})
            source = _test_source(**options)
            with _fixture_server(payload) as (state, port):
                result = acquire_package(
                    config, source=source, manifest_raw=raw, opener=_localized_opener(port), **_fast_options()
                )
            finished = finish_acquisition(result, source, config, verified=verified)
            outcomes[label] = (config.base_path / "DRAKES_data.zip").exists(), json.loads(
                result["record_path"].read_text(encoding="utf-8")
            )["zip_kept"]
            assert finished["zip_kept"] is outcomes[label][1] or label == "failed"
        assert outcomes["passed"] == (False, False), outcomes
        assert outcomes["failed"][0] is True and outcomes["kept"] == (True, True), outcomes
        drive = _stage_on_drive(Path(workspace), zip_path)
        config = resolve_config(base_path=Path(workspace, "drive_run"), environ={})
        source = _test_source()
        with _fixture_server(payload, "status_403") as (state, port):
            result = acquire_package(
                config, source=source, manifest_raw=raw, opener=_localized_opener(port), drive_mount_root=drive, **_fast_options()
            )
        finish_acquisition(result, source, config, verified=True)
        assert Path(drive, "MyDrive", "sdpo_dna_colab", "DRAKES_data.zip").is_file()
        outside = Path(workspace, "outside.zip")
        outside.write_bytes(b"keep")
        guarded = finish_acquisition({**result, "local_zip_path": outside}, source, config, verified=True)
        assert outside.is_file() and guarded["local_zip_path"] == outside, "a zip outside BASE_PATH was deleted"


def check_mirror_to_drive() -> None:
    """B3: with mirror_package_to_drive set, the verified zip is copied to Drive before the local copy is deleted."""
    with tempfile.TemporaryDirectory() as workspace:
        raw, zip_path = _make_package(Path(workspace))
        drive = Path(workspace, "drive")
        (drive / "MyDrive").mkdir(parents=True)
        config = _workspace_config(workspace)
        source = _test_source(mirror_package_to_drive=True)
        with _fixture_server(zip_path.read_bytes()) as (state, port):
            result = acquire_package(config, source=source, manifest_raw=raw, opener=_localized_opener(port), **_fast_options())
        finished = finish_acquisition(result, source, config, verified=True, drive_mount_root=str(drive))
        mirrored = drive / "MyDrive" / "sdpo_dna_colab" / "DRAKES_data.zip"
        assert mirrored.read_bytes() == zip_path.read_bytes() and finished["mirrored_to_drive"] is True
        assert not (config.base_path / "DRAKES_data.zip").exists()


def check_drive_link_branch_logic() -> None:
    """B1: with Dropbox blocked and no staged zip, a configured Drive link downloads through gdown (faked here)."""
    with tempfile.TemporaryDirectory() as workspace:
        raw, zip_path = _make_package(Path(workspace))
        payload = zip_path.read_bytes()

        class FakeGdown:
            calls: list = []

            def download(self, id=None, output=None, quiet=None, resume=None):
                FakeGdown.calls.append(id)
                Path(output).write_bytes(payload)
                return output

        config = _workspace_config(workspace)
        link_id = "a" * 33
        with _fixture_server(payload, "status_403") as (state, port):
            result = acquire_package(
                config, source=_test_source(drive_link=link_id), manifest_raw=raw, opener=_localized_opener(port),
                drive_mount_root=str(Path(workspace, "no_drive")), gdown_module=FakeGdown(), **_fast_options(),
            )
        assert result["source"] == "drive_link" and FakeGdown.calls == [link_id]
        assert "drive_file: drive_not_mounted" in result["notes"], result["notes"]
        _assert_no_leaks(result["record_path"].read_text(encoding="utf-8"), workspace)
        verify_assets(config.path("data_root"), parse_manifest(raw))


def check_drive_link_real_import() -> None:
    if sys.version_info < (3, 10):
        raise CheckSkipped(CHECK_NOT_RUN, "gdown needs Python 3.10 or later")
    if importlib.util.find_spec("gdown") is None:
        raise CheckSkipped(CHECK_NOT_RUN, "gdown is not installed; the drive_link branch reports gdown_not_installed")


def check_manual_action_budget() -> None:
    """B7-AC4: every path needs at most three manual actions, and the no_source text lists the steps."""
    assert set(MANUAL_ACTIONS) == {"dropbox", "drive_file", "drive_link"}
    for path, actions in MANUAL_ACTIONS.items():
        assert 1 <= len(actions) <= MAX_MANUAL_ACTIONS, f"{path}: {len(actions)} manual actions"
    assert all(marker in MANUAL_STEPS_TEXT for marker in ("(1)", "(2)", "(3)")) and "://" not in MANUAL_STEPS_TEXT


def check_python39_safe_acquisition_cells() -> None:
    objects = [PackageSource, SourceUnavailable, host_class, safe_reason, required_bytes, check_disk, probe_package,
               download_with_resume, StagedPackage, extract_members, plan_sources, acquire_package, finish_acquisition,
               format_acquisition, _drive_file_id, _retry_wait, _fetch_range, _copy_member]
    try:
        sources = [inspect.getsource(item) for item in objects]
    except (OSError, TypeError) as exc:
        raise CheckSkipped(CHECK_NOT_RUN, f"notebook source is unavailable here: {exc}") from exc
    offenders = [line for source in sources for line in unguarded_union_annotations(textwrap.dedent(source))]
    assert not offenders, f"unguarded X | Y annotations at relative lines {offenders}"


def run_acquisition_checks() -> None:
    """Run the BL-007 checks."""
    run_check("B7-BL006", "acquisition reasons appended", "seven reasons accepted; unknown still raises ValueError",
              "ASSET_REASONS", "BL-034", check_reasons_extended)
    run_check("B7-AC3", "PackageSource validation", "http, off-list host, .. path, bad etag raise manifest_invalid; repr hides links",
              "PackageSource", "BL-034", check_package_source_validation)
    run_check("B7-AC3", "URL-safe helpers", "tokens and rlkey pass through neither host_class nor safe_reason",
              "text helpers", "NFR-P6", check_helpers_hide_urls)
    run_check("B7-AC1", "download completes", "dropbox branch downloads, extracts six members, BL-006 verifies them",
              "acquisition.json", "BL-009, BL-011", check_download_completes)
    run_check("B7-AC1", "resume after truncation", "second attempt sends Range from the .part size; bytes match",
              "download_with_resume", "BL-034", check_resume_after_truncation)
    run_check("B7-AC1", "range ignored restarts", "a 200 reply to a Range request restarts from zero",
              "download_with_resume", "BL-034", check_range_ignored_restarts)
    run_check("B7-AC2", "403 falls through", "Drive-staged zip used; source drive_file; no local copy",
              "acquisition.json", "BL-014", check_forbidden_falls_through)
    run_check("B7-AC2", "429 falls through", "one Retry-After wait, then Drive-staged zip",
              "acquisition.json", "BL-034", check_throttled_falls_through)
    run_check("B7-AC2", "local zip", "zip in BASE_PATH used with zero requests; wrong size raises package_size",
              "acquisition.json", "BL-036", check_local_zip_used)
    run_check("B7-AC2", "no source", "no_source raised with manual steps and no URL",
              "AssetError", "BL-036", check_no_source_raises)
    run_check("B7-AC2", "already present", "six present files make zero requests",
              "acquisition.json", "BL-006", check_already_present_makes_no_requests)
    run_check("B7-AC2", "hash mismatch never re-downloads", "present files with a flipped byte stay already_present",
              "acquisition.json", "BL-006", check_hash_mismatch_never_redownloads)
    run_check("B7-AC3", "wrong total size", "package_size raised before any download",
              "AssetError", "BL-034", check_wrong_total_size_rejected)
    run_check("B7-AC3", "bad CRC", "member_crc raised; no partial file; manifest CRC mismatch fails before writing",
              "AssetError", "BL-034", check_bad_crc_rejected)
    run_check("B7-AC3", "missing member", "member_missing naming the file; nothing written",
              "AssetError", "BL-034", check_missing_member_rejected)
    run_check("B7-AC3", "traversal member name", "../ and absolute names rejected with a fixed message",
              "AssetError", "BL-034", check_traversal_member_rejected)
    run_check("B7-AC3", "wrong member size", "size_mismatch raised before any write",
              "AssetError", "BL-034", check_wrong_member_size_rejected)
    run_check("B7-AC3", "low disk", "disk_space raised before any write",
              "AssetError", "BL-034", check_low_disk_rejected)
    run_check("B7-AC3", "ETag mismatch warns", "etag_match false, run continues, note recorded",
              "acquisition.json", "BL-009", check_etag_mismatch_warns)
    run_check("B7-AC3", "record contents", "source, sizes, ETag, six CRC rows, disk figures; no URL, token, or home path",
              "acquisition.json", "BL-009, BL-011, BL-037", check_acquisition_record_contents)
    run_check("B7-AC3", "zip cleanup", "local zip deleted after a pass unless kept; Drive zip untouched",
              "acquisition.json", "NFR-P8", check_zip_cleanup_after_verification)
    run_check("B7-AC2", "mirror to Drive", "option copies the verified zip to Drive before deleting the local copy",
              "acquisition.json", "BL-014", check_mirror_to_drive)
    run_check("B7-AC2", "drive_link branch logic", "fake gdown downloads; Drive file skipped when unmounted",
              "acquisition.json", "BL-036", check_drive_link_branch_logic)
    run_check("B7-AC2", "drive_link real import", "gdown importable on Python 3.10 or later",
              "gdown", "BL-003", check_drive_link_real_import)
    run_check("B7-AC4", "manual action budget", "each path needs three manual actions or fewer",
              "MANUAL_ACTIONS", "BL-036", check_manual_action_budget)
    run_check("B7-BL003", "Python 3.9-safe annotations", "no unguarded X | Y annotation in BL-007 cells",
              "scan result", "BL-003", check_python39_safe_acquisition_cells)
