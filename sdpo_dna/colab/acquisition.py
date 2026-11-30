"""BL-007 package acquisition: Dropbox download with resume, Drive-staged and local fallbacks, CRC-checked extraction (notebook cells 16-17).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import contextlib
import errno
import functools
import http.client
import re
import shutil
import socket
import ssl
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Optional
from urllib.parse import urlsplit

from .config import _atomic_write_json, new_run_key, ResolvedConfig, sanitize_value, SnapshotError
from .data_assets import (
    _asset_file, _preflight, _reject_drive_mount, _validate_asset_path, ASSET_STAGE, AssetError, AssetSpec,
    DATA_MANIFEST, DRIVE_MOUNT_ROOT, ManifestSpec, parse_manifest,
)
from .verification import RUN_MANIFEST


ACQUIRE_SCHEMA_VERSION = 1
ACQUIRE_FILE_NAME = "acquisition.json"
ALLOWED_SHARE_HOSTS = ("www.dropbox.com", "dl.dropboxusercontent.com")
DRIVE_LINK_HOST = "drive.google.com"
DOWNLOAD_CHUNK_BYTES = 8 * 1024 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 60.0
DOWNLOAD_MAX_ATTEMPTS = 4
DOWNLOAD_BACKOFF_SECONDS = 2.0
RETRY_AFTER_CAP_SECONDS = 120.0
DISK_MARGIN_BYTES = 1024**3
USER_AGENT = "sdpo-dna-colab/1.0"
SAFE_REASON_PATTERN = re.compile(r"[a-z0-9_]{1,60}")
HOST_PATTERN = re.compile(r"[a-z0-9.-]{1,253}")
CONTENT_RANGE_PATTERN = re.compile(r"bytes (\d+)-(\d+)/(\d+)")
DRIVE_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{20,}")
DRIVE_PATH_ID_PATTERN = re.compile(r"/d/([A-Za-z0-9_-]{20,})")
DRIVE_QUERY_ID_PATTERN = re.compile(r"(?:^|&)id=([A-Za-z0-9_-]{20,})(?:&|$)")
RETRYABLE_REASONS = frozenset(
    {"timeout", "connection_reset", "connection_error", "short_read", "http_protocol", "os_error", "url_error"}
)

# Same public link as the upstream README, with dl=1 for a direct download. The rlkey is an access key, so this
# value is never printed, logged, or stored: only its host class is. The ETag stays outside DATA_MANIFEST because
# parse_manifest requires the exact key set. Drive reads need the mount (BL-014); drive_project_dir is relative to it.
PACKAGE_SOURCE = {
    "etag": "1728258360437076d",
    "share_url": "https://www.dropbox.com/scl/fi/zi6egfppp0o78gr0tmbb1/DRAKES_data.zip?rlkey=yf7w0pm64tlypwsewqc01wmfq&dl=1",
    "local_zip_name": "DRAKES_data.zip",
    "drive_zip_rel_path": "DRAKES_data.zip",
    "drive_project_dir": "MyDrive/sdpo_dna_colab",
    "drive_link": None,
    "keep_package_zip": False,
    "mirror_package_to_drive": False,
}


def _source_error(message: str) -> AssetError:
    return AssetError("manifest_invalid", "<package_source>", message)


def _drive_file_id(link: Any) -> Optional[str]:
    """Return the Drive file id from a bare id or a drive.google.com link, else None."""
    if not isinstance(link, str):
        return None
    if DRIVE_ID_PATTERN.fullmatch(link):
        return link
    try:
        parts = urlsplit(link)
    except ValueError:
        return None
    if parts.scheme != "https" or parts.hostname != DRIVE_LINK_HOST:
        return None
    found = DRIVE_PATH_ID_PATTERN.search(parts.path) or DRIVE_QUERY_ID_PATTERN.search(parts.query)
    return found.group(1) if found else None


@dataclass(frozen=True)
class PackageSource:
    """Where the package comes from. Links stay out of repr so a traceback cannot print them."""

    etag: str
    share_url: str = field(repr=False)
    local_zip_name: str = "DRAKES_data.zip"
    drive_zip_rel_path: str = "DRAKES_data.zip"
    drive_project_dir: str = "MyDrive/sdpo_dna_colab"
    drive_link: Optional[str] = field(default=None, repr=False)
    keep_package_zip: bool = False
    mirror_package_to_drive: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.etag, str) or not self.etag.strip():
            raise _source_error("etag must be a non-empty string")
        try:
            parts = urlsplit(self.share_url) if isinstance(self.share_url, str) else None
        except ValueError:
            parts = None
        if parts is None or parts.scheme != "https" or parts.hostname not in ALLOWED_SHARE_HOSTS or parts.username or parts.password:
            raise _source_error("share_url must be an https link on an allowed host")
        if not isinstance(self.local_zip_name, str) or "/" in self.local_zip_name or "\\" in self.local_zip_name:
            raise _source_error("local_zip_name must be a single file name")
        _validate_asset_path(self.local_zip_name)
        _validate_asset_path(self.drive_zip_rel_path)
        _validate_asset_path(self.drive_project_dir)
        if self.drive_link is not None and _drive_file_id(self.drive_link) is None:
            raise _source_error("drive_link must be None, a Drive file id, or a drive.google.com link")
        for name in ("keep_package_zip", "mirror_package_to_drive"):
            if not isinstance(getattr(self, name), bool):
                raise _source_error(f"{name} must be a bool")


class SourceUnavailable(Exception):
    """A package source cannot supply the zip. The reason is a fixed token, never exception text."""

    def __init__(self, reason: str) -> None:
        if SAFE_REASON_PATTERN.fullmatch(reason) is None:
            raise ValueError("reason must be a short fixed token")
        super().__init__(reason)
        self.reason = reason


def host_class(url: Any) -> str:
    """Return only the lowercase host of a URL. Paths, tokens, and queries never pass through."""
    try:
        host = urlsplit(url).hostname if isinstance(url, str) else None
    except ValueError:
        host = None
    return host if host and HOST_PATTERN.fullmatch(host) else "unknown"


def safe_reason(exc: BaseException) -> str:
    """Map an exception to a fixed token. HTTPError and URLError text carries the URL, so it is never forwarded."""
    if isinstance(exc, urllib.error.HTTPError):
        return f"http_{int(exc.code)}"
    if isinstance(exc, urllib.error.URLError):
        return safe_reason(exc.reason) if isinstance(exc.reason, BaseException) else "url_error"
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "timeout"
    if isinstance(exc, ConnectionResetError):
        return "connection_reset"
    if isinstance(exc, ConnectionError):
        return "connection_error"
    if isinstance(exc, http.client.IncompleteRead):
        return "short_read"
    if isinstance(exc, http.client.HTTPException):
        return "http_protocol"
    if isinstance(exc, socket.gaierror):
        return "dns_failure"
    if isinstance(exc, ssl.SSLError):
        return "tls_error"
    if isinstance(exc, OSError):
        return "os_error"
    return "unexpected_error"


def required_bytes(manifest: ManifestSpec, zip_bytes: int = 0, margin_bytes: int = DISK_MARGIN_BYTES) -> int:
    """Zip bytes still to write, plus the six extracted files, plus a safety margin."""
    return zip_bytes + sum(spec.size for spec in manifest.assets) + margin_bytes


def check_disk(path: Any, needed_bytes: int, *, disk_usage=shutil.disk_usage) -> int:
    """Raise disk_space when free space is below needed_bytes. Returns the free bytes. Writes nothing."""
    probe = Path(path)
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    free = int(disk_usage(str(probe)).free)
    if free < needed_bytes:
        raise AssetError("disk_space", "<disk>", f"{free} bytes free, {needed_bytes} needed")
    return free


def _default_opener():
    return urllib.request.build_opener().open


def _clean_etag(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    value = value.strip()
    if value.startswith("W/"):
        value = value[2:]
    return value.strip('"') or None


def _parse_content_range(value: Optional[str]):
    found = CONTENT_RANGE_PATTERN.fullmatch(value.strip()) if value else None
    if found is None:
        raise SourceUnavailable("bad_content_range")
    return int(found.group(1)), int(found.group(3))


def _retry_wait(exc: BaseException, attempt: int, *, max_attempts: int, throttled: bool, backoff_seconds: float):
    """Decide whether a failed request is retried. Returns (reason, wait, throttled) or raises SourceUnavailable."""
    reason = safe_reason(exc)
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code == 429:
            try:
                wait = float(exc.headers.get("Retry-After")) if exc.headers is not None else None
            except (TypeError, ValueError):
                wait = None
            if throttled or wait is None or not 0 <= wait <= RETRY_AFTER_CAP_SECONDS or attempt >= max_attempts:
                raise SourceUnavailable(reason) from None
            return reason, wait, True
        if not 500 <= exc.code < 600:
            raise SourceUnavailable(reason) from None
    elif reason not in RETRYABLE_REASONS:
        raise SourceUnavailable(reason) from None
    if attempt >= max_attempts:
        raise SourceUnavailable(f"{reason}_retries_exhausted") from None
    return reason, backoff_seconds * (2 ** (attempt - 1)), throttled


def _probe_once(url: str, opener, timeout: float):
    request = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": USER_AGENT})
    with contextlib.closing(opener(request, timeout=timeout)) as response:
        host = host_class(response.geturl())
        etag = _clean_etag(response.headers.get("ETag"))
        if response.status == 206:
            _, total = _parse_content_range(response.headers.get("Content-Range"))
        elif response.status == 200 and (response.headers.get("Content-Length") or "").isdigit():
            total = int(response.headers["Content-Length"])
        else:
            raise SourceUnavailable(f"http_{int(response.status)}")
    return total, etag, host


def probe_package(
    url: str,
    expected_size: int,
    *,
    opener=None,
    sleep=time.sleep,
    timeout: float = DOWNLOAD_TIMEOUT_SECONDS,
    max_attempts: int = DOWNLOAD_MAX_ATTEMPTS,
    backoff_seconds: float = DOWNLOAD_BACKOFF_SECONDS,
):
    """Return (total_size, etag, final_host_class) from a one-byte ranged GET.

    A different total raises package_size before any download starts. The probe re-resolves the share link,
    which matters because content URLs expire after about a minute.
    """
    opener = opener or _default_opener()
    throttled = False
    for attempt in range(1, max_attempts + 1):
        try:
            total, etag, host = _probe_once(url, opener, timeout)
        except (OSError, http.client.HTTPException) as exc:
            _, wait, throttled = _retry_wait(
                exc, attempt, max_attempts=max_attempts, throttled=throttled, backoff_seconds=backoff_seconds
            )
            sleep(wait)
            continue
        if total != expected_size:
            raise AssetError("package_size", "<package>", f"package is {total} bytes, expected {expected_size}")
        return total, etag, host
    raise SourceUnavailable("retries_exhausted")


def _part_size(part: Path) -> int:
    return part.stat().st_size if part.exists() else 0


def _fetch_range(url: str, part: Path, offset: int, expected_size: int, opener, timeout: float, chunk_bytes: int, progress: dict):
    """Stream one response into the .part file. Returns (host_class, restarted)."""
    request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-", "User-Agent": USER_AGENT})
    with contextlib.closing(opener(request, timeout=timeout)) as response:
        host = host_class(response.geturl())
        if response.status == 206:
            start, total = _parse_content_range(response.headers.get("Content-Range"))
            if total != expected_size:
                raise AssetError("package_size", "<package>", f"package is {total} bytes, expected {expected_size}")
            if start != offset:
                part.unlink(missing_ok=True)
                return host, True
            mode = "ab" if offset else "wb"
        elif response.status == 200:
            length = response.headers.get("Content-Length") or ""
            if length.isdigit() and int(length) != expected_size:
                raise AssetError("package_size", "<package>", f"package is {int(length)} bytes, expected {expected_size}")
            mode = "wb"
        else:
            raise SourceUnavailable(f"http_{int(response.status)}")
        with part.open(mode) as handle:
            while chunk := response.read(chunk_bytes):
                handle.write(chunk)
                progress["bytes"] += len(chunk)
    return host, False


def download_with_resume(
    url: str,
    dest_dir: Path,
    name: str,
    expected_size: int,
    *,
    extra_bytes: int = 0,
    opener=None,
    sleep=time.sleep,
    timeout: float = DOWNLOAD_TIMEOUT_SECONDS,
    max_attempts: int = DOWNLOAD_MAX_ATTEMPTS,
    backoff_seconds: float = DOWNLOAD_BACKOFF_SECONDS,
    chunk_bytes: int = DOWNLOAD_CHUNK_BYTES,
    disk_usage=shutil.disk_usage,
) -> dict:
    """Download to <name>.part, resuming from its size, then rename atomically to <name>.

    The share link is re-resolved on every attempt. Only attempts, bytes, and a host class are reported.
    """
    opener = opener or _default_opener()
    dest_dir.mkdir(parents=True, exist_ok=True)
    final, part = dest_dir / name, dest_dir / (name + ".part")
    progress = {"bytes": 0}
    throttled, host = False, None
    for attempt in range(1, max_attempts + 1):
        offset = _part_size(part)
        if offset > expected_size:
            part.unlink()
            offset = 0
        if offset < expected_size:
            check_disk(dest_dir, expected_size - offset + extra_bytes, disk_usage=disk_usage)
            try:
                host, restarted = _fetch_range(url, part, offset, expected_size, opener, timeout, chunk_bytes, progress)
            except (OSError, http.client.HTTPException) as exc:
                if isinstance(exc, urllib.error.HTTPError) and exc.code == 416:
                    part.unlink(missing_ok=True)
                    continue
                _, wait, throttled = _retry_wait(
                    exc, attempt, max_attempts=max_attempts, throttled=throttled, backoff_seconds=backoff_seconds
                )
                sleep(wait)
                continue
            if restarted:
                continue
        size = _part_size(part)
        if size == expected_size:
            part.replace(final)
            return {"path": final, "attempts": attempt, "bytes_downloaded": progress["bytes"], "final_host_class": host}
        if size > expected_size:
            part.unlink()
        if attempt < max_attempts:
            sleep(backoff_seconds * (2 ** (attempt - 1)))
    raise SourceUnavailable("short_read_retries_exhausted")


MANUAL_STEPS_TEXT = (
    "No package source worked. Do one of these, then run all cells again: "
    "(1) place DRAKES_data.zip directly in BASE_PATH; "
    "(2) copy DRAKES_data.zip into the Drive project folder (mount Drive first); "
    "(3) set drive_link in PACKAGE_SOURCE to a Drive file link or id."
)
MANUAL_ACTIONS = {
    "dropbox": ("log in to Colab", "run all"),
    "drive_file": ("log in to Colab", "upload the zip to the Drive project folder", "run all"),
    "drive_link": ("log in to Colab", "edit drive_link", "run all"),
}
MAX_MANUAL_ACTIONS = 3


@dataclass(frozen=True)
class StagedPackage:
    zip_path: Path
    label: str
    local_copy: bool
    size_observed: int
    etag_observed: Optional[str] = None
    attempts: int = 0
    bytes_downloaded: int = 0
    final_host_class: Optional[str] = None


@dataclass(frozen=True)
class _AcquireContext:
    config: Any
    manifest: Any
    source: Any
    opener: Any
    sleep: Any
    disk_usage: Any
    drive_mount_root: str
    gdown_module: Any
    chunk_bytes: int
    margin_bytes: int
    timeout: float
    max_attempts: int
    backoff_seconds: float


def _unsafe_member_name(name: str) -> bool:
    normalized = name.replace("\\", "/")
    return normalized.startswith("/") or bool(PureWindowsPath(name).drive) or ".." in normalized.split("/")


def _safe_target(base_path: Path, root: Path, member_name: str) -> Path:
    """Map a member name to a path under root, or raise member_missing with a fixed message."""
    if _unsafe_member_name(member_name):
        raise AssetError("member_missing", "<package>", "a member name is unsafe and was rejected")
    target = base_path.joinpath(*PurePosixPath(member_name).parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise AssetError("member_missing", "<package>", "a member name resolves outside the data root and was rejected")
    return target


def _open_zip(zip_path: Path, sleep) -> zipfile.ZipFile:
    last = "unknown"
    for attempt in (1, 2):
        try:
            return zipfile.ZipFile(zip_path)
        except (zipfile.BadZipFile, OSError) as exc:
            last = type(exc).__name__
            if attempt == 1:
                sleep(1.0)
    raise AssetError("package_unreadable", "<package>", f"zip could not be opened ({last})")


def _copy_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo, target: Path, spec: AssetSpec, chunk_bytes: int, sleep) -> int:
    """Write one member to <name>.part, verify size and CRC32, then rename atomically. Returns the CRC32."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    for attempt in (1, 2):
        crc = 0
        try:
            with archive.open(info) as source, part.open("wb") as sink:
                while chunk := source.read(chunk_bytes):
                    crc = zlib.crc32(chunk, crc)
                    sink.write(chunk)
        except zipfile.BadZipFile:
            part.unlink(missing_ok=True)
            raise AssetError("member_crc", spec.rel_path, "CRC-32 check failed while reading the member") from None
        except OSError as exc:
            part.unlink(missing_ok=True)
            if exc.errno == errno.ENOSPC:
                raise AssetError("disk_space", spec.rel_path, "disk filled while writing the member") from None
            if attempt == 2:
                raise AssetError("package_unreadable", spec.rel_path, "member could not be read") from None
            sleep(1.0)
            continue
        break
    if part.stat().st_size != spec.size or f"{crc:08x}" != spec.zip_crc32:
        part.unlink(missing_ok=True)
        raise AssetError("member_crc", spec.rel_path, "extracted bytes differ from the manifest size or CRC-32")
    part.replace(target)
    return crc


def extract_members(
    zip_path: Path,
    base_path: Path,
    manifest: ManifestSpec,
    *,
    disk_usage=shutil.disk_usage,
    chunk_bytes: int = DOWNLOAD_CHUNK_BYTES,
    margin_bytes: int = DISK_MARGIN_BYTES,
    sleep=time.sleep,
) -> dict:
    """Extract only the six manifest members. Never calls extractall.

    Every member is checked (name, presence, size, stored CRC32) before the first byte is written.
    """
    root = base_path.joinpath(*PurePosixPath(manifest.zip_root).parts)
    with _open_zip(zip_path, sleep) as archive:
        if any(_unsafe_member_name(info.filename) for info in archive.infolist()):
            raise AssetError("member_missing", "<package>", "the package holds an unsafe member name")
        plan = []
        for spec in manifest.assets:
            try:
                info = archive.getinfo(manifest.zip_root + spec.rel_path)
            except KeyError:
                raise AssetError("member_missing", spec.rel_path, "member is absent from the package") from None
            if info.is_dir():
                raise AssetError("member_missing", spec.rel_path, "member is a directory entry")
            if info.file_size != spec.size:
                raise AssetError("size_mismatch", spec.rel_path, f"member size {info.file_size} differs from expected {spec.size}")
            if f"{info.CRC:08x}" != spec.zip_crc32:
                raise AssetError("member_crc", spec.rel_path, "stored CRC-32 differs from the manifest")
            plan.append((spec, info, _safe_target(base_path, root, manifest.zip_root + spec.rel_path)))
        check_disk(base_path, required_bytes(manifest, 0, margin_bytes), disk_usage=disk_usage)
        members = {}
        for spec, info, target in plan:
            crc = _copy_member(archive, info, target, spec, chunk_bytes, sleep)
            members[spec.rel_path] = {"size": spec.size, "crc32_observed": f"{crc:08x}", "crc32_manifest": spec.zip_crc32}
    return {"members": members, "extracted": len(members)}


def _assets_present(data_root: Path, manifest: ManifestSpec) -> bool:
    try:
        _preflight(data_root, manifest.assets)
    except AssetError:
        return False
    return True


def _drive_zip_path(source: PackageSource, drive_mount_root: str) -> Optional[Path]:
    """Return the staged zip path, or None when Drive is not mounted (an empty mount point does not count)."""
    root = Path(drive_mount_root)
    try:
        mounted = root.is_dir() and any(root.iterdir())
    except OSError:
        return None
    if not mounted:
        return None
    return root.joinpath(*PurePosixPath(source.drive_project_dir).parts, *PurePosixPath(source.drive_zip_rel_path).parts)


def _staged_from_file(ctx: _AcquireContext, path: Path, label: str, *, local_copy: bool) -> StagedPackage:
    size = path.stat().st_size
    if size != ctx.manifest.zip_size_bytes:
        raise AssetError("package_size", "<package>", f"{label} zip is {size} bytes, expected {ctx.manifest.zip_size_bytes}")
    return StagedPackage(path, label, local_copy, size)


def _attempt_local_zip(ctx: _AcquireContext) -> StagedPackage:
    path = ctx.config.base_path / ctx.source.local_zip_name
    if not path.is_file():
        raise SourceUnavailable("not_present")
    return _staged_from_file(ctx, path, "local_zip", local_copy=True)


def _attempt_dropbox(ctx: _AcquireContext) -> StagedPackage:
    expected = ctx.manifest.zip_size_bytes
    total, etag, host = probe_package(
        ctx.source.share_url,
        expected,
        opener=ctx.opener,
        sleep=ctx.sleep,
        timeout=ctx.timeout,
        max_attempts=ctx.max_attempts,
        backoff_seconds=ctx.backoff_seconds,
    )
    result = download_with_resume(
        ctx.source.share_url,
        ctx.config.base_path,
        ctx.source.local_zip_name,
        expected,
        extra_bytes=required_bytes(ctx.manifest, 0, ctx.margin_bytes),
        opener=ctx.opener,
        sleep=ctx.sleep,
        timeout=ctx.timeout,
        max_attempts=ctx.max_attempts,
        backoff_seconds=ctx.backoff_seconds,
        chunk_bytes=ctx.chunk_bytes,
        disk_usage=ctx.disk_usage,
    )
    return StagedPackage(
        result["path"], "dropbox", True, total, etag, result["attempts"], result["bytes_downloaded"], result["final_host_class"] or host
    )


def _attempt_drive_file(ctx: _AcquireContext) -> StagedPackage:
    path = _drive_zip_path(ctx.source, ctx.drive_mount_root)
    if path is None:
        raise SourceUnavailable("drive_not_mounted")
    try:
        staged = path.is_file()
    except OSError:
        raise SourceUnavailable("drive_unreadable") from None
    if not staged:
        raise SourceUnavailable("not_staged")
    return _staged_from_file(ctx, path, "drive_file", local_copy=False)


def _load_gdown(ctx: _AcquireContext):
    if ctx.gdown_module is not None:
        return ctx.gdown_module
    if sys.version_info < (3, 10):
        raise SourceUnavailable("python_below_3_10")
    try:
        import gdown
    except ImportError:
        raise SourceUnavailable("gdown_not_installed") from None
    return gdown


def _attempt_drive_link(ctx: _AcquireContext) -> StagedPackage:
    if ctx.source.drive_link is None:
        raise SourceUnavailable("not_configured")
    gdown = _load_gdown(ctx)
    expected = ctx.manifest.zip_size_bytes
    dest = ctx.config.base_path
    dest.mkdir(parents=True, exist_ok=True)
    final, part = dest / ctx.source.local_zip_name, dest / (ctx.source.local_zip_name + ".part")
    check_disk(dest, expected - _part_size(part) + required_bytes(ctx.manifest, 0, ctx.margin_bytes), disk_usage=ctx.disk_usage)
    try:
        gdown.download(id=_drive_file_id(ctx.source.drive_link), output=str(part), quiet=True, resume=True)
    except Exception:
        raise SourceUnavailable("gdown_failed") from None
    if not part.is_file():
        raise SourceUnavailable("gdown_failed")
    size = part.stat().st_size
    if size != expected:
        part.unlink()
        raise AssetError("package_size", "<package>", f"drive_link zip is {size} bytes, expected {expected}")
    part.replace(final)
    return StagedPackage(final, "drive_link", True, size, None, 1, size, DRIVE_LINK_HOST)


def plan_sources(ctx: _AcquireContext) -> list:
    """Return (label, attempt) pairs in decision order. The first that yields a zip wins; none prompts."""
    return [
        ("local_zip", functools.partial(_attempt_local_zip, ctx)),
        ("dropbox", functools.partial(_attempt_dropbox, ctx)),
        ("drive_file", functools.partial(_attempt_drive_file, ctx)),
        ("drive_link", functools.partial(_attempt_drive_link, ctx)),
    ]


def _write_record(path: Path, record: dict) -> None:
    _atomic_write_json(path, sanitize_value(record))


def acquire_package(
    config: ResolvedConfig,
    *,
    source: PackageSource,
    manifest_raw: Optional[Mapping] = None,
    opener=None,
    sleep=time.sleep,
    monotonic=time.monotonic,
    disk_usage=shutil.disk_usage,
    drive_mount_root: str = DRIVE_MOUNT_ROOT,
    gdown_module=None,
    chunk_bytes: int = DOWNLOAD_CHUNK_BYTES,
    margin_bytes: int = DISK_MARGIN_BYTES,
    timeout: float = DOWNLOAD_TIMEOUT_SECONDS,
    max_attempts: int = DOWNLOAD_MAX_ATTEMPTS,
    backoff_seconds: float = DOWNLOAD_BACKOFF_SECONDS,
) -> dict:
    """Get the six assets onto local disk and write acquisition.json. Never prompts and never logs a URL.

    Decision order, first match wins: already_present, local_zip, dropbox, drive_file, drive_link, else no_source.
    A hash mismatch is left to run_data_assets and never triggers a re-download.
    """
    manifest = parse_manifest(DATA_MANIFEST if manifest_raw is None else manifest_raw)
    base_path = config.base_path
    data_root = config.path("data_root")
    if data_root != base_path.joinpath(*PurePosixPath(manifest.zip_root).parts):
        raise AssetError("manifest_invalid", "<data_root>", "zip_root must match the configured data_root")
    _reject_drive_mount(data_root)
    run_key = new_run_key(ASSET_STAGE, "acquire", config.seed)
    run_dir = config.snapshot_path(run_key).parent
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        raise SnapshotError(f"could not create run directory for '{run_key}': {exc}") from exc
    entry = {"run_key": run_key, "kind": ASSET_STAGE, "status": "started"}
    RUN_MANIFEST.append(entry)
    record_path = run_dir / ACQUIRE_FILE_NAME
    record = {
        "schema_version": ACQUIRE_SCHEMA_VERSION,
        "stage": ASSET_STAGE,
        "run_key": run_key,
        "status": "started",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": None,
        "notes": [],
        "attempts": 0,
        "bytes_downloaded": 0,
        "elapsed_seconds": None,
        "final_host_class": None,
        "zip_size_bytes_expected": manifest.zip_size_bytes,
        "zip_size_bytes_observed": None,
        "etag_expected": source.etag,
        "etag_observed": None,
        "etag_match": None,
        "member_sizes_observed": {},
        "crc32_by_member": {},
        "free_disk_bytes_before": None,
        "free_disk_bytes_after": None,
        "required_bytes": None,
        "zip_kept": False,
        "mirrored_to_drive": False,
        "failure": None,
    }
    local_zip_path = None
    started = monotonic()
    try:
        record["free_disk_bytes_before"] = check_disk(base_path, 0, disk_usage=disk_usage)
        if _assets_present(data_root, manifest):
            record["source"] = "already_present"
            record["member_sizes_observed"] = {
                spec.rel_path: _asset_file(data_root, spec.rel_path).stat().st_size for spec in manifest.assets
            }
            record["crc32_by_member"] = {
                spec.rel_path: {"size": spec.size, "crc32_observed": None, "crc32_manifest": spec.zip_crc32}
                for spec in manifest.assets
            }
        else:
            ctx = _AcquireContext(
                config, manifest, source, opener, sleep, disk_usage, drive_mount_root, gdown_module,
                chunk_bytes, margin_bytes, timeout, max_attempts, backoff_seconds,
            )
            staged = None
            for label, attempt in plan_sources(ctx):
                try:
                    staged = attempt()
                except SourceUnavailable as unavailable:
                    record["notes"].append(f"{label}: {unavailable.reason}")
                    continue
                break
            if staged is None:
                raise AssetError("no_source", "<package>", MANUAL_STEPS_TEXT + " Tried: " + "; ".join(record["notes"]) + ".")
            record.update(
                source=staged.label,
                attempts=staged.attempts,
                bytes_downloaded=staged.bytes_downloaded,
                final_host_class=staged.final_host_class,
                zip_size_bytes_observed=staged.size_observed,
                etag_observed=staged.etag_observed,
                required_bytes=required_bytes(
                    manifest, manifest.zip_size_bytes if staged.label in ("dropbox", "drive_link") else 0, margin_bytes
                ),
            )
            if staged.etag_observed is not None:
                record["etag_match"] = staged.etag_observed == source.etag
                if not record["etag_match"]:
                    record["notes"].append("etag: observed value differs from the recorded value; size and CRC-32 are the hard checks")
            extraction = extract_members(
                staged.zip_path, base_path, manifest, disk_usage=disk_usage, chunk_bytes=chunk_bytes,
                margin_bytes=margin_bytes, sleep=sleep,
            )
            record["crc32_by_member"] = extraction["members"]
            record["member_sizes_observed"] = {
                rel: _asset_file(data_root, rel).stat().st_size for rel in extraction["members"]
            }
            if staged.local_copy:
                local_zip_path = staged.zip_path
                record["zip_kept"] = True
        record["free_disk_bytes_after"] = check_disk(base_path, 0, disk_usage=disk_usage)
        record["elapsed_seconds"] = round(monotonic() - started, 3)
        record["status"] = "pass"
    except AssetError as exc:
        record["status"] = "fail"
        record["elapsed_seconds"] = round(monotonic() - started, 3)
        record["failure"] = {"reason": exc.reason, "rel_path": exc.rel_path, "message": str(exc)}
        entry["status"] = "failed"
        try:
            _write_record(record_path, record)
        except SnapshotError as storage_error:
            print(f"WARNING: could not store the failed acquisition record: {storage_error}")
        raise
    except Exception:
        entry["status"] = "failed"
        raise
    entry["status"] = "completed"
    _write_record(record_path, record)
    return {**record, "record_path": record_path, "local_zip_path": local_zip_path}


def _mirror_to_drive(source: PackageSource, zip_path: Path, drive_mount_root: str) -> str:
    destination = _drive_zip_path(source, drive_mount_root)
    if destination is None:
        return "drive_not_mounted"
    try:
        if destination.is_file() and destination.stat().st_size == zip_path.stat().st_size:
            return "already_mirrored"
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".part")
        with zip_path.open("rb") as reader, temporary.open("wb") as writer:
            shutil.copyfileobj(reader, writer, DOWNLOAD_CHUNK_BYTES)
        temporary.replace(destination)
    except OSError:
        return "copy_failed"
    return "mirrored"


def finish_acquisition(
    result: dict,
    source: PackageSource,
    config: ResolvedConfig,
    *,
    verified: bool,
    drive_mount_root: str = DRIVE_MOUNT_ROOT,
) -> dict:
    """Run after BL-006 verification. A passing run optionally mirrors the zip to Drive, then deletes the local zip.

    A failed verification keeps the zip so the owner can re-extract or investigate. A zip outside BASE_PATH
    (Drive-staged or user-supplied elsewhere) is never touched.
    """
    local = result.get("local_zip_path")
    if not verified or local is None or not local.is_file():
        return result
    if not local.resolve().is_relative_to(config.base_path):
        return result
    updates = {}
    if source.mirror_package_to_drive:
        outcome = _mirror_to_drive(source, local, drive_mount_root)
        updates["mirrored_to_drive"] = outcome in ("mirrored", "already_mirrored")
        if not updates["mirrored_to_drive"]:
            updates["notes"] = result["notes"] + [f"mirror: {outcome}"]
    if not source.keep_package_zip:
        local.unlink()
        updates["zip_kept"] = False
        updates["local_zip_path"] = None
    updated = {**result, **updates}
    stored = {key: value for key, value in updated.items() if key not in ("record_path", "local_zip_path")}
    _write_record(result["record_path"], stored)
    return updated


def format_acquisition(result: dict) -> str:
    """Render the acquisition summary. It never holds a URL, token, or home path."""
    expected, observed = result["zip_size_bytes_expected"], result["zip_size_bytes_observed"]
    lines = [f"acquisition [{result['status']}] source={result['source']} elapsed={result['elapsed_seconds']}s"]
    lines.append(f"  zip size: expected {expected:,} observed {observed if observed is None else format(observed, ',')}")
    lines.append(
        f"  etag match: {result['etag_match']} | attempts: {result['attempts']} | "
        f"bytes downloaded: {result['bytes_downloaded']:,}"
    )
    lines.append(
        f"  host: {result['final_host_class']} | "
        f"free disk before/after: {result['free_disk_bytes_before']} / {result['free_disk_bytes_after']}"
    )
    lines.append(f"  zip kept: {result['zip_kept']} | members: {len(result['crc32_by_member'])}")
    for note in result["notes"]:
        lines.append(f"  note: {note}")
    return "\n".join(lines)
