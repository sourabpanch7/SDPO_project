"""BL-006 data and checkpoint asset verification: manifest, sizes, SHA-256 digests and dataset content (notebook cells 12-13).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import csv
import dataclasses
import fnmatch
import gzip
import hashlib
import json
import re
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Optional

from .config import _atomic_write_json, new_run_key, ResolvedConfig, sanitize_value, SnapshotError
from .verification import RUN_MANIFEST


ASSET_STAGE = "data_assets"
ASSET_REASONS = (
    "missing",
    "not_a_file",
    "size_mismatch",
    "checksum_mismatch",
    "unpinned",
    "row_count",
    "sequence_length",
    "alphabet",
    "schema",
    "manifest_invalid",
    "drive_mount",
    "download_failed",
    "package_size",
    "package_unreadable",
    "member_missing",
    "member_crc",
    "no_source",
    "disk_space",
    "ram_budget",
)
DATA_ASSETS_SCHEMA_VERSION = 1
HASH_CHUNK_BYTES = 8 * 1024 * 1024
DRIVE_MOUNT_ROOT = "/content/drive"
SEQUENCE_ALPHABET_PATTERN = re.compile(r"[^ACGT]")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
CRC32_PATTERN = re.compile(r"[0-9a-f]{8}")
REQUIRED_ASSET_ROLES = ("dataset", "train_data", "atac_oracle", "pretrained", "oracle_ft", "oracle_eval")
UNEXPECTED_ASSET_PATTERNS = ("protein_*", "pmpnn", "proteindpo_data")
TRUST_MODEL = "trust_on_first_use"


class AssetError(RuntimeError):
    """A data or checkpoint asset failed verification. The message never holds a URL or home path."""

    def __init__(self, reason: str, rel_path: str, message: str, *, stage: Optional[str] = None) -> None:
        if reason not in ASSET_REASONS:
            raise ValueError(f"unknown asset error reason {reason!r}")
        super().__init__(sanitize_value(f"{ASSET_STAGE} [{reason}] {rel_path}: {message}"))
        self.stage = ASSET_STAGE if stage is None else stage
        self.reason = reason
        self.rel_path = rel_path


@dataclass(frozen=True)
class AssetSpec:
    role: str
    rel_path: str
    size: int
    sha256: Optional[str]
    zip_crc32: str


@dataclass(frozen=True)
class ManifestSpec:
    schema_version: int
    zip_size_bytes: int
    zip_root: str
    expected_rows: int
    sequence_length: int
    assets: tuple


@dataclass(frozen=True)
class AssetRecord:
    role: str
    size: int
    sha256: str
    pinned: bool
    zip_crc32: str


@dataclass(frozen=True)
class DatasetReport:
    rows_by_file: dict
    seq_len: int
    columns_by_file: dict


# Values come from the read-only probe of DRAKES_data.zip (ETag 1728258360437076d). The publisher gives
# no checksum, so the pins are trust-on-first-use and the zip CRC32 values give an independent cross-check.
# The two oracle checkpoints share one size, so only the SHA-256 can tell them apart. Pin them after the
# record run (record_manifest on the real files) by pasting the digests below.
DATA_MANIFEST = {
    "schema_version": DATA_ASSETS_SCHEMA_VERSION,
    "zip_size_bytes": 5_664_604_723,
    "zip_root": "data_and_model/",
    "expected_rows": 735_156,
    "sequence_length": 200,
    "assets": [
        {
            "role": "dataset",
            "rel_path": "mdlm/gosai_data/dataset.csv.gz",
            "size": 51_010_456,
            "sha256": "76e98147061a4422cbec81445b4cdd18cf5c7a01bbb8c5897719fcc9956f0094",
            "zip_crc32": "13bd2f2c",
        },
        {
            "role": "train_data",
            "rel_path": "mdlm/gosai_data/processed_data/gosai_all.csv",
            "size": 193_491_671,
            "sha256": "8c8da98dddd5d466611aaf545d9a8c7be5e6c638e3acfe35759117e0bfa1ae92",
            "zip_crc32": "e1ba3a07",
        },
        {
            "role": "atac_oracle",
            "rel_path": "mdlm/gosai_data/binary_atac_cell_lines.ckpt",
            "size": 286_037_558,
            "sha256": "6d1b21f1a2ec894c012aa3fef8b024463693b4e330ce9d2755b3b6f4456b932b",
            "zip_crc32": "70cd4277",
        },
        {
            "role": "pretrained",
            "rel_path": "mdlm/outputs_gosai/pretrained.ckpt",
            "size": 53_439_340,
            "sha256": "00e6998fe729ca38390d02a3811221bc33d0de6751070e1dade819b4ae1f5129",
            "zip_crc32": "ba09dffa",
        },
        {
            "role": "oracle_ft",
            "rel_path": "mdlm/outputs_gosai/lightning_logs/reward_oracle_ft.ckpt",
            "size": 2_758_725_779,
            "sha256": None,
            "zip_crc32": "2996a09c",
        },
        {
            "role": "oracle_eval",
            "rel_path": "mdlm/outputs_gosai/lightning_logs/reward_oracle_eval.ckpt",
            "size": 2_758_725_779,
            "sha256": None,
            "zip_crc32": "8d2038e1",
        },
    ],
}


def _is_plain_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _manifest_error(message: str) -> AssetError:
    return AssetError("manifest_invalid", "<manifest>", message)


def _validate_asset_path(rel_path: Any) -> str:
    if not isinstance(rel_path, str) or not rel_path.strip() or "\x00" in rel_path or "\\" in rel_path:
        raise _manifest_error("rel_path must be a non-empty POSIX path string")
    if PurePosixPath(rel_path).is_absolute() or PureWindowsPath(rel_path).drive:
        raise _manifest_error(f"rel_path {rel_path!r} must be relative")
    parts = PurePosixPath(rel_path).parts
    if not parts or any(part in ("..", ".") for part in parts) or "//" in rel_path:
        raise _manifest_error(f"rel_path {rel_path!r} must not contain '..', '.' or empty parts")
    return PurePosixPath(rel_path).as_posix()


def parse_manifest(raw: Any) -> ManifestSpec:
    """Validate a raw manifest mapping and return it as immutable specs."""
    if not isinstance(raw, Mapping):
        raise _manifest_error("manifest must be an object")
    expected_keys = {"schema_version", "zip_size_bytes", "zip_root", "expected_rows", "sequence_length", "assets"}
    if set(raw) != expected_keys:
        raise _manifest_error(f"manifest keys must be exactly {sorted(expected_keys)}")
    if not _is_plain_int(raw["schema_version"]) or raw["schema_version"] != DATA_ASSETS_SCHEMA_VERSION:
        raise _manifest_error(f"schema_version must be {DATA_ASSETS_SCHEMA_VERSION}")
    for key in ("zip_size_bytes", "expected_rows", "sequence_length"):
        if not _is_plain_int(raw[key]) or raw[key] <= 0:
            raise _manifest_error(f"'{key}' must be a positive integer")
    if not isinstance(raw["zip_root"], str) or not raw["zip_root"].endswith("/"):
        raise _manifest_error("zip_root must be a string ending in '/'")
    if not isinstance(raw["assets"], (list, tuple)):
        raise _manifest_error("assets must be a list")
    specs, roles, paths = [], set(), set()
    for entry in raw["assets"]:
        if not isinstance(entry, Mapping) or set(entry) != {"role", "rel_path", "size", "sha256", "zip_crc32"}:
            raise _manifest_error("each asset needs exactly role, rel_path, size, sha256, zip_crc32")
        role = entry["role"]
        if role not in REQUIRED_ASSET_ROLES:
            raise _manifest_error(f"unknown role {role!r}")
        rel_path = _validate_asset_path(entry["rel_path"])
        if role in roles or rel_path in paths:
            raise _manifest_error(f"duplicate role or path for {role!r}")
        roles.add(role)
        paths.add(rel_path)
        if not _is_plain_int(entry["size"]) or entry["size"] <= 0:
            raise _manifest_error(f"size for {role!r} must be a positive integer")
        sha256 = entry["sha256"]
        if sha256 is not None and (not isinstance(sha256, str) or SHA256_PATTERN.fullmatch(sha256) is None):
            raise _manifest_error(f"sha256 for {role!r} must be 64 lowercase hex characters or null")
        crc32 = entry["zip_crc32"]
        if not isinstance(crc32, str) or CRC32_PATTERN.fullmatch(crc32) is None:
            raise _manifest_error(f"zip_crc32 for {role!r} must be 8 lowercase hex characters")
        specs.append(AssetSpec(role, rel_path, entry["size"], sha256, crc32))
    if roles != set(REQUIRED_ASSET_ROLES):
        raise _manifest_error(f"roles must be exactly {list(REQUIRED_ASSET_ROLES)}, got {sorted(roles)}")
    return ManifestSpec(
        schema_version=raw["schema_version"],
        zip_size_bytes=raw["zip_size_bytes"],
        zip_root=raw["zip_root"],
        expected_rows=raw["expected_rows"],
        sequence_length=raw["sequence_length"],
        assets=tuple(specs),
    )


def write_manifest(run_dir: Path, manifest: ManifestSpec) -> Path:
    """Write data_manifest.json atomically into a run directory the caller created."""
    path = run_dir / "data_manifest.json"
    _atomic_write_json(path, dataclasses.asdict(manifest))
    return path


DATASET_RULES = {
    "dataset": {"columns": ("seq", "hepg2", "k562", "sknsh", "chrom"), "alphabet": True},
    "train_data": {"columns": ("seq", "hepg2", "k562", "sknsh"), "alphabet": True},
}


def sha256_file(path: Path, chunk_size: int = HASH_CHUNK_BYTES) -> str:
    """Hash a file in fixed-size chunks so memory does not grow with file size."""
    if not _is_plain_int(chunk_size) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    digest = hashlib.sha256()
    buffer = bytearray(chunk_size)
    view = memoryview(buffer)
    with path.open("rb", buffering=0) as handle:
        while count := handle.readinto(view):
            digest.update(view[:count])
    return digest.hexdigest()


def _asset_file(data_root: Path, rel_path: str) -> Path:
    return data_root.joinpath(*PurePosixPath(rel_path).parts)


def _reject_drive_mount(data_root: Path) -> None:
    for candidate in (data_root.as_posix(), data_root.resolve().as_posix()):
        if candidate == DRIVE_MOUNT_ROOT or candidate.startswith(DRIVE_MOUNT_ROOT + "/"):
            raise AssetError("drive_mount", "<data_root>", "verification must run on local disk, not under the Drive mount")


def _preflight(data_root: Path, specs) -> None:
    """Check presence and size for every file before any hashing starts."""
    for spec in specs:
        path = _asset_file(data_root, spec.rel_path)
        if not path.exists():
            raise AssetError("missing", spec.rel_path, "file not found under the data root")
        if not path.is_file():
            raise AssetError("not_a_file", spec.rel_path, "path exists but is not a regular file")
        observed = path.stat().st_size
        if observed != spec.size:
            raise AssetError("size_mismatch", spec.rel_path, f"size {observed} differs from expected {spec.size}")


def verify_assets(data_root: Path, manifest: ManifestSpec, *, strict: bool = True) -> dict:
    """Return {rel_path: AssetRecord}. Presence and size pass for all files before the first hash.

    Content checks never run here, so a corrupt file never reaches a parser.
    """
    _reject_drive_mount(data_root)
    _preflight(data_root, manifest.assets)
    records = {}
    for spec in manifest.assets:
        digest = sha256_file(_asset_file(data_root, spec.rel_path))
        if spec.sha256 is None:
            if strict:
                raise AssetError("unpinned", spec.rel_path, f"no pinned SHA-256; recorded {digest}")
        elif digest != spec.sha256:
            raise AssetError(
                "checksum_mismatch",
                spec.rel_path,
                f"expected {spec.sha256[:12]}, observed {digest[:12]}",
            )
        records[spec.rel_path] = AssetRecord(spec.role, spec.size, digest, spec.sha256 is not None, spec.zip_crc32)
    return records


def find_unexpected_assets(data_root: Path) -> list:
    """List protein-package entries at the top of the data root. A warning, never a failure."""
    if not data_root.is_dir():
        return []
    return sorted(
        entry.name
        for entry in data_root.iterdir()
        if any(fnmatch.fnmatchcase(entry.name, pattern) for pattern in UNEXPECTED_ASSET_PATTERNS)
    )


def record_manifest(data_root: Path, manifest: ManifestSpec, *, include_pinned: bool = False) -> dict:
    """Hash unpinned entries (and pinned ones when asked) and print a copy-ready fragment.

    It never edits the manifest cell: a function that rewrites its own source would be hidden state.
    """
    _reject_drive_mount(data_root)
    targets = [spec for spec in manifest.assets if include_pinned or spec.sha256 is None]
    _preflight(data_root, targets)
    digests = {spec.rel_path: sha256_file(_asset_file(data_root, spec.rel_path)) for spec in targets}
    print("Copy-ready SHA-256 values for DATA_MANIFEST (trust on first use):")
    print(json.dumps(digests, indent=2))
    return digests


def _open_dataset_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("rt", encoding="utf-8", newline="")


def _scan_dataset(path: Path, rel_path: str, rule: dict, expected_rows: int, seq_len: int):
    """Stream one CSV and return (row_count, header). Counts rows with the csv reader, not raw lines."""
    rows = 0
    try:
        with _open_dataset_text(path) as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is None:
                raise AssetError("schema", rel_path, "file is empty")
            absent = [name for name in rule["columns"] if name not in header]
            if absent:
                raise AssetError("schema", rel_path, f"missing columns {absent}")
            seq_index, width = header.index("seq"), len(header)
            for row in reader:
                rows += 1
                if len(row) != width:
                    raise AssetError("schema", rel_path, f"row {rows} has {len(row)} fields, expected {width}")
                seq = row[seq_index]
                if len(seq) != seq_len:
                    raise AssetError("sequence_length", rel_path, f"row {rows} has length {len(seq)}, expected {seq_len}")
                if rule["alphabet"] and SEQUENCE_ALPHABET_PATTERN.search(seq):
                    raise AssetError("alphabet", rel_path, f"row {rows} holds a symbol outside A, C, G, T")
    except (OSError, EOFError, zlib.error, csv.Error, UnicodeDecodeError) as exc:
        raise AssetError("schema", rel_path, f"unreadable after {rows} rows ({type(exc).__name__})") from exc
    if rows != expected_rows:
        raise AssetError("row_count", rel_path, f"{rows} data rows, expected exactly {expected_rows}")
    return rows, header


def check_dataset(data_root: Path, manifest: ManifestSpec) -> DatasetReport:
    """Stream both CSVs for header, row count, sequence length, and alphabet. Run after verify_assets."""
    rows_by_file, columns_by_file = {}, {}
    for spec in manifest.assets:
        rule = DATASET_RULES.get(spec.role)
        if rule is None:
            continue
        rows, header = _scan_dataset(
            _asset_file(data_root, spec.rel_path), spec.rel_path, rule, manifest.expected_rows, manifest.sequence_length
        )
        rows_by_file[spec.rel_path] = rows
        columns_by_file[spec.rel_path] = header
    return DatasetReport(rows_by_file, manifest.sequence_length, columns_by_file)


def run_data_assets(
    config: ResolvedConfig,
    *,
    strict: bool = True,
    manifest_raw: Optional[Mapping] = None,
    data_root: Optional[Path] = None,
) -> dict:
    """Verify all six assets, write data_manifest.json and data_assets.json, and return the report.

    A failed run keeps a failed report and re-raises. No MLflow import or run happens here.
    """
    run_key = new_run_key(ASSET_STAGE, "verify", config.seed)
    run_dir = config.snapshot_path(run_key).parent
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        raise SnapshotError(f"could not create run directory for '{run_key}': {exc}") from exc
    root = config.path("data_root") if data_root is None else data_root
    entry = {"run_key": run_key, "kind": ASSET_STAGE, "status": "started"}
    RUN_MANIFEST.append(entry)
    report = {
        "schema_version": DATA_ASSETS_SCHEMA_VERSION,
        "stage": ASSET_STAGE,
        "run_key": run_key,
        "status": "started",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "strict": strict,
        "trust_model": TRUST_MODEL,
        "manifest_sha256": None,
        "records": {},
        "digests": {},
        "dataset": None,
        "unexpected": [],
        "failure": None,
    }
    report_path = run_dir / "data_assets.json"
    try:
        manifest = parse_manifest(DATA_MANIFEST if manifest_raw is None else manifest_raw)
        report["manifest_sha256"] = sha256_file(write_manifest(run_dir, manifest))
        records = verify_assets(root, manifest, strict=strict)
        report["records"] = {rel: dataclasses.asdict(record) for rel, record in records.items()}
        report["digests"] = {rel: record.sha256 for rel, record in records.items()}
        report["dataset"] = dataclasses.asdict(check_dataset(root, manifest))
        report["unexpected"] = find_unexpected_assets(root)
        report["status"] = "pass"
    except AssetError as exc:
        report["status"] = "fail"
        report["failure"] = {"reason": exc.reason, "rel_path": exc.rel_path, "message": str(exc)}
        entry["status"] = "failed"
        try:
            _atomic_write_json(report_path, sanitize_value(report))
        except SnapshotError as storage_error:
            print(f"WARNING: could not store the failed data_assets report: {storage_error}")
        raise
    entry["status"] = "completed"
    _atomic_write_json(report_path, sanitize_value(report))
    return {**report, "report_path": report_path}


def format_data_assets(result: dict) -> str:
    """Render the per-file table, counts, and warnings. Digests are shortened to 12 characters."""
    lines = [f"data_assets [{result['status']}] strict={result['strict']} trust model: {result['trust_model']}"]
    lines.append(f"  {'role':<12} {'size (bytes)':>14}  {'sha256':<12}  pinned")
    for record in result["records"].values():
        lines.append(f"  {record['role']:<12} {record['size']:>14,}  {record['sha256'][:12]:<12}  {record['pinned']}")
    dataset = result["dataset"]
    if dataset is not None:
        lines.append(f"  rows: {dataset['rows_by_file']} | sequence length: {dataset['seq_len']}")
    if result["unexpected"]:
        lines.append(f"  WARN unexpected protein-package entries (not used by this project): {result['unexpected']}")
    if result["failure"] is not None:
        lines.append(f"  FAIL {result['failure']['message']}")
    lines.append("  Pins are trust on first use: the publisher gives no checksum; zip CRC32 values and sizes cross-check them.")
    return "\n".join(lines)
