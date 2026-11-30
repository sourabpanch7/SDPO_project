"""BL-006 offline checks and the fixtures the later check modules share (notebook cell 14).

Extracted from the definition cells of sdpo_dna_colab_improvements.ipynb (a superset of
sdpo_dna_colab_execution.ipynb); the notebooks import this module.
"""

import ast
import contextlib
import copy
import csv
import dataclasses
import functools
import gzip
import hashlib
import inspect
import io
import json
import os
import shutil
import sys
import tempfile
import textwrap
import tracemalloc
import zlib
from pathlib import Path
from typing import Optional

from ..config import load_snapshot, resolve_config, ResolvedConfig, UnsafePathError
from ..data_assets import (
    _asset_file, AssetError, AssetRecord, AssetSpec, check_dataset, DATA_ASSETS_SCHEMA_VERSION,
    DATA_MANIFEST, DATASET_RULES, DatasetReport, DRIVE_MOUNT_ROOT, find_unexpected_assets,
    format_data_assets, ManifestSpec, parse_manifest, record_manifest, run_data_assets, sha256_file,
    SHA256_PATTERN, TRUST_MODEL, verify_assets, write_manifest,
)
from ..verification import CHECK_NOT_RUN, CheckSkipped, expect_error, run_check, RUN_MANIFEST


FIXTURE_ROWS = 5
FIXTURE_SEQ_LEN = 8
ORACLE_FIXTURE_BYTES = 64


def _fixture_seq(index: int, length: int = FIXTURE_SEQ_LEN) -> str:
    return ("ACGT" * length)[index % 4 : index % 4 + length]


def _csv_bytes(header: list, rows: list, *, compress: bool = False) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    raw = buffer.getvalue().encode("utf-8")
    return gzip.compress(raw, mtime=0) if compress else raw


def _drop_column(header: list, rows: list, name: Optional[str]):
    if name is None:
        return header, rows
    index = header.index(name)
    return (
        [value for position, value in enumerate(header) if position != index],
        [[value for position, value in enumerate(row) if position != index] for row in rows],
    )


def _write_fixture(
    root: Path,
    *,
    train_seqs: Optional[list] = None,
    dataset_seqs: Optional[list] = None,
    train_drop: Optional[str] = None,
    dataset_drop: Optional[str] = None,
    chrom: str = "chr1",
    unpinned_roles: tuple = (),
) -> dict:
    """Write six small files under root and return a raw manifest that matches them exactly."""
    default_seqs = [_fixture_seq(index) for index in range(FIXTURE_ROWS)]
    train_seqs = default_seqs if train_seqs is None else train_seqs
    dataset_seqs = default_seqs if dataset_seqs is None else dataset_seqs
    train_header, train_rows = _drop_column(
        ["", "seq", "hepg2", "k562", "sknsh"], [[i, s, 0.1, 0.2, 0.3] for i, s in enumerate(train_seqs)], train_drop
    )
    dataset_header, dataset_rows = _drop_column(
        ["", "chrom", "seq", "hepg2", "k562", "sknsh"],
        [[i, chrom, s, 0.1, 0.2, 0.3] for i, s in enumerate(dataset_seqs)],
        dataset_drop,
    )
    contents = {
        "dataset": _csv_bytes(dataset_header, dataset_rows, compress=True),
        "train_data": _csv_bytes(train_header, train_rows),
        "atac_oracle": b"atac" * 16,
        "pretrained": b"pre" * 20,
        "oracle_ft": b"A" * ORACLE_FIXTURE_BYTES,
        "oracle_eval": b"B" * ORACLE_FIXTURE_BYTES,
    }
    assets = []
    for template in DATA_MANIFEST["assets"]:
        data = contents[template["role"]]
        path = _asset_file(root, template["rel_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        assets.append(
            {
                "role": template["role"],
                "rel_path": template["rel_path"],
                "size": len(data),
                "sha256": None if template["role"] in unpinned_roles else hashlib.sha256(data).hexdigest(),
                "zip_crc32": f"{zlib.crc32(data):08x}",
            }
        )
    return {
        "schema_version": DATA_ASSETS_SCHEMA_VERSION,
        "zip_size_bytes": 1,
        "zip_root": "data_and_model/",
        "expected_rows": FIXTURE_ROWS,
        "sequence_length": FIXTURE_SEQ_LEN,
        "assets": assets,
    }


def _rel(role: str) -> str:
    return next(asset["rel_path"] for asset in DATA_MANIFEST["assets"] if asset["role"] == role)


def _flip_first_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[0] ^= 0x01
    path.write_bytes(bytes(data))


def _assert_asset_error(reason: str, action, rel_path: Optional[str] = None) -> AssetError:
    try:
        action()
    except AssetError as exc:
        assert exc.reason == reason, f"expected reason {reason}, got {exc.reason}: {exc}"
        if rel_path is not None:
            assert exc.rel_path == rel_path, f"error names {exc.rel_path}, expected {rel_path}"
        return exc
    raise AssertionError(f"no AssetError({reason}) was raised")


@contextlib.contextmanager
def _count_hashing():
    """Count sha256_file calls to prove which failures happen before any hashing."""
    calls: list = []
    # verify_assets and record_manifest look sha256_file up in their own module, so the counter goes there.
    hashing_module = sys.modules[verify_assets.__module__]
    original = hashing_module.sha256_file

    def counting(path, *args, **kwargs):
        calls.append(path)
        return original(path, *args, **kwargs)

    hashing_module.sha256_file = counting
    try:
        yield calls
    finally:
        hashing_module.sha256_file = original


def check_bad_checksum_rejected() -> None:
    """A one-byte flip must raise checksum_mismatch. BL-034 calls this as the module check."""
    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace)
        manifest = parse_manifest(_write_fixture(root))
        assert set(verify_assets(root, manifest)) == {spec.rel_path for spec in manifest.assets}
        _flip_first_byte(_asset_file(root, _rel("pretrained")))
        _assert_asset_error("checksum_mismatch", lambda: verify_assets(root, manifest), _rel("pretrained"))


def check_real_bad_checksum_rejected(config: ResolvedConfig) -> None:
    source = _asset_file(config.path("data_root"), _rel("pretrained"))
    if not source.is_file():
        raise CheckSkipped(CHECK_NOT_RUN, "pretrained.ckpt is not present under the data root")
    spec = next(item for item in parse_manifest(DATA_MANIFEST).assets if item.role == "pretrained")
    single = dataclasses.replace(parse_manifest(DATA_MANIFEST), assets=(spec,))
    with tempfile.TemporaryDirectory() as workspace:
        target = _asset_file(Path(workspace), spec.rel_path)
        target.parent.mkdir(parents=True)
        shutil.copyfile(source, target)
        assert verify_assets(Path(workspace), single)[spec.rel_path].sha256 == spec.sha256
        _flip_first_byte(target)
        _assert_asset_error("checksum_mismatch", lambda: verify_assets(Path(workspace), single), spec.rel_path)


def check_presence_and_size() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        for case in ("missing", "size_mismatch", "not_a_file"):
            root = Path(workspace, case)
            manifest = parse_manifest(_write_fixture(root))
            victim = _asset_file(root, _rel("atac_oracle"))
            if case == "missing":
                victim.unlink()
            elif case == "size_mismatch":
                victim.write_bytes(victim.read_bytes() + b"x")
            else:
                victim.unlink()
                victim.mkdir()
            with _count_hashing() as calls:
                _assert_asset_error(case, lambda: verify_assets(root, manifest), _rel("atac_oracle"))
            assert not calls, f"{case}: {len(calls)} file(s) were hashed before the preflight failed"


def check_oracle_swap() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace)
        manifest = parse_manifest(_write_fixture(root))
        first, second = (_asset_file(root, _rel(role)) for role in ("oracle_ft", "oracle_eval"))
        assert first.stat().st_size == second.stat().st_size
        first_bytes, second_bytes = first.read_bytes(), second.read_bytes()
        first.write_bytes(second_bytes)
        second.write_bytes(first_bytes)
        _assert_asset_error("checksum_mismatch", lambda: verify_assets(root, manifest), _rel("oracle_ft"))


def check_unpinned_policy() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace)
        manifest = parse_manifest(_write_fixture(root, unpinned_roles=("oracle_ft",)))
        error = _assert_asset_error("unpinned", lambda: verify_assets(root, manifest), _rel("oracle_ft"))
        assert hashlib.sha256(b"A" * ORACLE_FIXTURE_BYTES).hexdigest() in str(error)
        records = verify_assets(root, manifest, strict=False)
        assert records[_rel("oracle_ft")].pinned is False
        assert all(SHA256_PATTERN.fullmatch(record.sha256) for record in records.values())
        assert [record.pinned for record in records.values()].count(False) == 1


def check_digests_recorded() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace)
        raw = _write_fixture(root)
        records = verify_assets(root, parse_manifest(raw))
        assert len(records) == 6
        for asset in raw["assets"]:
            assert records[asset["rel_path"]].sha256 == asset["sha256"]
            assert SHA256_PATTERN.fullmatch(records[asset["rel_path"]].sha256)


def check_manifest_invalid() -> None:
    def mutated(change) -> dict:
        raw = copy.deepcopy(DATA_MANIFEST)
        change(raw)
        return raw

    cases = {
        "duplicate path": lambda r: r["assets"][1].update(rel_path=r["assets"][0]["rel_path"]),
        "duplicate role": lambda r: r["assets"][1].update(role="dataset"),
        "unknown role": lambda r: r["assets"][1].update(role="extra"),
        "missing role": lambda r: r["assets"].pop(),
        "traversal path": lambda r: r["assets"][0].update(rel_path="../x.csv"),
        "absolute path": lambda r: r["assets"][0].update(rel_path="/etc/x.csv"),
        "backslash path": lambda r: r["assets"][0].update(rel_path="a\\b.csv"),
        "bad sha256": lambda r: r["assets"][0].update(sha256="xyz"),
        "uppercase sha256": lambda r: r["assets"][0].update(sha256="A" * 64),
        "short crc32": lambda r: r["assets"][0].update(zip_crc32="12"),
        "zero size": lambda r: r["assets"][0].update(size=0),
        "bool size": lambda r: r["assets"][0].update(size=True),
        "zero rows": lambda r: r.update(expected_rows=0),
        "string length": lambda r: r.update(sequence_length="200"),
        "wrong version": lambda r: r.update(schema_version=2),
        "extra key": lambda r: r.update(extra=1),
        "assets not a list": lambda r: r.update(assets="x"),
    }
    for label, change in cases.items():
        try:
            _assert_asset_error("manifest_invalid", lambda: parse_manifest(mutated(change)))
        except AssertionError as exc:
            raise AssertionError(f"{label}: {exc}") from exc
    _assert_asset_error("manifest_invalid", lambda: parse_manifest([]))
    manifest = parse_manifest(DATA_MANIFEST)
    assert len(manifest.assets) == 6 and manifest.expected_rows == 735_156 and manifest.sequence_length == 200


def check_drive_mount_rejected() -> None:
    manifest = parse_manifest(DATA_MANIFEST)
    drive_root = Path(DRIVE_MOUNT_ROOT, "MyDrive", "data_and_model")
    _assert_asset_error("drive_mount", lambda: verify_assets(drive_root, manifest))
    _assert_asset_error("drive_mount", lambda: record_manifest(drive_root, manifest))


def check_content_rejections() -> None:
    good = [_fixture_seq(index) for index in range(FIXTURE_ROWS)]
    cases = [
        ("truncated file", "row_count", {"train_seqs": good[:-1]}),
        ("truncated gz rows", "row_count", {"dataset_seqs": good[:-1]}),
        ("199-length row", "sequence_length", {"train_seqs": good[:2] + [good[2][:-1]] + good[3:]}),
        ("long row in gz", "sequence_length", {"dataset_seqs": good[:1] + [good[1] + "A"] + good[2:]}),
        ("N base", "alphabet", {"dataset_seqs": good[:1] + ["ACGTNCGT"] + good[2:]}),
        ("lowercase base", "alphabet", {"train_seqs": good[:3] + ["acgtacgt"] + good[4:]}),
        ("missing column", "schema", {"train_drop": "k562"}),
        ("missing chrom", "schema", {"dataset_drop": "chrom"}),
    ]
    with tempfile.TemporaryDirectory() as workspace:
        baseline = Path(workspace, "baseline")
        manifest = parse_manifest(_write_fixture(baseline))
        report = check_dataset(baseline, manifest)
        assert set(report.rows_by_file.values()) == {FIXTURE_ROWS} and report.seq_len == FIXTURE_SEQ_LEN
        quoted = Path(workspace, "quoted")
        quoted_manifest = parse_manifest(_write_fixture(quoted, chrom="chr\n1"))
        assert set(check_dataset(quoted, quoted_manifest).rows_by_file.values()) == {FIXTURE_ROWS}, "quoted newline skewed the count"
        for index, (label, reason, options) in enumerate(cases):
            root = Path(workspace, f"case{index}")
            raw = _write_fixture(root, **options)
            try:
                _assert_asset_error(reason, lambda: check_dataset(root, parse_manifest(raw)))
            except AssertionError as exc:
                raise AssertionError(f"{label}: {exc}") from exc
        root = Path(workspace, "rownumber")
        raw = _write_fixture(root, train_seqs=good[:2] + [good[2][:-1]] + good[3:])
        row_error = _assert_asset_error("sequence_length", lambda: check_dataset(root, parse_manifest(raw)))
        assert "row 3" in str(row_error), str(row_error)
        broken = Path(workspace, "broken_gz")
        raw = _write_fixture(broken)
        gz_path = _asset_file(broken, _rel("dataset"))
        gz_path.write_bytes(gz_path.read_bytes()[:-12])
        _assert_asset_error("schema", lambda: check_dataset(broken, parse_manifest(raw)), _rel("dataset"))
        empty = Path(workspace, "empty")
        raw = _write_fixture(empty)
        _asset_file(empty, _rel("train_data")).write_bytes(b"")
        _assert_asset_error("schema", lambda: check_dataset(empty, parse_manifest(raw)), _rel("train_data"))


def check_run_data_assets() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        config = resolve_config(base_path=workspace, environ={})
        root = config.path("data_root")
        raw = _write_fixture(root)
        (root / "pmpnn").mkdir()
        before = len(RUN_MANIFEST)
        result = run_data_assets(config, manifest_raw=raw)
        stored = load_snapshot(result["report_path"])
        assert stored["schema_version"] == DATA_ASSETS_SCHEMA_VERSION and stored["status"] == "pass"
        assert set(stored["digests"]) == {asset["rel_path"] for asset in raw["assets"]}
        assert all(SHA256_PATTERN.fullmatch(digest) for digest in stored["digests"].values())
        assert stored["trust_model"] == TRUST_MODEL and stored["unexpected"] == ["pmpnn"]
        assert stored["dataset"]["seq_len"] == FIXTURE_SEQ_LEN
        manifest_path = result["report_path"].with_name("data_manifest.json")
        assert stored["manifest_sha256"] == sha256_file(manifest_path)
        assert parse_manifest(json.loads(manifest_path.read_text(encoding="utf-8"))) == parse_manifest(raw)
        other_dir = Path(workspace, "other_manifest_dir")
        other_dir.mkdir()
        assert sha256_file(write_manifest(other_dir, parse_manifest(raw))) == stored["manifest_sha256"]
        assert "pass" in format_data_assets(result)
        for path in (result["report_path"], manifest_path):
            text = path.read_text(encoding="utf-8")
            for forbidden in ("://", workspace, json.dumps(workspace)[1:-1], str(Path.home())):
                assert forbidden not in text, f"'{forbidden}' leaked into {path.name}"
            assert not path.with_name(path.name + ".tmp").exists()
        assert [item["status"] for item in RUN_MANIFEST[before:]] == ["completed"]

        _flip_first_byte(_asset_file(root, _rel("dataset")))
        failure = _assert_asset_error("checksum_mismatch", lambda: run_data_assets(config, manifest_raw=raw))
        assert len(RUN_MANIFEST) == before + 2 and RUN_MANIFEST[-1]["status"] == "failed"
        failed_report = next(
            path
            for path in config.path("outputs").glob("data_assets-*/data_assets.json")
            if load_snapshot(path)["status"] == "fail"
        )
        failed = load_snapshot(failed_report)
        assert failed["failure"]["reason"] == "checksum_mismatch" and failed["digests"] == {}
        assert str(failure) == failed["failure"]["message"] and workspace not in str(failure)


def check_chunked_hashing() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        chunk = 1024 * 1024
        path = Path(workspace, "multi_chunk.bin")
        path.write_bytes(os.urandom(chunk * 5 + 7))
        small = Path(workspace, "small.bin")
        small.write_bytes(b"abc")
        assert sha256_file(small) == hashlib.sha256(b"abc").hexdigest()
        expected = hashlib.sha256(path.read_bytes()).hexdigest()
        tracemalloc.start()
        try:
            observed = sha256_file(path, chunk_size=chunk)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert observed == expected
        assert peak < 3 * chunk, f"peak {peak} bytes suggests a whole-file read"
        assert sha256_file(path) == expected


def check_find_unexpected() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace)
        assert find_unexpected_assets(root) == [] and find_unexpected_assets(root / "absent") == []
        (root / "mdlm").mkdir()
        for name in ("protein_data", "pmpnn", "proteindpo_data"):
            (root / name).mkdir()
        assert find_unexpected_assets(root) == ["pmpnn", "protein_data", "proteindpo_data"]


def check_record_manifest() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace)
        manifest = parse_manifest(_write_fixture(root, unpinned_roles=("oracle_ft", "oracle_eval")))
        with contextlib.redirect_stdout(io.StringIO()) as captured:
            digests = record_manifest(root, manifest)
            everything = record_manifest(root, manifest, include_pinned=True)
        assert set(digests) == {_rel("oracle_ft"), _rel("oracle_eval")} and len(everything) == 6
        assert digests[_rel("oracle_ft")] == hashlib.sha256(b"A" * ORACLE_FIXTURE_BYTES).hexdigest()
        assert _rel("oracle_ft") in captured.getvalue()
        _asset_file(root, _rel("oracle_eval")).unlink()
        with _count_hashing() as calls:
            _assert_asset_error("missing", lambda: record_manifest(root, manifest), _rel("oracle_eval"))
        assert not calls
        _asset_file(root, _rel("oracle_ft")).write_bytes(b"short")
        _assert_asset_error("size_mismatch", lambda: record_manifest(root, manifest), _rel("oracle_ft"))


def check_data_root_config(live_config: ResolvedConfig) -> None:
    config = resolve_config(base_path=live_config.base_path, environ={})
    assert config.derived_paths()["data_root"] == live_config.base_path / "data_and_model"
    with tempfile.TemporaryDirectory() as workspace:
        for value in ("/abs/data", "D:\\data", "../data"):
            expect_error(
                UnsafePathError, "paths.data_root", base_path=workspace, overrides={"paths": {"data_root": value}}, environ={}
            )


def check_real_package_content(config: ResolvedConfig) -> None:
    manifest = parse_manifest(DATA_MANIFEST)
    root = config.path("data_root")
    absent = [spec.rel_path for spec in manifest.assets if spec.role in DATASET_RULES and not _asset_file(root, spec.rel_path).is_file()]
    if absent:
        raise CheckSkipped(CHECK_NOT_RUN, f"real dataset files are not present: {len(absent)} of {len(DATASET_RULES)} missing")
    report = check_dataset(root, manifest)
    assert set(report.rows_by_file.values()) == {735_156} and report.seq_len == 200, report


def unguarded_union_annotations(source: str) -> list:
    """Return line numbers of `X | Y` annotations, which Python 3.9 cannot evaluate at definition time."""
    tree = ast.parse(source)
    if any(isinstance(node, ast.ImportFrom) and node.module == "__future__" for node in tree.body):
        return []
    found = []
    for node in ast.walk(tree):
        annotations = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            arguments = node.args
            every = arguments.posonlyargs + arguments.args + arguments.kwonlyargs + [arguments.vararg, arguments.kwarg]
            annotations += [arg.annotation for arg in every if arg is not None] + [node.returns]
        elif isinstance(node, ast.AnnAssign):
            annotations.append(node.annotation)
        for annotation in annotations:
            if annotation is not None and any(
                isinstance(part, ast.BinOp) and isinstance(part.op, ast.BitOr) for part in ast.walk(annotation)
            ):
                found.append(annotation.lineno)
    return found


def check_python39_safe_annotations() -> None:
    assert unguarded_union_annotations("def f(x: str | None) -> int | None: ...") == [1, 1]
    assert unguarded_union_annotations("from __future__ import annotations\ndef f(x: str | None): ...") == []
    assert unguarded_union_annotations("def f(x: Optional[str]) -> int: ...") == []
    objects = [AssetError, AssetSpec, ManifestSpec, AssetRecord, DatasetReport, parse_manifest, write_manifest, sha256_file,
               verify_assets, find_unexpected_assets, record_manifest, check_dataset, run_data_assets, format_data_assets]
    try:
        sources = [inspect.getsource(item) for item in objects]
    except (OSError, TypeError) as exc:
        raise CheckSkipped(CHECK_NOT_RUN, f"notebook source is unavailable here: {exc}") from exc
    offenders = [line for source in sources for line in unguarded_union_annotations(textwrap.dedent(source))]
    assert not offenders, f"unguarded X | Y annotations at relative lines {offenders}"


def run_data_assets_checks(config: ResolvedConfig) -> None:
    """Run the BL-006 checks."""
    run_check("B6-AC4", "bad checksum is rejected", "one-byte flip raises checksum_mismatch naming the file",
              "AssetError", "BL-034 module check", check_bad_checksum_rejected)
    run_check("B6-AC4", "bad checksum on the real pretrained.ckpt", "copy with one flipped byte is rejected",
              "AssetError", "BL-034", functools.partial(check_real_bad_checksum_rejected, config))
    run_check("B6-AC1", "presence and size before hashing", "missing, size_mismatch, not_a_file raised with zero hashes",
              "AssetError", "BL-007", check_presence_and_size)
    run_check("B6-AC2", "oracle swap detected", "same-size swapped oracles raise checksum_mismatch",
              "AssetError", "BL-009", check_oracle_swap)
    run_check("B6-AC2", "unpinned entry policy", "strict raises unpinned with the digest; non-strict passes unpinned",
              "AssetRecord", "BL-009", check_unpinned_policy)
    run_check("B6-AC2", "digest recorded for six files", "64-hex SHA-256 per file", "digests", "BL-009, BL-019",
              check_digests_recorded)
    run_check("B6-AC1", "manifest validation", "each invalid manifest raises manifest_invalid", "AssetError",
              "BL-034", check_manifest_invalid)
    run_check("B6-AC1", "Drive mount rejected", "drive_mount raised for a path under /content/drive", "AssetError",
              "BL-007", check_drive_mount_rejected)
    run_check("B6-AC3", "row count, length, alphabet, schema", "each bad fixture raises its named reason",
              "AssetError", "BL-008", check_content_rejections)
    run_check("B6-AC2", "stage report and manifest files", "data_assets.json and data_manifest.json; no URL or home path",
              "data_assets.json", "BL-009, BL-011", check_run_data_assets)
    run_check("B6-AC3", "real-package rows and length", "735156 rows and length 200 in both CSVs",
              "DatasetReport", "BL-008", functools.partial(check_real_package_content, config))
    run_check("B6-NFR", "chunked hashing", "matches hashlib; peak memory below three chunks",
              "digest", "NFR-P2", check_chunked_hashing)
    run_check("B6-AC1", "unexpected protein content", "listed for a seeded tree; empty for a clean root",
              "warning list", "BR-001", check_find_unexpected)
    run_check("B6-AC2", "record helper", "returns unpinned digests only; preflight before hashing",
              "digest fragment", "BL-006 Phase 7", check_record_manifest)
    run_check("B6-AC1", "data_root configuration", "BASE_PATH/data_and_model; absolute and .. rejected",
              "derived path", "BL-005, BL-007", functools.partial(check_data_root_config, config))
    run_check("B6-BL003", "Python 3.9-safe annotations", "no unguarded X | Y annotation in BL-006 cells",
              "scan result", "BL-003", check_python39_safe_annotations)
