"""C-004 datasets: HumanEval from human-eval, MBPP splits and the MBPP-train stub prompts (notebook cell 10).

Extracted from the definition cells of sdpo_code_colab_execution.ipynb; the notebook imports this module.
"""

import ast
import gzip
import importlib.metadata
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import atomic_write_text, read_jsonl, ResolvedConfig


MBPP_DATASET_ID = "google-research-datasets/mbpp"
EXPECTED_SPLIT_SIZES = {("full", "train"): 374, ("full", "test"): 500, ("sanitized", "test"): 257}
HUMANEVAL_EXPECTED_PROBLEMS = 164


def load_humaneval() -> list[dict[str, Any]]:
    """The 164 HumanEval problems bundled with the human-eval package (no network needed)."""
    spec = importlib.util.find_spec("human_eval")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("human-eval is not installed; run the dependency cell")
    data_path = Path(next(iter(spec.submodule_search_locations))) / "data" / "HumanEval.jsonl.gz"
    with gzip.open(data_path, "rt", encoding="utf-8") as handle:
        problems = [json.loads(line) for line in handle if line.strip()]
    if len(problems) != HUMANEVAL_EXPECTED_PROBLEMS:
        raise RuntimeError(f"expected {HUMANEVAL_EXPECTED_PROBLEMS} HumanEval problems, found {len(problems)}")
    return problems


def load_mbpp_split(config_name: str, split: str, cache_dir: Path) -> list[dict[str, Any]]:
    """Load an MBPP split from the JSONL cache, or from the Hub once and cache it."""
    cache = Path(cache_dir) / f"mbpp_{config_name}_{split}.jsonl"
    rows = read_jsonl(cache)
    if not rows:
        from datasets import load_dataset

        rows = [dict(row) for row in load_dataset(MBPP_DATASET_ID, config_name, split=split)]
        atomic_write_text(cache, "".join(json.dumps(row) + "\n" for row in rows))
    expected = EXPECTED_SPLIT_SIZES.get((config_name, split))
    if expected is not None and len(rows) != expected:
        raise RuntimeError(f"MBPP {config_name}/{split}: expected {expected} rows, found {len(rows)}")
    return rows


def normalize_text(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def build_stub_prompt(text: str, code: str, tests: Sequence[str]) -> dict[str, str]:
    """A HumanEval-style stub: reference imports, the tested function's signature, the task and one example."""
    tree = ast.parse(code.replace("\r\n", "\n").expandtabs(4))
    source = code.replace("\r\n", "\n").expandtabs(4)
    functions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    target = next((fn for fn in functions if re.search(rf"\b{re.escape(fn.name)}\s*\(", tests[0])), None)
    if target is None:
        raise ValueError("no function from the reference solution is called by the first test")
    imports = [ast.get_source_segment(source, node) for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    prefix = "async def" if isinstance(target, ast.AsyncFunctionDef) else "def"
    signature = f"{prefix} {target.name}({ast.unparse(target.args)}):"
    doc = " ".join(text.split()).replace('"""', "'''")
    example = " ".join(tests[0].split()).replace('"""', "'''")
    header = "\n".join(imports) + "\n\n\n" if imports else ""
    prompt = f'{header}{signature}\n    r"""{doc}\n    For example:\n    {example}\n    """\n'
    compile(prompt + "    pass\n", "<stub>", "exec")
    return {"prompt": prompt, "entry_point": target.name}


def build_mbpp_items(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Turn MBPP rows (full or sanitized) into prompt/test items. Returns the items and skip counts."""
    items, skipped = [], Counter()
    for row in rows:
        text = row.get("text") or row.get("prompt") or ""
        tests = list(row.get("test_list") or [])
        if not text or not tests:
            skipped["missing_text_or_tests"] += 1
            continue
        try:
            stub = build_stub_prompt(text, row["code"], tests)
        except SyntaxError:
            skipped["reference_does_not_parse"] += 1
            continue
        except ValueError:
            skipped["no_tested_function"] += 1
            continue
        items.append({
            "task_id": f"MBPP/{row['task_id']}",
            "text": text,
            "prompt": stub["prompt"],
            "entry_point": stub["entry_point"],
            "tests": tests,
            "setup_code": row.get("test_setup_code") or "",
            "test_imports": list(row.get("test_imports") or []),
        })
    return items, dict(skipped)


def load_training_items(config: ResolvedConfig) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """MBPP full/train items with ids and exact texts disjoint from both MBPP test splits."""
    cache_dir = config.path("data_cache")
    train_rows = load_mbpp_split("full", "train", cache_dir)
    held_out = load_mbpp_split("full", "test", cache_dir) + load_mbpp_split("sanitized", "test", cache_dir)
    held_out_ids = {row["task_id"] for row in held_out}
    held_out_texts = {normalize_text(row.get("text") or row.get("prompt") or "") for row in held_out}
    items, skipped = build_mbpp_items(train_rows)
    overlapping_ids = [item["task_id"] for item in items if int(item["task_id"].split("/")[1]) in held_out_ids]
    if overlapping_ids:
        raise RuntimeError(f"training task ids overlap the MBPP test splits: {overlapping_ids[:5]}")
    kept = [item for item in items if normalize_text(item["text"]) not in held_out_texts]
    humaneval_names = {problem["entry_point"] for problem in load_humaneval()}
    report = {
        "train_rows": len(train_rows),
        "items_built": len(items),
        "skipped": skipped,
        "dropped_text_overlap_with_test": len(items) - len(kept),
        "entry_point_names_shared_with_humaneval": sorted({item["entry_point"] for item in kept} & humaneval_names),
    }
    limit = config.settings.rollout.max_prompts
    if limit is not None:
        kept = kept[:limit]
    report["items_used"] = len(kept)
    return kept, report


def load_mbpp_eval_items(config: ResolvedConfig) -> list[dict[str, Any]]:
    items, _skipped = build_mbpp_items(load_mbpp_split("sanitized", "test", config.path("data_cache")))
    return items
