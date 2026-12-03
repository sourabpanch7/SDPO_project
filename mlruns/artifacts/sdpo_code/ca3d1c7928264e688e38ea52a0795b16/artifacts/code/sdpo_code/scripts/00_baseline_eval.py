#!/usr/bin/env python
"""Evaluate pretrained Open-dCoder on HumanEval and MBPP (Pass@1) before fine-tuning."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # the repository root holds sdpo_code/
sys.path.insert(0, str(ROOT))

from sdpo_code.harness.config import DEFAULT_ROOT, EvalConfig, GenConfig, run_dir
from sdpo_code.harness.evaluate import evaluate_pass_at_1
from sdpo_code.harness.model import load_model, runtime_summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=DEFAULT_ROOT,
                        help="Drive folder for metrics and samples")
    parser.add_argument("--run-name", default="baseline",
                        help="subdir under root/runs/")
    parser.add_argument("--benchmarks", nargs="+", default=["humaneval", "mbpp"],
                        choices=["humaneval", "mbpp"])
    parser.add_argument("--max-problems", type=int, default=None,
                        help="cap problems per benchmark (smoke test)")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--timeout", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true",
                        help="alias for --max-problems 8")
    parser.add_argument("--adapter", default=None,
                        help="LoRA adapter directory to load on the base model")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.quick and args.max_problems is None:
        args.max_problems = 8

    out = run_dir(args.root, args.run_name)
    runtime = runtime_summary()
    print("=== runtime ===", flush=True)
    print(json.dumps(runtime, indent=2), flush=True)
    if not runtime["cuda_available"]:
        raise SystemExit("CUDA GPU required for Open-dCoder baseline on Colab.")

    print(f"\nLoading model ...", flush=True)
    model, tokenizer, device = load_model()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
        print(f"Loaded LoRA adapter {args.adapter}", flush=True)
    print(f"Loaded on {device}. Writing results to {out}", flush=True)

    gen = GenConfig(
        max_new_tokens=args.max_new_tokens,
        steps=args.steps,
        temperature=args.temperature,
    )
    eval_cfg = EvalConfig(
        timeout_seconds=args.timeout,
        seed=args.seed,
        max_problems=args.max_problems,
    )

    summaries = []
    for name in args.benchmarks:
        print(f"\n=== {name} Pass@1 ===", flush=True)
        summary = evaluate_pass_at_1(
            model, tokenizer, device, name, gen, eval_cfg, out_dir=out)
        summaries.append(summary)
        print(json.dumps({
            "benchmark": summary["benchmark"],
            "pass_at_1_percent": summary["pass_at_1_percent"],
            "num_passed": summary["num_passed"],
            "num_problems": summary["num_problems"],
            "wall_seconds": summary["wall_seconds"],
            "mean_gen_seconds": summary["mean_gen_seconds"],
            "status_counts": summary["status_counts"],
        }, indent=2), flush=True)

    combined = {
        "runtime": runtime,
        "benchmarks": summaries,
        "published_open_dcoder_reference": {
            "humaneval_pass1": 20.8,
            "humaneval_pass10": 38.4,
            "mbpp_pass1": 16.7,
            "mbpp_pass10": 38.4,
            "note": "Published numbers from Open-dLLM README; compare to our harness carefully.",
        },
    }
    path = out / "baseline_summary.json"
    path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"\nWrote {path}", flush=True)
    print("=== DONE ===", flush=True)


if __name__ == "__main__":
    main()
