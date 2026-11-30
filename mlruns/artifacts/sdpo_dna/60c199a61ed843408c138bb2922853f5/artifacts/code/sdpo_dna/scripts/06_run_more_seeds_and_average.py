"""
Run extra seeds (default: 1 and 2), then average every finished seed with the paper.

You already finished seed 0. This script:
  1. runs seeds 1 and 2 through pretrained eval + Stages 1–3 (skips anything done),
  2. loads Stage-3 metrics for every seed that has them (including seed 0),
  3. prints the mean (+/- std) next to paper Table 1 (SDPO row).

On Colab / Drive (recommended from your Mac):

    python scripts/colab_run.py up --tpu v5e1
    python scripts/colab_run.py more-seeds

Or directly on a runtime:

    python scripts/06_run_more_seeds_and_average.py --root /content/drive/MyDrive/sdpo_runs
    python scripts/06_run_more_seeds_and_average.py --root ... --average-only
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from _common import base_parser, config_from_args

from sdpo_dna.jax_sdpo.config import PAPER_STAGES
from sdpo_dna.jax_sdpo.metrics import PAPER_TABLE_1
from sdpo_dna.jax_sdpo.pipeline import Evaluator, load_training_data, run_dir, run_stage, stage_weights

METRICS = ("pred_activity_median", "atac_acc_percent", "kmer3_corr", "app_log_lik_median")


def stage3_metrics_path(config, seed: int) -> Path:
    return config.paths.runs_dir / f"seed{seed}" / "stage3" / "stage3_metrics.json"


def run_one_seed(seed: int, base_config, training_data, evaluator: Evaluator):
    """Pretrained eval + Stages 1–3 for one seed. Skips steps that already have metrics."""
    config = replace(base_config, train=replace(base_config.train, seed=seed))
    evaluator.config = config
    print(f"\n################ seed {seed} ################")

    pretrained_folder = config.paths.runs_dir / f"seed{seed}" / "pretrained"
    if not (pretrained_folder / "pretrained_metrics.json").is_file():
        evaluator(stage_weights(config, 0), "pretrained", pretrained_folder)
    else:
        print(f"Seed {seed}: pretrained already evaluated, skipping.")

    for number, stage in PAPER_STAGES.items():
        folder = run_dir(config, number)
        metrics_file = folder / f"stage{number}_metrics.json"
        if metrics_file.is_file():
            print(f"Seed {seed}: stage {number} already finished, skipping.")
            continue
        run_stage(stage, config, training_data if number == 1 else None)
        evaluator(stage_weights(config, number), f"stage{number}", folder)

    path = stage3_metrics_path(config, seed)
    if not path.is_file():
        raise SystemExit(f"Seed {seed}: expected {path} after training, but it is missing.")
    return json.loads(path.read_text())


def collect_finished_seeds(config, seeds) -> dict:
    """Load stage3_metrics.json for every seed that has finished."""
    results = {}
    for seed in seeds:
        path = stage3_metrics_path(config, seed)
        if path.is_file():
            results[seed] = json.loads(path.read_text())
            print(f"Including seed {seed} from {path}")
        else:
            print(f"Seed {seed}: no Stage-3 metrics yet ({path})")
    return results


def print_average(results: dict):
    if not results:
        raise SystemExit("No finished seeds to average.")
    seeds = sorted(results)
    print(f"\n=== Final SDPO model, mean over seeds {seeds} ===")
    print(f"{'metric':<24}{'ours':>12}{'paper':>10}{'spread':>16}")
    summary = {"seeds": seeds, "metrics": {}}
    for metric in METRICS:
        values = [results[seed][metric] for seed in seeds]
        mean = float(np.mean(values))
        std = float(np.std(values)) if len(values) > 1 else 0.0
        spread = f"+/- {std:.3f}" if len(values) > 1 else ""
        print(f"{metric:<24}{mean:>12.3f}{PAPER_TABLE_1['sdpo'][metric]:>10}{spread:>16}")
        summary["metrics"][metric] = {
            "mean": mean,
            "std": std,
            "per_seed": {str(seed): results[seed][metric] for seed in seeds},
            "paper": PAPER_TABLE_1["sdpo"][metric],
        }
    return summary


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2],
                        help="extra seeds to train (default: 1 2)")
    parser.add_argument("--average-with", type=int, nargs="+", default=[0, 1, 2],
                        help="seeds to include in the final average if their Stage-3 "
                             "metrics exist (default: 0 1 2)")
    parser.add_argument("--average-only", action="store_true",
                        help="do not train; only average whatever Stage-3 results exist")
    args = parser.parse_args()

    base_config = config_from_args(args)

    if not args.average_only:
        training_data = load_training_data(base_config)
        evaluator = Evaluator(base_config, training_data)
        for seed in args.seeds:
            run_one_seed(seed, base_config, training_data, evaluator)

    results = collect_finished_seeds(base_config, args.average_with)
    summary = print_average(results)

    out = base_config.paths.runs_dir / "average_seeds_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
