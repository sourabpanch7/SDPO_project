"""
Step 5: the whole paper experiment in one command.

For each seed: evaluate the pretrained model, run Stages 1, 2, 3 (paper Table 5),
evaluate after every stage, and finally print the average over seeds next to
paper Table 1. Finished stages are skipped, so you can rerun it after a disconnect.

    python scripts/05_run_paper_pipeline.py --root /content/drive/MyDrive/sdpo_runs --seeds 0 1 2
"""

import json
from dataclasses import replace

import numpy as np
from _common import base_parser, config_from_args

from sdpo_dna.jax_sdpo.config import PAPER_STAGES
from sdpo_dna.jax_sdpo.metrics import PAPER_TABLE_1
from sdpo_dna.jax_sdpo.pipeline import Evaluator, load_training_data, run_dir, run_stage, stage_weights

METRICS = ("pred_activity_median", "atac_acc_percent", "kmer3_corr", "app_log_lik_median")


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()
    base_config = config_from_args(args)
    training_data = load_training_data(base_config)
    evaluator = Evaluator(base_config, training_data)

    final_results = []
    for seed in args.seeds:
        config = replace(base_config, train=replace(base_config.train, seed=seed))
        evaluator.config = config
        print(f"\n################ seed {seed} ################")

        pretrained_folder = config.paths.runs_dir / f"seed{seed}" / "pretrained"
        if not (pretrained_folder / "pretrained_metrics.json").is_file():
            evaluator(stage_weights(config, 0), "pretrained", pretrained_folder)

        for number, stage in PAPER_STAGES.items():
            folder = run_dir(config, number)
            metrics_file = folder / f"stage{number}_metrics.json"
            if metrics_file.is_file():
                print(f"Stage {number} already finished and evaluated, skipping.")
                continue
            run_stage(stage, config, training_data if number == 1 else None)
            evaluator(stage_weights(config, number), f"stage{number}", folder)

        final_results.append(json.loads((run_dir(config, 3) / "stage3_metrics.json").read_text()))

    print(f"\n=== Final SDPO model, mean over seeds {args.seeds} ===")
    print(f"{'metric':<24}{'ours':>12}{'paper':>10}")
    for metric in METRICS:
        values = [result[metric] for result in final_results]
        spread = f" (+/- {np.std(values):.3f})" if len(values) > 1 else ""
        print(f"{metric:<24}{np.mean(values):>12.3f}{PAPER_TABLE_1['sdpo'][metric]:>10}{spread}")


if __name__ == "__main__":
    main()
