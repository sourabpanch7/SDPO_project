"""
Step 3: evaluate a model with the paper's protocol (640 sequences, Table 1 metrics).

    # the pretrained model (paper Table 1, first row)
    python scripts/03_evaluate.py --root /content/drive/MyDrive/sdpo_runs --stage 0

    # the model after Stage 1, 2 or 3 of the same seed
    python scripts/03_evaluate.py --root /content/drive/MyDrive/sdpo_runs --stage 3

Add --jaspar to also compute the JASPAR motif correlation (needs the gReLU library).
"""

from _common import base_parser, config_from_args

from sdpo_dna.jax_sdpo.pipeline import Evaluator, run_dir, stage_weights


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--stage", type=int, default=0, choices=(0, 1, 2, 3), help="0 = pretrained model")
    parser.add_argument("--jaspar", action="store_true")
    args = parser.parse_args()
    config = config_from_args(args)

    name = "pretrained" if args.stage == 0 else f"stage{args.stage}"
    folder = config.paths.runs_dir / f"seed{args.seed}" / "pretrained" if args.stage == 0 else run_dir(config, args.stage)
    evaluator = Evaluator(config)
    evaluator(stage_weights(config, args.stage), name, folder, with_jaspar=args.jaspar)


if __name__ == "__main__":
    main()
