"""
Step 4: train one SDPO stage with the paper's settings (Table 5).

    python scripts/04_train_stage.py --root /content/drive/MyDrive/sdpo_runs --stage 1
    python scripts/04_train_stage.py --root /content/drive/MyDrive/sdpo_runs --stage 2
    python scripts/04_train_stage.py --root /content/drive/MyDrive/sdpo_runs --stage 3

Stage 2 and 3 first generate 10,000 sequences with the previous stage's model and
score them with the finetune oracle. If Colab disconnects, run the same command
again: training continues from the last checkpoint.

You can change any paper setting, e.g. for a quick test or a beta ablation:
    --beta 0.4 --batch-size 200 --epochs 1 --learning-rate 1e-5
"""

from _common import base_parser, config_from_args

from sdpo_dna.jax_sdpo.config import stage_config
from sdpo_dna.jax_sdpo.pipeline import Evaluator, load_training_data, run_stage, stage_weights


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--stage", type=int, required=True, choices=(1, 2, 3))
    parser.add_argument("--beta", type=float)
    parser.add_argument("--batch-size", type=int, help="N in the paper")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--num-relabeled-samples", type=int, help="Stages 2/3 only (paper: 10000)")
    parser.add_argument("--max-train-rows", type=int, help="Stage 1 only: use just the first rows of the data")
    parser.add_argument("--share-mask", action="store_true",
                        help="model and reference hide the same letters (paper equation) instead of upstream behaviour")
    parser.add_argument("--reproduce-zero-grad-bug", action="store_true",
                        help="copy the missing optimizer.zero_grad() of the authors' Stage 2/3 script")
    parser.add_argument("--skip-eval", action="store_true", help="do not evaluate after training")
    args = parser.parse_args()

    config = config_from_args(
        args,
        share_mask_between_model_and_reference=args.share_mask,
        reproduce_missing_zero_grad_bug=args.reproduce_zero_grad_bug,
    )
    stage = stage_config(args.stage, beta=args.beta, batch_size=args.batch_size, epochs=args.epochs,
                         learning_rate=args.learning_rate, num_relabeled_samples=args.num_relabeled_samples)
    training_data = load_training_data(config, max_rows=args.max_train_rows) if args.stage == 1 else None
    folder = run_stage(stage, config, training_data)
    if not args.skip_eval:
        Evaluator(config)(stage_weights(config, args.stage), f"stage{args.stage}", folder)


if __name__ == "__main__":
    main()
