"""
Step 1: convert the authors' PyTorch checkpoints into JAX weight files (run once).

Needs PyTorch on the CPU only:   pip install torch --index-url https://download.pytorch.org/whl/cpu

    python scripts/01_convert_checkpoints.py --root /content/drive/MyDrive/sdpo_runs

Creates <root>/jax_weights/ with pretrained_diffusion.pkl and one .pkl per oracle.
If an oracle uses a model type the JAX port does not support, the script says so;
you can then run with --oracle-backend torch for that experiment.
"""

from _common import base_parser, config_from_args

from sdpo_dna.jax_sdpo.config import DATA_FILE_NAMES, JAX_WEIGHT_FILES
from sdpo_dna.jax_sdpo.data import find_file
from sdpo_dna.jax_sdpo.torch_conversion import convert_diffusion_checkpoint, convert_oracle_checkpoint


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--overwrite", action="store_true", help="convert again even if the output exists")
    args = parser.parse_args()
    config = config_from_args(args)
    data_dir, weights_dir = config.paths.data_dir, config.paths.weights_dir

    failures = []
    for role, output_name in JAX_WEIGHT_FILES.items():
        output = weights_dir / output_name
        if output.is_file() and not args.overwrite:
            print(f"{output_name} already exists, skipping (use --overwrite to redo it)")
            continue
        source = find_file(data_dir, DATA_FILE_NAMES[role])
        print(f"\nConverting {source.name} ...")
        try:
            if role == "pretrained":
                convert_diffusion_checkpoint(source, output)
            else:
                convert_oracle_checkpoint(source, output)
        except ValueError as error:
            print(f"  NOT converted: {error}")
            failures.append(role)

    if failures:
        print(f"\nThese could not be converted to JAX: {failures}. Use --oracle-backend torch.")
    else:
        print("\nAll checkpoints converted. Next: scripts/02_check_oracle_parity.py")


if __name__ == "__main__":
    main()
