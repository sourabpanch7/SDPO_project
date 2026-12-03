"""Small helpers shared by the numbered scripts."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

# Let the scripts `import sdpo_dna` without installing anything: the repository root holds the package.
PROJECT_FOLDER = Path(__file__).resolve().parents[1]  # sdpo_dna/
REPOSITORY_ROOT = PROJECT_FOLDER.parent
sys.path.insert(0, str(REPOSITORY_ROOT))

# Show every printed line immediately, even when output goes to a log file or pipe.
sys.stdout.reconfigure(line_buffering=True)

from sdpo_dna.jax_sdpo.config import make_config  # noqa: E402
from sdpo_dna.jax_sdpo.devices import describe_devices  # noqa: E402


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="sdpo_runs",
                        help="folder that holds data, converted weights and results (e.g. a Google Drive folder)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (the paper averages seeds 0, 1, 2)")
    parser.add_argument("--oracle-backend", choices=("jax", "torch"), default="jax",
                        help="run the reward models in JAX (TPU) or in the original PyTorch")
    parser.add_argument("--quick-test", action="store_true",
                        help="tiny sizes (few samples, few steps) to check that everything runs; "
                             "the numbers are meaningless")
    return parser


def config_from_args(args, **train_overrides):
    config = make_config(args.root, seed=args.seed, oracle_backend=args.oracle_backend, **train_overrides)
    if getattr(args, "quick_test", False):
        config = replace(
            config,
            diffusion=replace(config.diffusion, sampling_steps=16),
            eval=replace(config.eval, num_sample_batches=2, samples_per_batch=16, likelihood_steps=16),
            train=replace(config.train, log_every_steps=10, checkpoint_every_steps=50),
        )
        print("QUICK TEST MODE: tiny sizes, results are not meaningful.")
    print(f"Devices: {describe_devices()}")
    print(f"Project folder: {Path(args.root).resolve()}")
    return config
