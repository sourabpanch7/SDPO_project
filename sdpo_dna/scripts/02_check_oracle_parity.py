"""
Step 2 (strongly recommended, run once): prove the JAX oracles give the same scores
as the authors' PyTorch oracles, using the REAL checkpoints.

Needs PyTorch and the gReLU library:  pip install grelu==1.0.2 torch
(gReLU is only needed for this check and for --oracle-backend torch.)

    python scripts/02_check_oracle_parity.py --root /content/drive/MyDrive/sdpo_runs

It scores 256 real sequences with both versions and prints the largest difference.
Differences below about 1e-3 are normal float rounding; anything larger means the
port does not match and you should use --oracle-backend torch.
"""

import numpy as np
from _common import base_parser, config_from_args

from sdpo_dna.jax_sdpo.data import detokenize
from sdpo_dna.jax_sdpo.oracles import load_oracle
from sdpo_dna.jax_sdpo.pipeline import load_training_data

TOLERANCE = 1e-3


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--num-sequences", type=int, default=256)
    args = parser.parse_args()
    config = config_from_args(args)

    data = load_training_data(config, max_rows=50_000)
    rows = np.random.default_rng(0).choice(len(data), args.num_sequences, replace=False)
    sequences = detokenize(data.tokens[rows])

    all_good = True
    for role in ("oracle_finetune", "oracle_eval", "oracle_atac"):
        print(f"\nChecking {role} ...")
        jax_scores = load_oracle(role, config, backend="jax").predict(sequences)
        torch_scores = load_oracle(role, config, backend="torch").predict(sequences)
        difference = float(np.max(np.abs(jax_scores - torch_scores)))
        scale = float(np.max(np.abs(torch_scores)))
        status = "OK" if difference <= TOLERANCE * max(1.0, scale) else "MISMATCH"
        all_good &= status == "OK"
        print(f"  outputs {jax_scores.shape}, largest difference {difference:.2e} (values up to {scale:.2f}) -> {status}")
        if role == "oracle_eval":
            measured = data.rewards[rows]
            correlation = np.corrcoef(jax_scores[:, 0], measured)[0, 1]
            print(f"  sanity check: correlation with measured HepG2 activity = {correlation:.2f}")

    print("\nAll oracles match." if all_good else "\nAt least one oracle does not match: use --oracle-backend torch.")


if __name__ == "__main__":
    main()
