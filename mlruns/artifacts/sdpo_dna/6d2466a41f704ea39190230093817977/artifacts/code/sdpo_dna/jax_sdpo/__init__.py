"""
SDPO (Stepwise Decomposition Preference Optimization) for DNA design, in JAX.

Paper: "Discrete Diffusion Trajectory Alignment via Stepwise Decomposition",
Han et al., ICLR 2026. Authors' PyTorch code: github.com/hanjq17/discrete-diffusion-sdpo

Files in this package, in the order you might read them:
    config.py           all settings, with the paper's values
    data.py             DNA letters <-> numbers, loading CSV files
    layers.py           basic layers (linear, conv, norms) as plain functions
    diffusion_model.py  the CNN that predicts hidden DNA letters
    diffusion.py        masking, sampling, likelihood (the diffusion part)
    sdpo_loss.py        the SDPO loss from the paper
    training.py         the training loop with checkpoints
    enformer_oracle.py  the reward models, ported to JAX
    oracles.py          one interface for JAX or PyTorch reward models
    metrics.py          the numbers in paper Table 1
    evaluation.py       generate, score and summarize
    pipeline.py         the three paper stages glued together
"""

import jax

# On TPUs, JAX multiplies float32 matrices with reduced (bfloat16) precision by
# default because it is faster. To reproduce the paper we want the same numbers as
# the authors' float32 PyTorch code, so we ask for full precision everywhere.
jax.config.update("jax_default_matmul_precision", "highest")

__version__ = "1.0.0"
