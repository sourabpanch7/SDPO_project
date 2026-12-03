"""SDPO for DNA enhancer design (Han et al., ICLR 2026, arXiv 2507.04832).

Subpackages
    jax_sdpo   the JAX/TPU re-implementation that produced the results in results/colab_results
               (model, diffusion, SDPO loss, training, Enformer oracles, evaluation, the three-stage pipeline)
    colab      the library behind the Colab T4 notebooks in notebooks/ (configuration authority, runtime and asset
               checks, smoke test, MLflow tracking, the improvement proposals and their offline checks)
    log_results  logs the attached Colab results to the `sdpo_dna` MLflow experiment

Importing `sdpo_dna` imports nothing heavy; `sdpo_dna.jax_sdpo` needs JAX, `sdpo_dna.colab` only the standard
library (MLflow and torch are imported lazily where they are used).
"""

__version__ = "1.1.0"
