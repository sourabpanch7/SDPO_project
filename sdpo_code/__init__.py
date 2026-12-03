"""SDPO for code generation with the masked diffusion model Open-dCoder-0.5B (fredzzp/open-dcoder-0.5B).

Subpackages
    harness      the scripts' library that produced the results in results/colab_results (baseline evaluation,
                 the official Open-dLLM p2 sampler, stage-1 LoRA-SDPO training)
    colab        the library behind sdpo_code_colab_execution.ipynb (configuration, fixed grader, datasets, model and
                 p2 sampler port, SDPO objective, MLflow tracking, stages, offline checks)
    log_results  logs the attached Colab results to the `sdpo_code` MLflow experiment

Importing `sdpo_code` imports nothing heavy; torch, transformers and peft are imported where they are used.
"""

__version__ = "0.2.0"
