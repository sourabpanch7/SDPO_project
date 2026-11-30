# Module split and the two-experiment MLflow store (2026-12-01)

The uploaded project (calude.zip) is restructured into two self-contained modules at the repository root, `sdpo_dna` and `sdpo_code`. It ships with a new `mlflow.db` that holds two experiments, `sdpo_dna` and `sdpo_code`. MLflow's built-in Default experiment cannot be deleted, so it is also present.

## Layout
- `sdpo_dna/`
  - `jax_sdpo/`: the JAX port (was `sdpo_jax/sdpo`, imported as `sdpo`)
  - `colab/`: every definition cell of the two DNA T4 notebooks. Modules: config, verification, env_check, data_assets, acquisition, ram, smoke, tracking, deps, `improvements/*`, and `checks/*` with one `run_*_checks` per section.
  - `scripts/`, `notebooks/`, `tests/`, `results/colab_results/`, `docs/`, and `log_results.py`
- `sdpo_code/`
  - `harness/`: the scripts' library (was the top-level `sdpo_code` package)
  - `colab/`: every definition cell of `sdpo_code_colab_execution.ipynb`
  - `scripts/`, `notebooks/`, `tests/`, `results/`, `docs/`, and `log_results.py`
- The notebooks are thin. A bootstrap cell finds the repository root (`SDPO_PROJECT_ROOT` / `SDPO_REPO_URL`), section cells import the modules and call the check runners, and the live cells are kept.

## Decisions
- Experiment names: D2 is now `sdpo_dna` (was `SDPO`), and D-C2 is now `sdpo_code` (was `SDPO-code`).
- Artifact roots are stored relative to the database (`mlruns/artifacts/<experiment>`), so the store is portable. Run `mlflow ui` in the folder that holds `mlflow.db`, and pick "Model training" in MLflow 3.18. The experiments have the tag `mlflow.experimentKind=custom_model_development`.
- Both `colab/tracking.py` modules resolve a relative root against the store's folder, not the working directory. `setup_tracking(..., log_code=True)` is used by the live cells. It attaches the colab code and notebooks under `code/`, with a MANIFEST and the tag `code_sha256`.
- `log_results.py` (both modules) logs the attached results with their original Colab file times. It is idempotent: a run's identity is the SHA-256 of its result files.
  - DNA runs: the parents `jax-tpu-seed{0,1,2}`, nested runs per checkpoint (stage-1 loss curve of 294 points, Tier-0 diagnostics), and the summary `dna_25112026151856`. The summary is carried over from the reference db and matches its params, metrics, histories and times exactly.
  - Code runs: `baseline_quick` and `baseline` (first harness, superseded), `baseline_p2`, and `sdpo_lora_stage1`. The last one has three nested runs: train (with the adapter), eval at 20.12% with the legacy grader, and the stage-R rescore at 24.39% (40/164, legacy labels reproduced at 1.0).

## Verification
- DNA notebooks: before and after the split, the offline-check verification tables are identical: 127 rows for the improvements notebook and 100 for the execution notebook. The exception is 8 source-scan checks, which went from NOT RUN to PASS. Two defects in those checks were fixed: `cleandoc` changed to `dedent`, and docstring mentions of "MLflow" no longer count as calls.
- Code notebook: it was run end to end on CPU with only the rescore stage enabled. Before and after, it gives the same 15 PASS rows, the same stage results, and the same MLflow runs and metrics.
- Store check: every metric and parameter matches the source JSONs, there are 26 code manifests (372 files), and the store was opened from a copied folder and through the `mlflow ui` REST API. pytest result: 23 passed, 4 skipped (PyTorch parity).
- Two checks depend on the environment. B2-AC1 fails below Python 3.14, as it did before. B8-AC3 measures system-wide RAM and can be flaky.

## Open
- The baseline p2 HumanEval samples are still missing, so 16.46% has not been re-graded.
- The TPU notebook clones branch `vijay` and runs `%cd /content/SDPO_project/sdpo_dna`. That branch needs the new layout pushed.