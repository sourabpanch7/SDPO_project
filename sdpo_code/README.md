# sdpo_code: SDPO for code generation with Open-dCoder-0.5B

LoRA-SDPO on the masked diffusion code model [`fredzzp/open-dcoder-0.5B`](https://huggingface.co/fredzzp/open-dcoder-0.5B),
evaluated on HumanEval pass@1 with the official Open-dLLM `p2` sampler on a Colab T4.

| Folder | What it holds |
|---|---|
| `harness/` | The scripts' library (was the top-level `sdpo_code` package; now `sdpo_code.harness`): model loading, the official p2 generation, the evaluation loop and sandbox, MBPP preference data, the SDPO loss. It produced every result in `results/`. |
| `scripts/` | `00_baseline_eval.py` (HumanEval/MBPP pass@1, `--adapter` for a LoRA), `01_train_sdpo_lora.py` (stage 1), `colab_run.py` (drives a Colab GPU from a terminal). Run them from this folder. |
| `colab/` | The library behind `notebooks/sdpo_code_colab_execution.ipynb`: every former definition cell (map below). |
| `notebooks/` | `sdpo_code_colab_execution.ipynb` (thin: it imports `sdpo_code.colab`) and `sdpo_code_colab_baseline.ipynb` (runs the baseline script). |
| `log_results.py` | Logs `results/colab_results` into the `sdpo_code` MLflow experiment (`python -m sdpo_code.log_results`). |
| `results/colab_results/` | The Colab results: first-harness `runs/baseline*`, `baseline_p2_summary.json`, the stage-1 adapter (`sdpo_lora_stage1.tar.gz`), the stage-1 HumanEval samples and metrics, `BASELINE_NOTES.md`, `colab_jobs/`. |
| `tests/` | `test_code_colab_package.py`: imports, the 13 offline checks, portable-store tracking. |
| `docs/` | `notebook_notes.md` (decisions and model facts). |

## Results (logged in experiment `sdpo_code`)

| Run | HumanEval pass@1 | Grader |
|---|---|---|
| `baseline` (first harness, 24 steps for 256 tokens) | 0/164 | broken sampling; superseded |
| `baseline_p2` | 27/164 = 16.46 % | legacy |
| `stage1-eval-humaneval` (LoRA r16, 400 steps, beta 0.5) | 33/164 = 20.12 % | legacy |
| `rescore-stage1_humaneval_partial` | **40/164 = 24.39 %** | fixed |

The legacy grader ran `prompt + completion.lstrip()`. That makes a completion whose first line is code an
IndentationError, so it was scored as `syntax`. The fixed grader (`colab/grading.py`) reproduces all 164 legacy labels
of the stage-1 samples and scores 40 passes. The baseline p2 samples were not uploaded, so 16.46 % cannot be re-graded
yet, and 16.46 -> 20.12 is not a like-for-like comparison. The first-harness samples re-grade to 0 % as well:
the output itself is broken. Published Open-dCoder numbers: HumanEval 20.8, MBPP 16.7.

Runs `baseline_quick` and `baseline` came from an earlier revision of the harness (before the p2 port); their
`code/` artifact is the current harness and is tagged `code_note` accordingly. `baseline_p2` and
`stage1-eval-humaneval` have no recorded run time, so they carry the logging time and a `timestamps_source` tag.

## `sdpo_code.colab` module map

| Notebook section | Module | Checks (runner) |
|---|---|---|
| C-001 configuration | `config.py` | `checks/config_checks.py` (`run_config_checks()`) |
| check harness | `verification.py` (`VERIFICATION_TABLE`, `STAGE_RESULTS`, `STAGE_ERRORS`, `run_check`, `reset_verification`) | |
| C-003 grading | `grading.py` | `checks/grading_checks.py` |
| C-004 datasets | `data.py` | `checks/data_checks.py` |
| C-005 model, attention patch, p2 sampler | `model.py`, `probes.py` (stage S wiring probes) | `checks/model_checks.py` |
| C-006 SDPO objective and training | `train.py` | `checks/train_checks.py` |
| C-007 MLflow tracking | `tracking.py`, `deps.py` | `checks/package_checks.py` |
| C-008 stages | `stages.py` (stage functions, `eval_metrics_for_mlflow`, `eval_params`, `StageLog`), `env_check.py` | |

### Changes made while splitting (everything else is moved verbatim)

* `stage_record(config, ...)` and `eval_params(config, lm)` take the configuration and model they used to read from
  notebook globals; the live cells pass `CONFIG` and `LM`.
* `log_stage`, `stage_enabled` and `mark_stage` were functions in the tracking cell that rebound the global
  `TRACKING_ERROR`. They are now methods of `stages.StageLog`, which the tracking cell binds to the same names, and the
  final report reads `STAGE_LOG.error`.
* The toy-model classes of the C-005 checks get `None` placeholders without torch, so the check modules import
  everywhere (the checks themselves still report NOT RUN).
* Experiment name: D-C2 resolves to `sdpo_code` (was `SDPO-code`).
* `tracking.py`: relative artifact roots stay next to the database, and `setup_tracking(..., log_code=True)`, used by
  the live cell, adds the `sdpo_code.colab` code and the notebooks to every run under `code/`.

The notebook was run end to end on a CPU with only stage R enabled (`env_check.require_gpu=false`), before and after
the split. Both runs gave the same 15 PASS rows (including `C3-STAGE1`: legacy labels reproduced, fixed 40/164), the
same stage results and the same MLflow runs and metrics.

## Running

```bash
cd sdpo_code
python scripts/colab_run.py up          # T4 + Drive + code + libraries (uploads this module into /content/SDPO_project)
python scripts/colab_run.py baseline    # HumanEval + MBPP pass@1
python scripts/colab_run.py download    # into results/colab_results
```

Notebook: open `notebooks/sdpo_code_colab_execution.ipynb` from inside the repository (or set `SDPO_PROJECT_ROOT`).
On Colab, upload or clone the repository to `/content/SDPO_project` first (or set `SDPO_REPO_URL`).
