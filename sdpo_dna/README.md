# sdpo_dna: SDPO for DNA enhancer design

Paper Table 1 (DNA, row SDPO) reproduced on a Colab TPU with a JAX port, plus the Colab T4 execution and improvement
notebooks for the authors' PyTorch upstream.

| Folder | What it holds |
|---|---|
| `jax_sdpo/` | The JAX port (was `sdpo_jax/sdpo`, imported as `sdpo`; now `sdpo_dna.jax_sdpo`): model, diffusion, SDPO loss, training, Enformer oracles, metrics, the three-stage pipeline. Explained step by step in `docs/jax_sdpo.md`. |
| `scripts/` | Numbered steps `00`-`06` and `colab_run.py` (drives a Colab TPU from a terminal). Run them from this folder. |
| `colab/` | The library behind `notebooks/sdpo_dna_colab_execution.ipynb` and `notebooks/sdpo_dna_colab_improvements.ipynb`: every former definition cell, one module per backlog item (map below). |
| `notebooks/` | The two T4 notebooks (thin: they import `sdpo_dna.colab`) and `sdpo_jax_colab_tpu.ipynb` (runs the scripts on a TPU). |
| `log_results.py` | Logs `results/colab_results` into the `sdpo_dna` MLflow experiment (`python -m sdpo_dna.log_results`). |
| `results/colab_results/` | The Colab TPU results: `runs/seed{0,1,2}/{pretrained,stage1,stage2,stage3}` (metrics, configs, 640 sequences each), `runs/average_seeds_summary.json`, `colab_jobs/log.txt`, and the same files as `sdpo_results.tar.gz`. |
| `tests/` | JAX unit tests, the PyTorch parity tests, and `test_dna_colab_package.py` (imports, all 127 offline checks, portable-store tracking, the log parser). |
| `docs/` | `jax_sdpo.md` (the port's README), `mlflow_tracking_notes.md`, `improvement_notebook_notes.md`. |

## Results (logged in experiment `sdpo_dna`)

| Metric | Seed 0 | Seed 1 | Seed 2 | Mean +/- std | Paper |
|---|---|---|---|---|---|
| Pred-Activity (median) | 5.815 | 6.084 | 5.401 | 5.766 +/- 0.281 | 6.30 |
| ATAC-Acc (%) | 96.25 | 98.28 | 95.00 | 96.51 +/- 1.35 | 94.8 |
| 3-mer corr | 0.931 | 0.915 | 0.938 | 0.928 +/- 0.010 | 0.900 |
| App-Log-Lik (median) | -257.70 | -251.89 | -258.37 | -255.99 +/- 2.91 | -246 |

JASPAR correlation was not run (it needs gReLU). Runs: `jax-tpu-seed<s>` parents with nested `seed<s>-pretrained`
and `seed<s>-stage{1,2,3}` (stage configuration, 294-point stage-1 loss curve from the Colab log, evaluation metrics,
paper deltas, Tier-0 diagnostics of the 640 sequences, the log excerpt, the sequences, and the code), and the summary
run `dna_25112026151856`.

## `sdpo_dna.colab` module map

| Notebook section | Module | Checks (runner) |
|---|---|---|
| BL-001 configuration authority | `config.py` | `checks/config_checks.py` (`run_config_checks(CONFIG)`) |
| shared check harness | `verification.py` (`VERIFICATION_TABLE`, `RUN_MANIFEST`, `run_check`, `reset_verification`) | |
| BL-002 runtime verification | `env_check.py` | `checks/env_checks.py`, live T4: `checks/env_live_checks.py` |
| BL-006 data and checkpoint assets | `data_assets.py` | `checks/data_assets_checks.py` |
| BL-007 package acquisition | `acquisition.py` | `checks/acquisition_checks.py` |
| BL-008 RAM while loading | `ram.py` | `checks/ram_checks.py` |
| BL-009 smoke test | `smoke.py` | `checks/smoke_checks.py` |
| BL-011 / BL-012 MLflow tracking | `tracking.py`, `deps.py` | `checks/tracking_checks.py` |
| BL-013 to BL-018 improvements | `improvements/{reward,objective,inference,diagnostics,runner,variants}.py` | `checks/improvement_checks.py` |

Both notebooks share these modules. The configuration schema is the improvements notebook's, a superset of the
execution notebook's: its added `reward`, `preference` and `inference` groups default to the baseline recipe.

### Changes made while splitting (everything else is moved verbatim)

* The few definitions that read notebook globals now take them as arguments: `check_consumer_path_sites`,
  `check_real_bad_checksum_rejected`, `check_data_root_config`, `check_real_package_content` and
  `check_config_ceiling` take the configuration, and the live T4 checks take `ENV_CHECK_RESULT`.
* `check_derivation_and_legacy_scan` scans the configuration module's source instead of the IPython cell history.
  The hashing counter of the BL-006 checks patches `sha256_file` in the data-assets module, which is where
  `verify_assets` and `record_manifest` look it up.
* Eight source-scan checks (`B6/B7/B8/B9/B18-BL003`, `B8/B9/B18-NOMLFLOW`) could not run in a notebook, because
  `inspect.getsource` has no cell source there. As modules they run, which exposed two defects in the checks:
  `inspect.cleandoc` stripped the body indent so parsing always failed (now `textwrap.dedent`), and a docstring that
  says "MLflow" counted as a tracking call (now only code tokens are scanned, `verification.source_mentions`). All
  eight now pass.
* Experiment name: D2 resolves to `sdpo_dna` (was `SDPO`).
* `tracking.py`: an experiment whose artifact root is relative (the shipped `mlflow.db`) writes artifacts next to the
  database rather than relative to the working directory. `setup_tracking(..., log_code=True)`, which the live cell
  uses, adds the `sdpo_dna.colab` code and the notebooks to every run under `code/`.

Checks that depend on the machine: `B2-AC1` fails below Python 3.14, because env_check adds a
`python-3.14-target-not-met` warning (it fails the same way in the original notebook). `B8-AC3` measures system-wide
RAM and can miss its breach when another process frees memory.

## Running

```bash
cd sdpo_dna
pip install -r requirements-tpu.txt                    # JAX port (TPU); see docs/jax_sdpo.md for every step
python scripts/03_evaluate.py --root $ROOT --stage 0
python scripts/04_train_stage.py --root $ROOT --stage 1
python scripts/colab_run.py up                          # or drive a Colab TPU from this terminal
```

Notebooks: open `notebooks/*.ipynb` from inside the repository (or set `SDPO_PROJECT_ROOT`); on Colab, upload or
clone the repository to `/content/SDPO_project` first (or set `SDPO_REPO_URL`). The first code cell makes
`sdpo_dna` importable.
