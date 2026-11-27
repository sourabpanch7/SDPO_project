# SDPO for DNA: Colab Execution Notebook

`sdpo_dna_colab_execution.ipynb` prepares and checks a Google Colab T4 runtime for reproducing
**Stepwise Decomposition Preference Optimisation (SDPO)** fine-tuning on regulatory DNA sequences (the Gosai
enhancer dataset used by DRAKES). It runs the stages that must succeed before any long training job. Every run
is logged to MLflow.

1. **Configuration authority (BL-001).** One `BASE_PATH`, one seed, validated overrides, and a sanitized
   configuration snapshot for each run.
2. **Runtime verification (BL-002).** GPU, precision, VRAM, RAM, and disk checks that stop the run early.
3. **Package acquisition (BL-007).** Downloads `DRAKES_data.zip` with resume and fallbacks, then extracts only
   the six files the project needs.
4. **Asset verification (BL-006).** Checks size, SHA-256, row count, and sequence length against a pinned manifest.
5. **RAM logging (BL-008).** Measures memory while the 735,156-sequence dataset loads.
6. **Smoke test (BL-009).** Loads the pretrained checkpoint, samples, runs the oracles, and times a training-step
   ladder on the GPU.
7. **MLflow tracking (BL-011 / BL-012).** Logs a setup run, a smoke-test run, and the seed-averaged evaluation
   summary to the `SDPO` experiment.

Each stage has offline self-checks that run without a GPU or network access. Their results, and the live results,
go into one verification table that the final cell prints.

---

## Contents

- [Repository files](#repository-files)
- [Quick start](#quick-start)
- [Notebook layout](#notebook-layout)
- [Configuration](#configuration)
- [Pipeline stages](#pipeline-stages)
- [MLflow experiment tracking](#mlflow-experiment-tracking)
- [Current seed-averaged results](#current-seed-averaged-results)
- [Output layout](#output-layout)
- [Verification table and final report](#verification-table-and-final-report)
- [Requirements](#requirements)
- [Troubleshooting](#troubleshooting)
- [Known issues and open items](#known-issues-and-open-items)

---

## Repository files

| File | Purpose |
|---|---|
| `sdpo_dna_colab_execution.ipynb` | The execution notebook described here. |
| `create_mlflow_run.py` | Standalone script that logs `average_seeds_summary.json` as one MLflow run. The notebook logs the same run itself; the script stays useful outside the notebook. |
| `average_seeds_summary.json` | Evaluation metrics averaged over seeds 0, 1, 2, with per-seed values and the paper reference. The notebook reads it and logs it (see [Seed-averaged summary run](#seed-averaged-summary-run)). |
| `mlflow.db` | Reference MLflow SQLite store with the `SDPO` experiment and the first summary run (`dna_25112026151856`). |
| `requirements.txt` | Local environment for running the notebook: `ipykernel`, `nbclient`, `nbformat`, `numpy`, `mlflow>=3.0,!=3.17.0`. |
| `requirements-colab.draft.txt` | Draft Colab package list for the upstream training stack (`grelu==1.0.2`, `lightning`, `hydra-core`, `enformer-pytorch`, ...) plus `mlflow`. The notebook does not install it yet; see [Requirements](#requirements). |

---

## Quick start

### Google Colab (target runtime)

1. **Open the notebook in Colab.** Choose **Runtime → Change runtime type → T4 GPU**.
2. **Optional: pick a working root.** `BASE_PATH` defaults to the working directory (`/content` in Colab). To use
   another local folder, add a cell at the top and run it first:

   ```python
   import os
   os.environ["RDSR_RUNTIME_ROOT"] = "/content/sdpo_run"   # must be local disk, not the Drive mount
   ```

3. **Optional: stage the seed summary.** Put `average_seeds_summary.json` in `BASE_PATH/outputs/` or in
   `BASE_PATH` itself, and the notebook logs it as an MLflow run.
4. **Run everything.** Choose **Runtime → Run all**. The pre-dependency `env_check` stops the run straight away
   on a CPU runtime. Every later failure is recorded, and the final cell raises it after printing the report.
5. **Read the final report** (last cell). It prints the verification table, the run manifest, the MLflow runs
   logged in this session, and each stage's headline numbers.

On a first run, expect these results:

- The data package (`DRAKES_data.zip`, 5.66 GB) downloads from Dropbox. It needs about 20 GiB of free disk.
- The `data_assets` gate fails with reason `unpinned` until the two oracle checkpoint SHA-256 values are pinned.
  See [Pinning the oracle checksums](#pinning-the-oracle-checksums).
- The smoke test reports `NOT RUN` until the upstream clone (`BASE_PATH/SDPO_dna`, BL-004) and its path patches
  (BL-005) are in place.
- MLflow setup and run logging work from the first run, whatever happens upstream.

### Local machine

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute sdpo_dna_colab_execution.ipynb   # or open it in VS Code / Jupyter
```

The project targets Python 3.14 locally. The configuration code is valid on Python 3.10+, and the notebook prints
a warning on older interpreters. On a machine without a CUDA GPU, the run halts at the first live `env_check` with
`EnvCheckError(reason="no_gpu")`. This is by design: the offline self-checks in the earlier cells have already
run by then.

To run only the MLflow summary logging locally, without the notebook:

```bash
python create_mlflow_run.py   # reads average_seeds_summary.json next to the script, writes mlflow.db there
```

---

## Notebook layout

The notebook has two halves. First come the **definitions and offline self-checks** for each backlog item (BL).
These need no GPU or network. Then come the **live cells**, which run in a fixed order and depend on each other.

| # | Cell ID | Section | What it does |
|---|---|---|---|
| 0 | `db9f51e2` | BL-001 | Objective, hypothesis, and scope of the configuration authority. |
| 1 | `9833bbf0` | BL-001 | Prints the Python, platform, `numpy`, `torch`, and `mlflow` versions. |
| 2–4 | `aff408f3`, `0fb5c610`, `444d7e8e` | BL-001 | Settings schema, override validation, path derivation, seeding, budgets, snapshots. |
| 5 | `b4daa2d0` | BL-001 | Notes on the MLflow configuration. |
| 6 | `ca8540ae` | BL-001 | **Builds `CONFIG`**, applies decision D2 (experiment `SDPO`), prints the derived paths. |
| 7 | `39961f8d` | BL-001 | Configuration self-checks (AC1–AC4, overrides, budgets). |
| 8–10 | `b2a0c001`–`b2a0c003` | BL-002 | `env_check` definitions and fake-probe self-checks. |
| 11–14 | `b6a00001`–`b6a00004` | BL-006 | `DATA_MANIFEST`, asset verification, self-checks. |
| 15–18 | `b7a00001`–`b7a00004` | BL-007 | `PACKAGE_SOURCE`, download/extract logic, network-free self-checks. |
| 19–21 | `b8a00001`–`b8a00003` | BL-008 | RAM tracker and self-checks. |
| 22–25 | `b9a00001`–`b9a00004` | BL-009 | Smoke-test runner, upstream backend, fake-backend self-checks. |
| 26–27 | `b11a0001`, `b11a0002` | BL-011/012 | MLflow tracking description and definitions. |
| 28 | `b2a0c004` | **live** | `env_check` before dependencies. **Raises on failure**, so *Run all* stops here on a bad runtime. |
| 29 | `01f0acf1` | **live** | Dependency cell: installs `mlflow>=3.0,!=3.17.0` if it is missing or the wrong version. |
| 30 | `b2a0c005` | **live** | `env_check` again after dependencies, so an install cannot leave a stale verdict. |
| 31 | `b11a0003` | BL-011/012 | MLflow offline checks against a throwaway SQLite store (need `mlflow`, so they come after cell 29). |
| 32 | `b11a0004` | **live** | MLflow setup: store, `SDPO` experiment, `TRACKING_LOGGER`. |
| 33 | `b7a00005` | **live** | Package acquisition. |
| 34 | `b6a00005` | **live** | `data_assets` gate; then deletes or keeps the local zip. |
| 35 | `b8a00004` | **live** | RAM check while the dataset loads. |
| 36 | `b9a00005` | **live** | Smoke test; logs the smoke run through `TRACKING_LOGGER`. |
| 37 | `b12a0001` | **live** | Logs the setup run and the seed-averaged summary run. |
| 38 | `b2a0c006` | **live** | T4 hardware checks against `nvidia-smi`, `/proc/meminfo`, and disk. |
| 39 | `4a9ce334` | **live** | Final report: verification table, run manifest, MLflow runs, stage summaries; re-raises the first failure. |

The live cells record failures in variables (`ACQUISITION_ERROR`, `DATA_ASSETS_ERROR`, `RAM_CHECK_ERROR`,
`SMOKE_ERROR`, `TRACKING_ERROR`) instead of raising them. That way every later cell still runs and logs evidence,
and the final cell raises the first error after it has printed everything.

---

## Configuration

All later cells read their settings from the `CONFIG` object (`ResolvedConfig`) that cell 6 builds. No stage
hard-codes a path or a seed.

### Resolution order

1. **`BASE_PATH`** comes from the `base_path` argument, then the environment variable `RDSR_RUNTIME_ROOT`, then
   the current working directory. It is a trusted runtime choice and cannot be set through overrides.
2. **Settings** start from the schema defaults. Then the JSON object in the environment variable
   `RDSR_CONFIG_OVERRIDES` is applied, then the `overrides` argument. `CONFIG.override_sources` records which
   layers were applied.
3. **Decision D2:** if no layer set `tracking.experiment_name`, cell 6 sets it to `SDPO`. That is the experiment
   that `create_mlflow_run.py` and the reference `mlflow.db` use. The schema default stays `None`, so a
   configuration built without this decision still raises `DecisionUnresolvedError`.

Example: run seed 1 with fp16 and a larger RAM ceiling. Set these before cell 6 runs:

```python
import json, os
os.environ["RDSR_CONFIG_OVERRIDES"] = json.dumps({
    "seed": 1,
    "env_check": {"requested_precision": "fp16"},
    "data_assets": {"ram_ceiling_gib": 12.5},
})
```

The resolver rejects bad overrides with a named error that cites the key:

- `UnknownOverrideError` for an unknown key.
- `OverrideTypeError` for a wrong type, for example a bool or float where an int is expected.
- `OverrideDomainError` for a value outside its domain, for example NaN, infinity, a negative value, or an empty
  name.
- `UnsafePathError` for an absolute path, a drive or UNC path, `..` traversal, or a symlink that escapes the root.

### Environment variables

| Variable | Effect |
|---|---|
| `RDSR_RUNTIME_ROOT` | Sets `BASE_PATH`. Must be a directory on local disk. |
| `RDSR_CONFIG_OVERRIDES` | JSON object of setting overrides, as in the example above. |
| `MLFLOW_TRACKING_URI` | When set, replaces the default SQLite store, for example with a remote MLflow server. It is stored in snapshots with credentials removed. |

### Settings and defaults

| Key | Default | Notes |
|---|---|---|
| `seed` | `0` | One seed for every stage (`CONFIG.stage_seeds`). Range `[0, 2**32-1]`. |
| `tracking.experiment_name` | `None` → `SDPO` | Applied in cell 6 (D2). |
| `tracking.store_relative_path` | `mlruns/mlflow.db` | SQLite store, relative to `BASE_PATH`. |
| `paths.clone` | `SDPO_dna` | Upstream code clone (BL-004). |
| `paths.data_root` | `data_and_model` | Where the six assets are extracted; matches the zip layout. |
| `paths.outputs` | `outputs` | One run directory per stage run. |
| `paths.dataset`, `processed_data`, `*_checkpoint`, `hydra_run_dir` | `data/gosai`, `data/processed`, `checkpoints/...`, `hydra_runs` | Reserved for later stages. |
| `training.beta` | `0.5` | SDPO β. |
| `training.k` | `2000` | Sequences per training step; the smoke test's K ladder ends here. |
| `training.n` | `None` | Not decided yet. |
| `training.epochs` | `2` | |
| `training.learning_rate` | `1e-5` | |
| `training.optimizer_steps` | `736` | |
| `sampling.diffusion_steps` | `128` | |
| `sampling.sample_count` | `10000` | |
| `sampling.smoke_sample_count` | `64` | Sequences sampled by the smoke test. |
| `budget.window_seconds` | `7200` | Compute window used by the budget arithmetic. |
| `measured.*` | `None` | `seconds_per_training_step`, `seconds_per_sample`, `seconds_per_label`, `setup_seconds`, `drive_sync_seconds`. Filled from smoke-test measurements. |
| `env_check.requested_precision` | `None` | `fp32`, `fp16`, or `bf16`. bf16 on a T4 fails as `bf16_emulated`. |
| `env_check.expected_gpu_name` | `T4` | Another GPU only warns, unless `strict_gpu_model` is set. |
| `env_check.min_free_vram_gib` / `min_free_ram_gib` / `min_free_disk_gib` | `10` / `8` / `20` | Provisional minimums. |
| `data_assets.ram_ceiling_gib` | `12.0` | RAM ceiling during the dataset load. |
| `smoke.k_ladder` | `(64, 250, 500, 1000, 2000)` | Must be strictly ascending. |
| `smoke.timing_repeats` / `warmup_repeats` / `sample_warmup_steps` | `3` / `1` / `4` | |

Every field carries its provenance and status (for example `prd/provisional` or `measured/unmeasured`). These
appear in each snapshot under `field_provenance`.

### Budgets

`compute_effective_budgets(CONFIG.settings)` estimates the total compute time:

```
total = setup + optimizer_steps × seconds_per_training_step
      + sample_count × seconds_per_sample + sample_count × seconds_per_label + drive_sync
```

It returns `status: "unmeasured"` and makes no fit claim until all five `measured.*` inputs are set. A passing smoke
test produces four of them through `to_measured_overrides(SMOKE_RESULT)`. `drive_sync_seconds` waits for BL-014.

### Run keys and snapshots

Each stage run gets a unique key of the form `<stage>-<method>-seed<seed>-<YYYYmmddTHHMMSS>-<8 hex>`, for example
`env_check-runtime-seed0-20261127T134140-41d555b9`. Its run directory is `BASE_PATH/outputs/<run key>/`. An
existing run key is never overwritten. The `resolved_config.json` snapshot holds the effective settings, derived
paths, stage seeds, override sources, budget, precision record, upstream pinned SHA
(`f244b97b711d598e5d6ed826b342379289b5efb0`), runtime facts, and final status. Keys that look like secrets are
redacted, and credentials are removed from URIs.

---

## Pipeline stages

### Runtime verification: `env_check` (BL-002)

- **Runs** twice: before the dependency cell (`pre_deps`), and after it (`post_deps`).
- **Collects** the Python, PyTorch, CUDA, and cuDNN versions; GPU name, count, and compute capability; free and
  total VRAM, RAM, and disk; and a precision record.
- **Writes** `env_check.json` and `resolved_config.json` to `outputs/env_check-runtime-seed<seed>-.../`.
- **Gates on precision** with compute capability and `including_emulation=False`, never with
  `torch.cuda.is_bf16_supported()`, which returns `True` on a T4 through emulation. A requested bf16 on a T4 fails
  as `bf16_emulated`.
- **Fails with** these reasons: `torch_missing`, `no_gpu`, `cpu_only_torch`, `bf16_emulated`,
  `precision_signal_conflict`, `precision_mismatch`, `precision_probe_failed`, `low_free_vram`, `low_free_ram`,
  `low_free_disk`, `ram_unavailable`, `unexpected_gpu` (only when `strict_gpu_model` is set).

### Package acquisition (BL-007)

- **Tries** the sources in a fixed order and uses the first that works:
  1. Files already present
  2. A local zip in `BASE_PATH`
  3. Dropbox, with resume
  4. A zip staged in Drive under `MyDrive/sdpo_dna_colab/`
  5. A Drive link (needs `gdown` and Python 3.10+)
- **Extracts** only the six manifest members, each checked for name, size, and CRC32. It never uses `extractall`.
- **Writes** `acquisition.json`: the source label, expected and observed zip size and ETag, the CRC32 of each
  member, and free disk before and after. It never stores a URL, token, or home path.
- **Fails** with `no_source` and a list of three manual fixes when no source works. A size mismatch is an error; an
  ETag mismatch is only a warning.
- **Deletes** the local zip after the `data_assets` gate passes, unless `PACKAGE_SOURCE["keep_package_zip"]` is
  `True`. The Drive branches need Drive mounted at `/content/drive`; the notebook does not mount it.

### Asset verification: `data_assets` (BL-006)

- **Checks** the six files of `DRAKES_data.zip` under `BASE_PATH/data_and_model/`:

  | Role | Path under `data_and_model/` | Size (bytes) |
  |---|---|---|
  | `dataset` | `mdlm/gosai_data/dataset.csv.gz` | 51,010,456 |
  | `train_data` | `mdlm/gosai_data/processed_data/gosai_all.csv` | 193,491,671 |
  | `atac_oracle` | `mdlm/gosai_data/binary_atac_cell_lines.ckpt` | 286,037,558 |
  | `pretrained` | `mdlm/outputs_gosai/pretrained.ckpt` | 53,439,340 |
  | `oracle_ft` | `mdlm/outputs_gosai/lightning_logs/reward_oracle_ft.ckpt` | 2,758,725,779 |
  | `oracle_eval` | `mdlm/outputs_gosai/lightning_logs/reward_oracle_eval.ckpt` | 2,758,725,779 |

- **Order of checks:** presence and size for all six files first, then SHA-256 (streamed), then content. Both CSVs
  must have exactly **735,156 rows** and sequence length **200** over A, C, G, T.
- **Writes** `data_assets.json` (records, a flat `digests` dict, dataset report) and `data_manifest.json`.
- **Trust model:** trust on first use. The publisher gives no checksums, so the pins come from the verified package
  and are cross-checked with sizes and zip CRC32 values.
- **Fails with** these reasons: `missing`, `not_a_file`, `size_mismatch`, `checksum_mismatch`, `unpinned`,
  `row_count`, `sequence_length`, `alphabet`, `schema`, `manifest_invalid`, `drive_mount` (verification needs local
  disk).

#### Pinning the oracle checksums

The two oracle checkpoints are the same size, so only SHA-256 can tell them apart. Their pins are `None` until
someone records them, and until then the strict live gate fails with `unpinned`. The error message includes the
digest it observed. After acquisition has run once, pin them like this:

```python
record_manifest(CONFIG.path("data_root"), parse_manifest(DATA_MANIFEST))   # prints copy-ready SHA-256 values
```

Paste the two values into the `sha256` fields of `oracle_ft` and `oracle_eval` in `DATA_MANIFEST` (cell 12). Then
run all cells again.

### RAM logging (BL-008)

- **Measures** system memory (total minus available) and process RSS every 100 ms while the training CSV loads.
  The load runs the three pinned upstream statements: `pd.read_csv`, nested-list tokenization, and tensor
  conversion.
- **Fails with** `ram_budget`, naming the stage `dataset_load`, when free RAM before the load is below
  `env_check.min_free_ram_gib`, or when system RAM reaches `data_assets.ram_ceiling_gib`.
- **Writes** `ram_log.json` next to `data_assets.json`: baseline, peak, retained RSS, headroom, load seconds, and up
  to 200 downsampled points. It also copies a summary into `data_assets.json`.
- **Is skipped** (`NOT RUN`) when torch is missing. The sampled peak is a lower bound, because a long C call blocks
  the sampler. The kernel's lifetime peak RSS is stored as a cross-check.

### Smoke test (BL-009)

- **Prerequisites:** the upstream clone at `BASE_PATH/SDPO_dna` containing `diffusion_gosai_update.py`,
  `sdpo_gosai.py`, `oracle.py`, `dataloader_gosai.py`, and `utils.py` (BL-004), with the legacy data-root paths
  patched (BL-005). Until both are in place, the live cell reports `NOT RUN` with the reason.
- **Runs** ten phases: `preflight`, `config_compose`, `checkpoint_load`, `device_placement`, `sampling`,
  `sample_validity`, `oracle_load`, `oracle_outputs`, `train_step_ladder`, `report`.
- **Measures** seconds per sample (batch 64, 128 diffusion steps), seconds per training step at the largest K in
  the ladder that fits, peak GPU memory, parameter device, and the precision seen in parameter and gradient dtypes.
- **Writes** `smoke_test.json` to `outputs/smoke_test-pretrained-seed<seed>-.../`. A failure names its phase and
  reason (`no_gpu`, `checkpoint_load`, `device_placement`, `sample_invalid`, `oracle_nonfinite`, `loss_nonfinite`,
  `gpu_oom`, `precision`, `not_passed`) and keeps a partial report.
- **Is logged** to MLflow as its own run (`smoke-pretrained-seed<seed>`) through `TRACKING_LOGGER`, whether it
  passes or fails.

---

## MLflow experiment tracking

MLflow logging is BL-011 (experiment setup, cell 32) and BL-012 (run logging, cells 36 and 37). It needs
`mlflow>=3.0,!=3.17.0`, which the dependency cell installs. The notebook has been tested with MLflow 3.18.0, which
also reads the reference `mlflow.db`.

### Store and experiment

| Item | Value |
|---|---|
| Tracking URI | `sqlite:///<BASE_PATH>/mlruns/mlflow.db`, the same URI form as `create_mlflow_run.py`. `MLFLOW_TRACKING_URI` replaces it when set. |
| Experiment | `SDPO` (decision D2). Created if missing; reused if present. |
| Artifact root (new experiment) | `<BASE_PATH>/mlruns/artifacts/SDPO/`, kept next to the store instead of under the current directory. |
| Source tags | Every run gets `mlflow.source.name = sdpo_dna_colab_execution.ipynb` and `mlflow.source.type = NOTEBOOK`. |

`setup_tracking(CONFIG)` returns a `TrackingSession` and can be called again safely. The live cell binds it into
`TRACKING_LOGGER = functools.partial(log_tracking_record, session=TRACKING, config=CONFIG, ledger=TRACKING_RUNS)`.
`TRACKING_RUNS` lists every run logged in the session, and the final report prints it.

### Runs logged per notebook execution

| Run name | Logged by | Tags | Parameters | Metrics | Artifacts |
|---|---|---|---|---|---|
| `setup-runtime-seed<seed>` | cell 37 | `family=setup`, `method=runtime`, `status`, plus `env_check_status`, `acquisition_status`, `data_assets_status`, `ram_check_status` (`pass` / `fail` / `failed` / `not_run`) | `seed`, `gpu_name`, `gpu_count`, `compute_capability`, `precision`, `torch_version`, `cuda_runtime_version`, `python_version`, `upstream_pinned_sha`, `acquisition_source`, `data_manifest_sha256`, `ram_variant`, and every `config.*` setting | `env_vram_total_bytes`, `env_vram_free_bytes`, `env_ram_total_bytes`, `env_ram_available_bytes`, `env_disk_total_bytes`, `env_disk_free_bytes`, `acquisition_elapsed_seconds`, `acquisition_bytes_downloaded`, `acquisition_attempts`, `data_assets_files_verified`, `ram_peak_used_bytes`, `ram_max_rss_bytes`, `ram_retained_rss_bytes`, `ram_headroom_gib`, `ram_load_seconds` (only those a stage produced) | Every `*.json` in the env_check and data_assets run directories, one folder per run key; `context.json`; `config/effective_config.json` |
| `smoke-pretrained-seed<seed>` | cell 36 | `family=smoke`, `method=pretrained`, `stage=smoke_test`, `status`, `failed_phase` (when it fails) | `stage`, `seed`, `selected_k`, `precision`, `batch_size`, `diffusion_steps`, `upstream_sha`, `pretrained_sha256`, and every `config.*` setting | `seconds_per_sample`, `seconds_per_training_step`, `peak_gpu_memory_bytes`, `runtime_seconds` | `smoke_test.json`, `context.json`, `config/effective_config.json` |
| `dna_<ddmmYYYYHHMMSS>` (UTC) | cell 37 | see below | see below | see below | `average_seeds_summary.json` |

The MLflow run status is **FAILED** when the record's stage failed: a setup run with any failed stage, or a smoke run
with `status=failed`. Otherwise it is **FINISHED**. A run that an interrupted cell left active is ended as
**KILLED** before the next run starts.

Diagnostic tags appear only when they apply:

- `artifacts_skipped`: the artifact root cannot be written from this runtime. See
  [Cross-OS stores](#moving-a-store-between-windows-and-colab).
- `artifacts_missing`: an artifact path in the record did not exist.
- `metrics_skipped`: a metric value was `None`, NaN, infinite, or not a number.

### Seed-averaged summary run

Cell 37 looks for `average_seeds_summary.json` in `BASE_PATH/outputs/` first and then in `BASE_PATH`. If it finds
the file, it logs a run with the same contract as `create_mlflow_run.py`:

| Kind | Keys |
|---|---|
| Run name | `dna_<ddmmYYYYHHMMSS>` (UTC time of logging) |
| Parameters | `seeds` (`"0,1,2"`), `n_seeds`, `metric_names` (comma-joined, file order), `source_file`, `python_version` |
| Tags | `dataset=dna`, `experiment_family=seed_average_summary`, `aggregation=mean_std_over_seeds`, `run_timestamp_utc`, and `summary_sha256` (notebook only; used to avoid duplicates) |
| Metrics (per metric `m`) | `m_mean`, `m_std`, `m_paper`, `m_delta_vs_paper` (= mean − paper), and `m_per_seed` logged once per seed with **step = seed** |
| Artifact | The summary file itself |

The notebook's offline check `B12-AC2` logs the reference summary and compares the result with the run in the
reference `mlflow.db`. Every parameter except `python_version` matches, all 20 latest metric values match, and
every per-seed history matches step for step.

**Input format.** The summary file looks like this (excerpt):

```json
{
  "seeds": [0, 1, 2],
  "metrics": {
    "kmer3_corr": {
      "mean": 0.9278999444436439,
      "std": 0.009681302803393604,
      "per_seed": {"0": 0.9314383434053023, "1": 0.9146764341783284, "2": 0.9375850557473008},
      "paper": 0.9
    }
  }
}
```

**Validation before logging.** `validate_seed_summary` rejects the file with a `TrackingError` in these cases:

- `summary_invalid`: wrong shape; duplicate or negative seeds; `per_seed` keys that differ from the seeds; values
  that are not finite numbers; a metric name MLflow cannot use.
- `summary_inconsistent`: `mean` or `std` disagrees with the per-seed values. `std` is the **population** standard
  deviation (ddof 0, as in `numpy.std`), and the tolerance is relative 1e-9.

**Building a summary from new seed runs.** Pass the per-seed results to `summarize_seed_metrics` and save the
result to `outputs/`:

```python
summary = summarize_seed_metrics({
    0: {"pred_activity_median": 5.81, "atac_acc_percent": 96.25, "kmer3_corr": 0.931, "app_log_lik_median": -257.7},
    # 1: {...}, 2: {...}   one entry per seed, with the same four metric names
})  # paper values default to SDPO_PAPER_DNA
(CONFIG.path("outputs") / SEED_SUMMARY_FILE_NAME).write_text(json.dumps(summary, indent=2))
```

**No duplicates.** If a finished run in the experiment already has the same `summary_sha256` (a hash of the
canonical JSON), the summary is not logged again, and the cell prints the existing run id. Set
`SEED_SUMMARY_RELOG = True` (in cell 27, or before cell 37) to force a new run. The reference run created by
`create_mlflow_run.py` has no `summary_sha256` tag, so the notebook logs the same summary once more in that store.

### Logging a new stage: the `TRACKING_LOGGER` contract

Later stages (baseline evaluation, Stage 1 training, sampling, and so on) log their runs with the same hook:

```python
record = {
    "run_name": "stage1_train-sdpo-seed0",                    # required
    "tags": {"family": "train", "stage": "stage1_train", "status": "pass"},
    "params": {"beta": 0.5, "k": 2000},                      # None values are dropped
    "metrics": {"final_loss": 0.123},                        # None / NaN / inf are skipped and tagged
    "metric_series": {"train_loss": [(0, 0.9), (1, 0.7)]},   # (step, value) pairs
    "context": {"gpu_name": "Tesla T4"},                     # optional, logged as context.json
    "run_status": "FINISHED",                                # optional; defaults from tags.status
    "include_config": True,                                  # default: add config.* params and effective_config.json
}
run_id = TRACKING_LOGGER(record, [path_a, (path_b, "subfolder")])   # paths or (path, artifact_dir) pairs
```

### Viewing results

Run this from `BASE_PATH`, or point it at a copy of the store:

```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
```

To keep runs from a Colab session, copy `BASE_PATH/mlruns/` to Drive or download it before the runtime is
recycled. Drive synchronization (BL-014) is not part of the notebook yet. Parameters and metrics can be read from
any copy of `mlflow.db`. Artifacts are found through the absolute artifact path the experiment recorded, so view
them on the machine that wrote them, or copy `mlruns/artifacts/` to the same path.

### Moving a store between Windows and Colab

An experiment created on Windows stores a Windows artifact root, such as `file:C:/Users/.../mlruns/1`. The reference
`mlflow.db` has one. If such a store is copied into a Colab `BASE_PATH`, the notebook detects the foreign root and
prints a warning. Parameters and metrics are still logged, but artifacts are skipped and each run is tagged
`artifacts_skipped`. The reverse case, a POSIX root opened on Windows, is handled the same way. To keep artifacts,
use a fresh store on each OS, or set `MLFLOW_TRACKING_URI` to a shared tracking server.

---

## Current seed-averaged results

These values come from `average_seeds_summary.json` (seeds 0, 1, 2; std is the population std over the three seeds).
They are logged as run `dna_25112026151856` in the reference `mlflow.db`.

| Metric | Mean ± std | Seed 0 / 1 / 2 | Paper | Δ vs paper |
|---|---|---|---|---|
| Pred-Activity, median (`pred_activity_median`) | 5.766 ± 0.281 | 5.815 / 6.084 / 5.401 | 6.3 | −0.534 |
| ATAC accuracy, % (`atac_acc_percent`) | 96.51 ± 1.35 | 96.25 / 98.28 / 95.00 | 94.8 | +1.71 |
| 3-mer correlation (`kmer3_corr`) | 0.928 ± 0.010 | 0.931 / 0.915 / 0.938 | 0.9 | +0.028 |
| Approx. log-likelihood, median (`app_log_lik_median`) | −255.99 ± 2.91 | −257.70 / −251.89 / −258.37 | −246 | −9.99 |

These are the DRAKES and SDPO DNA evaluation metrics:

- `pred_activity_median`: the median enhancer activity predicted by the evaluation oracle (higher is better).
- `atac_acc_percent`: the share of sequences the ATAC classifier predicts as accessible.
- `kmer3_corr`: the 3-mer frequency correlation with high-activity sequences in the dataset.
- `app_log_lik_median`: the median approximate log-likelihood under the pretrained model, a measure of
  naturalness.

The reproduction is above the paper on ATAC accuracy and 3-mer correlation, and below it on Pred-Activity and
log-likelihood.

---

## Output layout

After a full run, `BASE_PATH` contains:

```
BASE_PATH/
├── DRAKES_data.zip                      # only while verification is pending, or with keep_package_zip=True
├── data_and_model/mdlm/...              # the six extracted assets (see Asset verification)
├── SDPO_dna/                            # upstream clone (BL-004; you provide it)
├── outputs/
│   ├── average_seeds_summary.json       # optional input for the summary run
│   ├── env_check-runtime-seed0-<stamp>-<id>/      # one per env_check (pre_deps, post_deps)
│   │   ├── env_check.json
│   │   └── resolved_config.json
│   ├── data_assets-acquire-seed0-<stamp>-<id>/
│   │   └── acquisition.json
│   ├── data_assets-verify-seed0-<stamp>-<id>/
│   │   ├── data_assets.json             # includes the RAM summary after BL-008
│   │   ├── data_manifest.json
│   │   └── ram_log.json
│   └── smoke_test-pretrained-seed0-<stamp>-<id>/
│       └── smoke_test.json
└── mlruns/
    ├── mlflow.db                        # SQLite tracking store
    └── artifacts/SDPO/<run_id>/artifacts/...
```

None of the JSON files hold a URL, token, or home path.

---

## Verification table and final report

Every check, offline or live, adds one row to `VERIFICATION_TABLE`. Each row has a criterion, a check name, the
expected result, the artifact, the consumers, a status, and a detail. The statuses are:

| Status | Meaning |
|---|---|
| `PASS` | The check ran and met its expectation. |
| `FAIL` | The check ran and did not meet it. The detail names the exception. |
| `NOT RUN` | A prerequisite is missing, such as a T4, torch, the real files, or the upstream clone. Never counted as a pass. |
| `PENDING` | Waiting on another backlog item, such as the BL-005 patches. |

| Criterion prefix | Covers |
|---|---|
| `AC1`–`AC4`, `Overrides`, `Budgets` | BL-001 configuration: single root, seeds, snapshots, path derivation, invalid overrides, budget arithmetic. |
| `B2-*` | BL-002 `env_check` logic, plus the T4 hardware rows (cell 38). |
| `B6-*` | BL-006 manifest, checksum, content, and Drive-mount checks. |
| `B7-*` | BL-007 download, resume, fallback, and extraction checks. |
| `B8-*` | BL-008 RAM tracker checks. |
| `B9-*` | BL-009 smoke runner checks against a fake backend. |
| `B11-AC1`, `B11-AC2` | MLflow setup: SQLite store, idempotent experiment, D2 enforced, URI override, foreign artifact roots. |
| `B12-AC1`–`B12-AC3` | Summary validation, the summary run compared with `create_mlflow_run.py`, and stage-record logging. |
| `*-LIVE`, `B9-LOGGED`, `B12-SETUP`, `B12-SUMMARY` | The live stage results and the MLflow runs logged in this session. |

The final cell prints these items in order:

1. The verification table.
2. The run manifest (every stage run key and its status).
3. The MLflow experiment, store, and runs logged in this session.
4. The `env_check`, acquisition, `data_assets`, RAM, and smoke summaries.

It then raises the first recorded error in this order: acquisition, `data_assets`, RAM, smoke, tracking. If no stage
error was recorded but any `FAIL` row exists, it raises an `AssertionError`.

---

## Requirements

| Component | Needed for | Installed by |
|---|---|---|
| Python 3.10+ (target 3.14 locally) | Everything | Runtime |
| Standard library only | BL-001, BL-002 logic, BL-006, BL-007 | Runtime |
| `mlflow>=3.0,!=3.17.0` | BL-011 / BL-012 | Dependency cell (cell 29), or `requirements.txt` |
| `torch` with CUDA | Live `env_check`, RAM probe, smoke test | Preinstalled on Colab |
| `psutil` (optional) | RAM readings; falls back to `/proc/meminfo` | Preinstalled on Colab |
| `pandas`, `numpy` | RAM probe, smoke batch | Preinstalled on Colab |
| `gdown` (optional) | `drive_link` acquisition branch | Install manually when needed |
| Upstream stack: `lightning`, `hydra-core`, `omegaconf`, `grelu==1.0.2`, `enformer-pytorch`, ... | Smoke test and later training | Listed in `requirements-colab.draft.txt`; not installed by the notebook yet |

To have the dependency cell install more packages, add them to `REQUIRED_PACKAGES` in cell 29. Each entry maps an
import name to a pip requirement, for example `{"mlflow": "mlflow>=3.0,!=3.17.0", "lightning": "lightning"}`. The
cell checks the installed version against the requirement and installs only what is missing. If it upgrades a
package that is already imported, it tells you to restart the runtime.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `EnvCheckError(reason="no_gpu")` at cell 28 | CPU runtime | Switch to a T4 GPU runtime. Locally, this halt is expected. |
| `bf16_emulated` | `requested_precision="bf16"` on a T4 | Use `fp16` or `fp32`. |
| `low_free_disk` / `low_free_vram` / `low_free_ram` | Resources below the `env_check.min_*` values | Free space, restart the runtime, or lower the minimums through overrides if you accept the risk. |
| Acquisition `no_source` | Dropbox blocked and no zip staged | Place `DRAKES_data.zip` in `BASE_PATH`; or copy it to `MyDrive/sdpo_dna_colab/` and mount Drive; or set `drive_link` in `PACKAGE_SOURCE`. |
| `data_assets` fails with `unpinned` | Oracle SHA-256 values not pinned yet | See [Pinning the oracle checksums](#pinning-the-oracle-checksums). |
| `data_assets` fails with `drive_mount` | `BASE_PATH` is on the Drive mount | Use local disk for `BASE_PATH` (for example `/content/...`). |
| Smoke test `NOT RUN: the upstream clone folder is absent (BL-004)` | No `SDPO_dna` clone | Clone the upstream code into `BASE_PATH/SDPO_dna` and apply the BL-005 path patches. |
| Smoke test `NOT RUN` naming the experiment | `tracking.experiment_name` unset | Cell 6 sets `SDPO`. Rerun cell 6 if `CONFIG` was rebuilt elsewhere. |
| `MLflow setup FAILED: TrackingError: mlflow_missing ...` | `mlflow` not installed | Rerun the dependency cell, or `pip install "mlflow>=3.0,!=3.17.0"`. |
| MLflow error about the database schema or an unknown revision | `mlflow.db` written by a newer MLflow (the reference store needs 3.18) | Upgrade MLflow in this runtime, or start a fresh store. |
| `WARNING: the experiment's artifact root is a Windows path ...` | Store copied from Windows to Colab | See [Moving a store between Windows and Colab](#moving-a-store-between-windows-and-colab). |
| `seed summary run NOT RUN: no average_seeds_summary.json ...` | File not found | Put it in `BASE_PATH/outputs/` or `BASE_PATH`, with exactly that name. |
| `TrackingError: summary_inconsistent ...` | Mean or std does not match the per-seed values (often a sample std, ddof 1) | Rebuild the file with `summarize_seed_metrics`. |
| `seed summary already logged as run ...` | The same summary was logged earlier | Expected. Set `SEED_SUMMARY_RELOG = True` to log it again. |
| `NOTE: ending run ... that an interrupted cell left active` | An earlier cell was interrupted mid-run | Informational. That run is marked KILLED. |

---

## Known issues and open items

- **`B2-AC1 GPU model policy (logic only)` fails on Python < 3.14.** The check expects only the `unexpected_gpu`
  warning, but older interpreters also add `python-3.14-target-not-met`. Expect this row to fail on Colab while
  Colab's Python is older than 3.14. The cause is the check's expectation, not the runtime.
- **The `B2-AC1` / `B2-AC3` hardware rows** (cell 38) need a real T4 with `nvidia-smi` and torch. On any other
  runtime they are `NOT RUN`.
- **Open items:**
  - The upstream clone (BL-004) and its path patches (BL-005, BL-033).
  - Measured budget tuning (BL-010).
  - Drive synchronization of outputs and `mlruns/` (BL-014).
  - The evaluation stage (BL-021) that will produce `average_seeds_summary.json` inside the notebook.
- **Decision records** cited in the notebook (D1–D4, E1–E5, A1–A7, B1–B8, R1–R9, S1–S8) live under
  `.copilot-tracking/research/`.
