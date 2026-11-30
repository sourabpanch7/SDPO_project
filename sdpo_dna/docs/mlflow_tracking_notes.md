# MLflow tracking in sdpo_dna_colab_execution.ipynb (BL-011 / BL-012)

> Since the split into modules this code is `sdpo_dna/colab/tracking.py`, and D2 resolves to the experiment `sdpo_dna` (it was `SDPO`). The reference run `dna_25112026151856` is carried over into `sdpo_dna`. See `sdpo_dna/README.md`.

Added 2026-11-27.

## Decisions
- D2 resolved: the experiment name is `SDPO`, the same name `create_mlflow_run.py` and the reference `mlflow.db` use. The live config cell applies it as an override. The schema default stays `None`, so the existing check that an unresolved name fails still passes.
- Store: `sqlite:///<BASE_PATH>/mlruns/mlflow.db`, with artifacts in `<BASE_PATH>/mlruns/artifacts/SDPO`. `MLFLOW_TRACKING_URI` replaces the store when it is set.
- Requirement: `mlflow>=3.0,!=3.17.0`. The dependency cell installs it. Tested with 3.18.0, which also reads the reference `mlflow.db`.

## Runs logged per notebook execution
- `setup-runtime-seed<seed>`: config params (`config.*`), metrics from env_check, acquisition and RAM, and every stage JSON as an artifact. The run status is FAILED when a stage fails.
- `smoke-pretrained-seed<seed>`: logged through the existing `TRACKING_LOGGER(record, artifact_paths)` hook.
- `dna_<ddmmYYYYHHMMSS>`: the seed summary, read from `average_seeds_summary.json` in `outputs/` or `BASE_PATH`. Its params, tags, metrics, per-seed steps and artifact match `create_mlflow_run.py`. It adds one tag, `summary_sha256`, used for dedupe. Set `SEED_SUMMARY_RELOG = True` to force a new run. The summary is validated first: its mean and population std (ddof 0) must match the per-seed values.

## Gotchas
- `mlflow.set_tracking_uri()` exports `MLFLOW_TRACKING_URI`. The notebook undoes that (`point_mlflow_at`) so the temp stores used by the checks can't leak into the live setup.
- A store created on Windows keeps a Windows artifact root. On Colab, those runs still log params and metrics, but artifacts are skipped and each run gets the tag `artifacts_skipped`.
