# SDPO project: DNA and code tracks

Stepwise Decomposition Preference Optimisation (SDPO; Han et al., ICLR 2026, [arXiv 2507.04832](https://arxiv.org/abs/2507.04832))
reproduced for DNA enhancer design and applied to a diffusion code model. The repository holds two independent
modules, one MLflow store with one experiment per module, and the Colab results both experiments were logged from.

```
SDPO_project/
  mlflow.db                    MLflow store: experiments sdpo_dna and sdpo_code (+ MLflow's built-in Default)
  mlruns/artifacts/            run artifacts, next to the database (paths in mlflow.db are relative to this folder)
  requirements.txt             notebook tooling + mlflow
  pyproject.toml               `pip install -e .` installs both modules (optional; notebooks and scripts find them)
  sdpo_dna/                    DNA track (see sdpo_dna/README.md)
    jax_sdpo/                  JAX/TPU SDPO port that produced the DNA results
    colab/                     library behind the two DNA Colab notebooks (all former notebook definitions)
    log_results.py             logs results/colab_results into the sdpo_dna experiment
    notebooks/ scripts/ tests/ results/ docs/
  sdpo_code/                   code track (see sdpo_code/README.md)
    harness/                   scripts' library that produced the code results (baseline, stage-1 LoRA-SDPO)
    colab/                     library behind sdpo_code_colab_execution.ipynb (all former notebook definitions)
    log_results.py             logs results/colab_results into the sdpo_code experiment
    notebooks/ scripts/ tests/ results/ docs/
```

## Open the experiments

```bash
pip install "mlflow>=3.0,!=3.17.0"
cd SDPO_project                      # the folder that holds mlflow.db
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Start the UI **in this folder**: run artifacts are stored with relative paths (`mlruns/artifacts/<experiment>/...`), so
the store works on any machine without rewriting paths. In MLflow 3.18 choose **Model training** (top left) to see the
runs table; parent runs expand into their nested runs.

| Experiment | Runs | What is in it |
|---|---|---|
| `sdpo_dna` | 16 | 3 seeds x (pretrained, stage 1, stage 2, stage 3) nested under `jax-tpu-seed<s>`, plus the 3-seed summary `dna_25112026151856` (the reference run of the original mlflow.db, carried over with its name, times, parameters and metrics) |
| `sdpo_code` | 9 | first-harness baselines (superseded), the p2 baseline (16.46 %), stage-1 LoRA-SDPO training, its HumanEval evaluation (20.12 %, legacy grader) and the fixed-grader re-score (24.39 %) |

Every run has a `code/` artifact with the module files and script or notebook that produced it, a `MANIFEST.json` of
their SHA-256 digests, and a `code_sha256` tag. Start and end times come from the Colab files where they exist.

Re-create the store from the attached results (idempotent; already-logged inputs are skipped):

```bash
python -m sdpo_dna.log_results      # --db <path> to write elsewhere, --relog to log again
python -m sdpo_code.log_results
```

## Notebooks and modules

The three Colab notebooks used to carry every definition inline (~20,000 lines). Each definition cell now lives in a
module of its track's `colab/` package, and the notebooks import those modules and keep only the run cells; each check
cell became one `run_*_checks()` call. Running the notebooks' offline checks before and after the split gives the same
verdicts. The exceptions are eight source-scan checks: they reported NOT RUN inside the notebook, where function
source is unavailable, and now run and pass (see the module READMEs).

Notebook runs go to the same store layout: the DNA notebooks log to experiment `sdpo_dna` (decision D2, renamed from
`SDPO`), the code notebook to `sdpo_code` (decision D-C2, renamed from `SDPO-code`). The live setup cells call
`setup_tracking(CONFIG, log_code=True)`, so every notebook run also carries the library code and notebooks under
`code/`. To continue logging into this store from a notebook, point it at the file: `MLFLOW_TRACKING_URI=sqlite:///<path>/mlflow.db`,
or copy `mlflow.db` and `mlruns/` together into the notebook's `BASE_PATH/mlruns/` folder. Artifacts of the
shipped experiments are written next to the database either way.

## Tests

```bash
pip install pytest mlflow numpy
python -m pytest sdpo_dna/tests sdpo_code/tests -q     # JAX tests need jax + optax; torch checks need torch
```
 ## Results
1. For SDPO on coder model -> https://drive.google.com/drive/folders/1qjdhs1r43NxBmkVRfqfwuzQEWmZ793dQ?usp=drive_link
2. For SPO on DNA model -> https://drive.google.com/drive/folders/1qjdhs1r43NxBmkVRfqfwuzQEWmZ793dQ?usp=drive_link