# SDPO for DNA design, in JAX (runs on Google TPUs)

> This port now lives in the `sdpo_dna` module: the library is `sdpo_dna/jax_sdpo/` (it was `sdpo_jax/sdpo/`, imported as `sdpo`; now `sdpo_dna.jax_sdpo`), the numbered scripts are in `sdpo_dna/scripts/`, the tests in `sdpo_dna/tests/`, and the notebook in `sdpo_dna/notebooks/`. Commands below run from the `sdpo_dna/` folder. Its results are in `sdpo_dna/results/colab_results/` and in the `sdpo_dna` MLflow experiment.

This folder re-implements the DNA experiment of the paper

> **Discrete Diffusion Trajectory Alignment via Stepwise Decomposition** (SDPO),
> Han et al., ICLR 2026 — [arXiv 2507.04832](https://arxiv.org/abs/2507.04832),
> authors' PyTorch code: [hanjq17/discrete-diffusion-sdpo](https://github.com/hanjq17/discrete-diffusion-sdpo)

in plain JAX, so that it runs on Google TPUs, with the goal of reproducing the
numbers of paper Table 1 (row "SDPO"). It is written to be read by beginners:
every file starts with an explanation, and the code avoids clever tricks.

---

## 1. The idea in five minutes

**The goal.** Design short DNA pieces (200 letters of A, C, G, T) called
*enhancers* that switch genes on strongly in liver cells (the HepG2 cell line).

**The ingredients** (all provided by the authors in one zip file):

| Thing | What it is |
|---|---|
| `gosai_all.csv` | real DNA pieces with their measured activity |
| pretrained diffusion model | a small CNN that has learned to write *realistic* DNA |
| finetune oracle | an Enformer network that *predicts* activity; the reward during training |
| eval oracle | a second Enformer trained on other data; only used to score the final result |
| ATAC oracle | an Enformer that predicts whether the DNA is "open" (accessible) in a cell |

**How the diffusion model writes DNA (masked diffusion, "MDLM").** Start from 200
hidden letters `????...`. At each of 128 steps the network guesses the hidden
letters and some of them get revealed. After the last step every letter is visible.
Pretraining taught the network to guess hidden letters of real DNA.

**What SDPO adds.** We want DNA with a *high reward* that still looks realistic
(close to the pretrained model). For each training batch of N sequences:

1. For each sequence, measure how much more our model likes it than the frozen
   pretrained model does: `implicit_reward = -beta * (our_loss - pretrained_loss)`.
2. Turn the true rewards into a probability distribution with a softmax, and do the
   same with the implicit rewards.
3. The loss is the KL divergence between the two distributions, so the model learns
   to like each sequence in proportion to its reward.

`beta` controls how far the model may move away from the pretrained one.

**Three stages** (paper Table 5). Stage 1 trains on the real data. Stages 2 and 3
first generate 10,000 sequences with the previous stage's model, score them with
the finetune oracle ("relabeling"), and train on those:

| Stage | beta | N (batch size) | epochs | learning rate | training data |
|---|---|---|---|---|---|
| 1 | 0.92 | 25 | 10 | 9e-5 | `gosai_all.csv` |
| 2 | 0.4 | 200 | 2 | 1e-5 | 10k sequences from Stage 1 model |
| 3 | 0.064 | 918 | 2 | 7.4e-6 | 10k sequences from Stage 2 model |

The reference ("pretrained") model in the loss is always the original pretrained model.

---

## 2. Files

```
sdpo_jax/
  README.md                     this file
  requirements-tpu.txt          what to pip install for training on TPU
  requirements-convert.txt      PyTorch (CPU), needed once to convert checkpoints
  requirements-torch-oracle.txt optional: original gReLU oracles + JASPAR metric
  notebooks/sdpo_jax_colab_tpu.ipynb   ready-to-run Google Colab notebook
  sdpo/                         the library (read in this order)
    config.py           all settings, with the paper's values
    data.py             DNA letters <-> numbers, CSV loading, batching
    layers.py           basic layers (linear, conv, norms) as plain functions
    diffusion_model.py  the CNN that predicts hidden letters
    diffusion.py        masking, sampling, likelihood
    sdpo_loss.py        the SDPO loss
    training.py         the training loop with checkpoints/resume
    enformer_oracle.py  the Enformer reward models, ported to JAX
    oracles.py          one interface for JAX or PyTorch oracles
    torch_conversion.py read the authors' PyTorch checkpoints
    devices.py          use all available TPU chips for sampling and scoring
    generation.py       batched sampling / likelihood helpers
    metrics.py          the numbers of paper Table 1
    evaluation.py       generate -> score -> summarize
    pipeline.py         the three stages glued together
    checkpoints.py      save/load with pickle
  scripts/                      numbered steps, run them in order
    00_download_data.py
    01_convert_checkpoints.py
    02_check_oracle_parity.py
    03_evaluate.py
    04_train_stage.py
    05_run_paper_pipeline.py
    colab_run.py                optional: drives a Colab TPU from your terminal
  tests/                        pytest checks (JAX-only + comparison with PyTorch)
```

Model parameters are plain nested Python dicts whose names match the PyTorch
`state_dict` (e.g. `params["convs"]["7"]["weight"]`), so you can compare any
number with the original code.

---

## 3. Running on a Google Colab TPU (recommended)

Open `notebooks/sdpo_jax_colab_tpu.ipynb` in Colab, choose
*Runtime -> Change runtime type -> TPU*, and run the cells from top to bottom.
The notebook does exactly the steps below. Everything is saved to Google Drive,
so a disconnect only costs the time since the last checkpoint.

### Step by step (same commands work on a Cloud TPU VM)

```bash
cd sdpo_dna
pip install -r requirements-tpu.txt
pip install -r requirements-convert.txt --index-url https://download.pytorch.org/whl/cpu

ROOT=/content/drive/MyDrive/sdpo_runs       # any folder with ~20 GB free

# 0. Download and unpack the authors' data (~5.7 GB zip).
python scripts/00_download_data.py --root $ROOT

# 1. Convert the PyTorch checkpoints to JAX (once).
python scripts/01_convert_checkpoints.py --root $ROOT

# 2. (Optional, needs requirements-torch-oracle.txt) check that the JAX oracles
#    give the same numbers as the original PyTorch ones.
python scripts/02_check_oracle_parity.py --root $ROOT

# 3. Evaluate the pretrained model (paper Table 1, "pretrained" row).
python scripts/03_evaluate.py --root $ROOT --stage 0

# 4. Train the three stages (each one evaluates itself at the end).
python scripts/04_train_stage.py --root $ROOT --stage 1
python scripts/04_train_stage.py --root $ROOT --stage 2
python scripts/04_train_stage.py --root $ROOT --stage 3

# 5. Or do steps 3-4 for several seeds in one go and average them like the paper:
python scripts/05_run_paper_pipeline.py --root $ROOT --seeds 0 1 2
```

If a command stops (disconnect, timeout), **run the same command again**: training
resumes from the last checkpoint, and finished stages are skipped by script 05.

### Try everything in minutes first

Add `--quick-test` (few sampling steps, 32 evaluation samples) and small sizes, to
check that the whole pipeline works before spending TPU hours. The numbers it prints
are meaningless.

```bash
python scripts/03_evaluate.py    --root $ROOT --stage 0 --quick-test
python scripts/04_train_stage.py --root $ROOT --stage 1 --quick-test --epochs 1 --max-train-rows 500
python scripts/04_train_stage.py --root $ROOT --stage 2 --quick-test --epochs 1 --num-relabeled-samples 100 --batch-size 50
```

### How long does it take?

Training prints `steps/s` and the total number of steps at the start, so you can
estimate the time after a minute. Stage 1 is by far the longest (10 epochs over the
full dataset with N = 25); stages 2 and 3 are short (2 epochs over 10k sequences) but
first spend some time generating and labeling 10k sequences. Evaluation (640
sequences, 128 sampling steps, oracles, likelihoods) takes a few minutes on a TPU.

---

## 3b. Driving Colab TPUs from your own terminal (optional)

Instead of clicking through the notebook, you can run everything from a terminal with
`scripts/colab_run.py`. It wraps Google's official Colab CLI, which talks to the Colab
API: it signs in, allocates a TPU runtime, mounts Google Drive, uploads this folder's
code and runs the scripts there.

One-time setup (macOS or Linux; the Colab CLI needs Python 3.12+):

```bash
pip install google-colab-cli
gcloud auth application-default login --scopes=openid,\
https://www.googleapis.com/auth/cloud-platform,\
https://www.googleapis.com/auth/userinfo.email,\
https://www.googleapis.com/auth/colaboratory
```

Then:

```bash
python scripts/colab_run.py up                   # TPU runtime + Drive + code + library
python scripts/colab_run.py data                 # steps 00 and 01 (once)
python scripts/colab_run.py quick-test           # a few minutes: does everything run?
python scripts/colab_run.py evaluate --stage 0
python scripts/colab_run.py train --stage 1      # long; shows the log live
python scripts/colab_run.py train --stage 2
python scripts/colab_run.py train --stage 3
python scripts/colab_run.py download             # copy metrics and logs to this computer
python scripts/colab_run.py down                 # release the TPU
```

Notes:

* Long jobs keep running on the runtime even if you close the terminal, press Ctrl+C
  or lose the connection; they write to `sdpo_runs/colab_jobs/log.txt` in your Drive.
  Reconnect with `logs --follow`, check with `status`, or restart the same stage later
  (training resumes from its checkpoint).
* Only one job runs at a time; a second `train` is refused while one is going.
* Extra options are passed straight to the training script, e.g.
  `train --stage 2 --beta 0.4 --epochs 1`.
* The Colab API offers one TPU chip per runtime (`v6e1` or `v5e1`), not a full TPU VM.
  The code works either way; it uses however many devices JAX reports.
* Google Drive is only mounted after you approve the access prompt the first time.
  `up` tells you when to look at your browser.

---

## 4. Where the results go

```
$ROOT/
  data/                     the unpacked authors' zip
  jax_weights/              converted weights (*.pkl)
  runs/seed0/
    pretrained/             pretrained_metrics.json, pretrained_sequences.txt
    stage1/                 final_params.pkl, training_state.pkl, stage1_metrics.json, ...
    stage2/                 + labeled_data.csv (the 10k relabeled sequences)
    stage3/
```

Each evaluation prints a table "ours vs. paper". Paper Table 1 values:

| Metric | Pretrained | SDPO | Meaning |
|---|---|---|---|
| Pred-Activity (median) | 0.17 | 6.30 | eval-oracle HepG2 activity, higher is better |
| ATAC-Acc (%) | 1.5 | 94.8 | share predicted accessible |
| 3-mer Corr | -0.061 | 0.900 | 3-letter-word statistics vs. the top 0.1% real sequences |
| JASPAR Corr | 0.249 | 0.936 | motif statistics (needs gReLU, `--jaspar`) |
| App-Log-Lik (median) | -261 | -246 | how natural the DNA looks to the pretrained model |

The paper also reports an "Entropy" column, but the released code does not compute
it and does not define it, so we do not report it.

Random seeds differ between JAX and PyTorch, so expect numbers close to the paper,
not identical to the last digit. The paper averages 3 seeds.

---

## 5. Choices, differences from the paper text, and flags

We follow the **authors' released code** by default, because that is what produced
the paper's numbers. Where the code and the paper text disagree, a flag lets you
choose:

| Topic | Default (= released code) | Flag |
|---|---|---|
| Masks for model and reference | different random masks | `--share-mask` uses the same mask (closer to the paper's equation) |
| Stage 2/3 gradients | correct `zero_grad` each step | `--reproduce-zero-grad-bug` copies the authors' Stage 2/3 script, which forgets `optimizer.zero_grad()` so gradients pile up |
| Oracles | JAX port (fast on TPU) | `--oracle-backend torch` runs the original gReLU models |
| Loss scale | per-sequence loss averaged over the 200 letters (so `beta` acts on the average) | – |
| Precision | full float32 matmuls on TPU (`jax_default_matmul_precision="highest"`) | – |

Other notes:

* The batch size N is also the number of sequences in each softmax (the paper's K).
* Training runs on one device (the batches are small); sampling and oracle scoring
  use all devices that JAX reports (one on a Colab TPU runtime, up to 8 on a TPU VM).
* Any paper setting can be changed for ablations, e.g.
  `--beta 0.4 --batch-size 200 --epochs 1 --learning-rate 1e-5`.

---

## 6. Tests

```bash
pip install pytest
python -m pytest tests -q
```

`tests/test_sdpo_jax.py` needs only JAX. `tests/test_parity_with_pytorch.py` compares
our layers, loss and Enformer with the original PyTorch code; it is skipped unless
PyTorch/gReLU are installed and `SDPO_UPSTREAM_DIR` points to the authors'
`SDPO_dna` folder.
