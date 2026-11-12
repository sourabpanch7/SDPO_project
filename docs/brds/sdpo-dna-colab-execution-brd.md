---
title: SDPO DNA Sequence Generation on Colab T4 - Business Requirements Document
description: Business requirements for executing only the SDPO_dna codebase (discrete diffusion DNA enhancer design) on general-tier Google Colab T4 compute
author: DMGAI project team
ms.date: 2026-11-06
ms.topic: overview
keywords:
  - SDPO
  - discrete diffusion
  - DNA enhancer design
  - Google Colab
  - T4
---

## 1. Business Context and Background

The ICLR 2026 paper "Discrete Diffusion Trajectory Alignment via Stepwise Decomposition" proposes SDPO, an offline preference-optimization method for masked discrete diffusion models. Its DNA experiment fine-tunes a pretrained masked diffusion model (MDLM-based, CNN backbone) to generate 200 bp enhancer sequences with high predicted HepG2 activity. The authors report a median predicted activity of 6.30 versus 0.17 for the pretrained model (paper Table 1).

The reference implementation is the `SDPO_dna` folder of `hanjq17/discrete-diffusion-sdpo` (MIT license). This initiative executes that folder only. The protein (`SDPO_protein`) and language (`SDPO_llada`) folders are out of scope.

Source material:

* Paper: ICLR 2026 PDF in the project folder (Sections 5.1, 5.4, Appendix B.1, B.5, C.1, C.2).
* Code: `SDPO_dna` at commit `f244b97b711d598e5d6ed826b342379289b5efb0` (main at time of writing).
* Compute: general-tier (free) Google Colab with a single NVIDIA T4 GPU.

## 2. Problem Statement and Business Drivers

### Problem

The upstream code was written for a Linux/conda environment (Python 3.9.18, PyTorch 2.3.1 with CUDA 12.1, `gReLU` 1.0.2) with hard-coded cluster paths and assumes datacenter GPUs. It has not been run on free-tier Colab. Reading the code shows several conditions that will stop or silently distort a run unless they are handled (see Section 11).

### Drivers

* Assignment deliverable: demonstrate a working, evidenced reproduction of SDPO for DNA sequence generation.
* Cost: no paid compute or paid Colab tier is available.
* Credibility: reported numbers must be traceable to a pinned code version, data version, seed, and configuration.

## 3. Business Objectives and Success Metrics

Paper reference values come from Table 1 (3 seeds, medians). Target values are proposed and need sponsor confirmation (see Section 12).

| ID | Objective | Metric | Baseline | Target | Timeframe |
|----|-----------|--------|----------|--------|-----------|
| BO-1 | Execute SDPO DNA fine-tuning end to end on a free Colab T4 | Count of complete runs (setup, baseline eval, fine-tune, eval, report) | 0 | At least 1 complete run, repeatable from a fresh runtime | Stage 1 complete by end of week 2; full delivery within 3-4 weeks (Section 8.1) |
| BO-2 | Show a measurable reward gain | Median predicted HepG2 activity on 640 generated samples, evaluation oracle | Pretrained: 0.17 (paper), re-measured locally | Stage 1: at least 4.0 (paper Fig. 3 shows about 4.8 before iterative labeling, visual estimate). After Stages 2-3 (planned, good to have): at least 6.0 (paper 6.30). Thresholds confirmed by sponsor | Stage 1: end of week 2; Stages 2-3: end of week 3 |
| BO-3 | Preserve sequence naturalness while optimizing reward | ATAC-Acc (fraction), 3-mer Pearson correlation, median approximate log-likelihood | Pretrained: 1.5%, -0.061, -261 (paper) | ATAC-Acc at least 0.80; 3-mer correlation at least 0.80; log-likelihood not worse than pretrained. Thresholds confirmed by sponsor | Same as BO-2 |
| BO-4 | Make the run repeatable by another person | Manual actions needed from a fresh runtime | Not measured | At most 3 (account login, data upload or link confirmation, Run all) | End of week 4 |
| BO-5 | Report honestly | Share of deviations from paper settings documented with reason | 0% | 100% | With final report |

## 4. Stakeholders and Roles

| Stakeholder | Role | Interest |
|-------------|------|----------|
| Assignment owner (project lead) | Sponsor, executor | Working reproduction and defensible report |
| Course reviewers | Evaluators | Evidence of correctness, reproducibility, understanding of method |
| Upstream authors (Han, Wang et al.) | External, no involvement | Correct attribution and license compliance (MIT) |
| Google Colab platform | Compute provider | Imposes GPU, RAM, disk, and session limits |
| Data and checkpoint providers (Gosai et al. dataset, DRAKES weights, gReLU) | External dependencies | Availability and attribution |

## 5. Scope

### In scope

* Environment setup for `SDPO_dna` on Colab T4.
* Acquisition and verification of the provided dataset, pretrained diffusion checkpoint, and reward oracles.
* Baseline evaluation of the pretrained model.
* Stage 1 SDPO fine-tuning on the original enhancer dataset (`finetune_sdpo.py`).
* Evaluation of the fine-tuned model with the repository evaluation code (`eval.py`).
* Optional Stages 2 and 3 iterative labeling (`gen_data.py`, `sdpo_retrain.py`), conditional on resolving the defect in BR-012.
* Persisting artifacts and producing a comparison report against paper Table 1.
* Modular project code plus a driver Colab notebook (BR-022).

### Out of scope

* `SDPO_protein` and `SDPO_llada`.
* Pretraining the diffusion model (`main_gosai.py`) and training the reward oracles (`train_oracle.py`); provided checkpoints are used.
* Re-implementing the SDPO loss or changing the model architecture.
* Baselines other than the pretrained model (DRAKES, D2-DPO, SMC, TDS, CFG, and others).
* Multi-GPU, multi-node, or paid-tier compute.
* Wet-lab validation. All activity values are model predictions.

## 6. Current and Future Business Processes

### Current state (upstream README)

1. Create a conda environment `sedd` (Python 3.9.18) and run `env.sh`.
2. Install `gReLU` 1.0.2 from source.
3. Download `DRAKES_data.zip` from Dropbox into `BASE_PATH`.
4. Edit `base_path` in several files and `hydra.run.dir` in the config.
5. Run `python finetune_sdpo.py`.
6. Evaluate (README references `eval.ipynb`, which is not in the folder).

### Future state

1. Open one Colab notebook on a T4 runtime and run the environment check cell.
2. Install pinned dependencies and clone the repository at the pinned commit.
3. Download or mount data and checkpoints, verify the file manifest and checksums.
4. Apply the documented patch set (paths, known defects) and run the smoke test.
5. Evaluate the pretrained baseline, run Stage 1, evaluate.
6. Optionally run Stages 2 and 3.
7. Persist artifacts and generate the comparison report.

## 7. Business Requirements

Priority uses MoSCoW (M = Must, S = Should, C = Could).

### 7.1 Environment and reproducibility

| ID | Requirement | Objective | Acceptance criteria | Priority |
|----|-------------|-----------|---------------------|----------|
| BR-001 | Execute only `SDPO_dna`; do not install or run protein or LLaDA code | BO-1 | No import of or path to `SDPO_protein` or `SDPO_llada` in the run | M |
| BR-002 | Verify the runtime before any work | BO-1, BO-4 | Notebook prints and stores Python version, PyTorch and CUDA versions, GPU name (expected T4), VRAM, RAM, free disk; fails explicitly if no GPU | M |
| BR-003 | Install all dependencies needed by `finetune_sdpo.py`, `eval.py`, `oracle.py`, `gen_data.py` including `gReLU` 1.0.2 | BO-1 | All modules import without error; installed versions are recorded; if `gReLU` 1.0.2 cannot be installed on the Colab Python, a documented fallback environment is used (see R-01) | M |
| BR-004 | Pin the source to commit `f244b97b711d598e5d6ed826b342379289b5efb0` | BO-4, BO-5 | Clone uses the SHA; every local change is listed as a patch with reason | M |
| BR-005 | Acquire and verify data and weights | BO-1 | Files present: `mdlm/gosai_data/dataset.csv.gz`, `mdlm/gosai_data/processed_data/gosai_all.csv`, `mdlm/gosai_data/binary_atac_cell_lines.ckpt`, `mdlm/outputs_gosai/pretrained.ckpt`, `mdlm/outputs_gosai/lightning_logs/reward_oracle_ft.ckpt`, `reward_oracle_eval.ckpt`; SHA-256 recorded; row count of dataset about 735k and sequence length 200 | M |
| BR-006 | Provide one configurable `BASE_PATH` and remove all developer-specific absolute paths | BO-4 | `oracle.py` (hard-coded `/data/scratch/wangchy/seqft/`), `dataloader_gosai.py`, and `hydra.run.dir` use the configured path; a text search finds no residual cluster path in executed modules | M |
| BR-007 | Run a smoke test before long jobs | BO-1 | Pretrained checkpoint loads; at least 64 sequences are sampled; every sequence has length 200 and only A, C, G, T; oracle outputs are finite; measured seconds per sample and per training step are recorded | M |
| BR-008 | Record seeds and configuration for every run | BO-4 | Seed, resolved Hydra config, command-line arguments, and git SHA saved with each run | M |

### 7.2 Execution and evaluation

| ID | Requirement | Objective | Acceptance criteria | Priority |
|----|-------------|-----------|---------------------|----------|
| BR-009 | Evaluate the pretrained model with the same protocol as the fine-tuned model | BO-2, BO-3 | Baseline metrics computed on the same number of samples (default 10 batches of 64) and stored | M |
| BR-010 | Run Stage 1 SDPO fine-tuning with a configuration that fits a T4 | BO-1, BO-2 | Run completes without out-of-memory error; loss is finite at every step; trained weights saved; configuration (batch size `K`, `beta`, epochs, learning rate) documented | M |
| BR-011 | Document every deviation from paper hyperparameters | BO-5 | Table comparing paper Table 5 values with values used, with reason. Paper Stage 1: beta 0.92, N 25, 10 epochs, lr 9e-5. Code defaults: beta 0.5, K 2000, 2 epochs, lr 1e-5 | M |
| BR-012 | Plan for and deliver iterative labeling Stages 2 and 3 (good to have; scheduled in week 3, Stage 1 is never blocked by it) | BO-2 | `sdpo_retrain.py` imports `GosaiFPODataset`, which is not defined in `dataloader_gosai.py`; the defect is resolved with a documented minimal patch. Stage 2 (10k samples, beta 0.4, N 200, 2 epochs, lr 1e-5) and Stage 3 (10k samples, beta 0.064, N 918, 2 epochs, lr 7.4e-6) are labeled with the fine-tuning oracle (`mode='train'`) and evaluated with the evaluation oracle. If not completed, the report states why | S |
| BR-013 | Report the full paper metric set | BO-2, BO-3 | Median Pred-Activity, ATAC-Acc, 3-mer correlation, approximate log-likelihood reported. JASPAR correlation (needs `jaspar=True`) and sequence entropy are reported or explicitly marked not computed with the reason; the evaluation loop in `finetune_sdpo.py` does not compute either | S |
| BR-014 | Report metrics in comparable units and statistics | BO-5 | Medians (code logs means); ATAC-Acc stated as a fraction or percent consistently (paper uses percent, code returns a fraction) | M |
| BR-015 | Use a single seed | BO-5 | One seed (default 0, as in the scripts) is used for every stage; the seed is stated in the report together with the note that the paper averages 3 seeds, so no variance estimate is available | M |
| BR-016 | Track runs in a new MLflow experiment dedicated to this project | BO-4 | One MLflow experiment named `sdpo-dna` (distinct from any other project experiment). Every atomic execution (smoke test, baseline evaluation, Stage 1 training, each evaluation, each iterative-labeling generation, Stages 2 and 3 training) is its own MLflow run. Each run logs parameters (including seed, beta, K, epochs, lr, stage), metrics, runtime, status tag, resolved config, and generated-sample CSV; checkpoints and git SHA are logged as artifacts or tags. `wandb` is disabled (the `--wandb` flag uses `type=bool` so `False` is treated as true; the code must be patched or the flag omitted so no login prompt blocks the run). The MLflow store is kept on Google Drive so runs survive session loss | M |

### 7.3 Outputs and reporting

| ID | Requirement | Objective | Acceptance criteria | Priority |
|----|-------------|-----------|---------------------|----------|
| BR-017 | Persist artifacts on Google Drive | BO-1 | Drive is mounted with access limited to a dedicated project folder; after each stage the checkpoint, generated sequences (CSV), metrics, resolved config, and the MLflow store are written there; re-running resumes from the last completed stage | M |
| BR-018 | Deliver both a Colab notebook and a comparison report | BO-2, BO-3, BO-5 | The notebook runs the full workflow from a fresh runtime using the modular code (BR-022). The report is a PDF. It contains a table with pretrained, Stage 1, Stage 2-3 (if run), and paper Table 1 values; a statement of which differences are attributable to reduced scale; figures for activity versus ATAC-Acc; the deviation list and patch list | M |
| BR-019 | Fail explicitly | BO-5 | Out-of-memory, non-finite loss, missing file, or oracle error stops the run with a message naming the stage; no placeholder metrics | S |
| BR-020 | Run a beta sweep as in Appendix C.2 Table 8 (wanted; scheduled in the week 4 buffer if time remains) | BO-5 | At least three beta values (for example 0.1, 0.4, 0.7) evaluated with the Stage 1 setup, single seed, each as its own MLflow run; trade-off between Pred-Activity and ATAC-Acc plotted | S |
| BR-021 | State research-use limits | BO-5 | Report states that outputs are in silico predictions from a learned oracle, and notes the paper's stated limitation that reward models may be noisy | S |
| BR-022 | Provide modular code that the notebook executes | BO-1, BO-4 | Project code is organized into small modules with one responsibility each (for example environment check, data acquisition and verification, patch application, MLflow tracking, training and labeling stages, evaluation, reporting). The notebook is a thin driver that imports these modules and runs top to bottom. Upstream `SDPO_dna` files are not hand-edited in place: required changes are applied as a documented patch set to the pinned clone. Modules are fetched on a fresh runtime by cloning the sponsor's GitHub repository into the mounted Google Drive (D13); if the clone already exists it is updated, not recloned. The workflow records the repository commit used for each run. Each module has at least a basic automated check (for example smoke-test function) that can run on the T4 | M |

## 8. Compute and Non-Functional Requirements

Colab free-tier limits change over time and are not guaranteed. Verify each value at runtime (BR-002).

| ID | Requirement | Acceptance criteria |
|----|-------------|---------------------|
| NFR-01 | Fit in T4 GPU memory (about 15 GB usable) | Peak GPU memory recorded for Stage 1; no out-of-memory error. Backbone is small (`dnaconv`, hidden dim 128, 4 CNN stacks, length 200), but training holds the model, a frozen reference model, and `K` sequences at once, and evaluation scores all samples with a gReLU Enformer-based oracle |
| NFR-02 | Fit in Colab system RAM (about 12 GB) | The dataset (about 735k sequences, 200 tokens) loads without exhausting RAM |
| NFR-03 | Fit in a working window | The sponsor can spend about 2 hours per day. Every stage must be runnable, or resumable, within a 2-hour window (including setup and Drive sync); Colab can also interrupt sessions without notice, so stages are independently restartable and reuse the previous stage's saved outputs |
| NFR-04 | Numeric precision | The T4 has no native bfloat16 support. The config sets `precision: bf16` for the Lightning trainer used only by `main_gosai.py`; `finetune_sdpo.py` uses a manual loop. The notebook records the precision actually used and fails if bf16 is silently emulated or if non-finite values appear |
| NFR-05 | Determinism | Seeds set through `utils.set_seed`; remaining nondeterminism (cuDNN not forced deterministic in the code) is stated in the report |
| NFR-06 | Security and licensing | No credentials in notebook source or output; data and weights are used under their original terms; upstream MIT license and attributions (MDLM, DRAKES, gReLU, Gosai et al.) retained |
| NFR-07 | Time budget | Total step time is measured in BR-007 and the plan is scaled to it. Reference only: paper reports 0.77 s per SDPO step on its hardware, which makes the paper Stage 1 setting (N 25, 10 epochs, about 735k/25 steps per epoch, about 294k steps) infeasible on a free T4 |

### 8.1 Delivery Plan and Effort Budget

Delivery window is 3-4 weeks at about 2 hours per day, which is roughly 42-56 hours in total (about 14 hours per week if worked daily). The plan below uses 4 weeks; week 4 is buffer.

| Week | Focus | Exit gate |
|------|-------|-----------|
| 1 | Runtime check, dependency install (R-01 decision), repository pin, data download and manifest (R-02), path patches, MLflow setup, smoke test, pretrained baseline evaluation | BR-002 to BR-009 and BR-016 met; step time measured |
| 2 | Stage 1 fine-tuning (mandatory), evaluation, comparison with baseline | BR-010, BR-011, BR-013, BR-014 met; Stage 1 milestone reached |
| 3 | Stages 2 and 3: patch `sdpo_retrain.py`, generate and label 10k samples per stage, train, evaluate | BR-012 met or its blocker documented |
| 4 | Report, reruns for failures, beta sweep (BR-020), fresh-runtime rerun to check BO-4 | BR-018 to BR-022 met |

Scheduling rules:

* Stage 1 has priority over Stages 2 and 3; if week 1 slips by more than 3 days, Stages 2 and 3 move into the week 4 buffer, and if they still do not fit they are dropped and documented.
* The week 1 smoke test sets the training and generation budget: Stage 1 steps, sampling time for 10k sequences (128 diffusion steps each), and oracle labeling time are all computed from measured throughput before any long run starts.

## 9. Data and Reporting Requirements

| Item | Detail |
|------|--------|
| Training data | Gosai et al. 2023 MPRA enhancer data, about 735k sequences of 200 bp with `hepg2`, `k562`, `sknsh` activity; SDPO uses the `hepg2` column as reward |
| Pretrained model | `pretrained.ckpt` from the DRAKES data package |
| Oracles | Fine-tuning oracle (`reward_oracle_ft.ckpt`) used for labeling; evaluation oracle (`reward_oracle_eval.ckpt`) used for reporting; ATAC classifier `binary_atac_cell_lines.ckpt` |
| Source package | Dropbox `DRAKES_data.zip` linked from the README. Size is not stated; availability and size must be confirmed (R-02) |
| Run record | Git SHA, package versions, GPU info, seed, resolved config, wall-clock per stage |
| Result tables | Metrics per run and per stage; comparison with paper Table 1 |
| Artifacts | Checkpoints, generated sequences with oracle predictions, figures, patch list |

## 10. Benefits and High-Level Economics

* Cost: no cash cost (free tier). Cost is human effort and Colab availability.
* Benefit: a verified, documented reproduction that the assignment can cite, plus a reusable setup recipe for Colab.
* Compute budget: to be set after BR-007 measures step time. Stage 1 with code defaults (K 2000, 2 epochs) is about 736 optimizer steps (735,156 / 2,000 = 368 steps per epoch); Stages 2-3 are small (10k sequences each) but need generation with 128 diffusion steps and oracle labeling.

## 11. Risks, Assumptions, Dependencies, and Constraints

### Risk register

Probability (P) and Impact (I): L = low, M = medium, H = high.

| ID | Risk | P | I | Mitigation |
|----|------|---|---|------------|
| R-01 | `gReLU` 1.0.2 and its pins (`captum==0.5.0`, `bpnet-lite==0.5.7`, `pymemesuite`) fail to install on Colab's current Python and PyTorch | H | H | Install-and-import check first; Python 3.9 fallback environment (for example condacolab) with the upstream versions is approved by the sponsor; record the outcome. Decide in week 1 because a kernel restart and reinstall cost part of a 2-hour window |
| R-02 | Dropbox download blocked, throttled, or link removed (assumed available per D12) | L | H | Keep manual upload to Drive as fallback; verify manifest and checksums |
| R-03 | Session disconnect or usage limit interrupts a stage | H | M | Persist after each stage; the training loop only saves at the end, so keep stages short or add checkpointing outside the core algorithm |
| R-04 | Out-of-memory with large `K` or large oracle batches (evaluation sends all 640 samples to the oracle at once) | M | M | Reduce `K`; batch oracle calls; record peak memory |
| R-05 | Paper hyperparameters infeasible on T4 (about 294k steps for Stage 1) | H | M | Use reduced-scale configuration; document per BR-011; expect lower reward than paper |
| R-06 | `sdpo_retrain.py` fails on missing `GosaiFPODataset` | H | M | Minimal documented patch; otherwise Stages 2-3 stay out of the delivered result |
| R-07 | Trainable model device placement is implicit in `finetune_sdpo.py` (the reference model is moved to CUDA, the trained model is not explicitly) | M | M | Confirm in smoke test; log the device of parameters |
| R-08 | `--wandb` flag cannot be turned off from the command line; interactive login blocks | H | M | See BR-016 |
| R-09 | Stale README (mentions `finetune_reward_bp.py` and `eval.ipynb`, absent from the folder) | H | L | Follow the code, not the README; list differences in the report |
| R-10 | Metric mismatch with paper (mean versus median, fraction versus percent, no entropy, JASPAR off) | H | M | BR-013, BR-014 |
| R-11 | Reward over-optimization at small beta lowers ATAC-Acc and naturalness | M | M | Monitor ATAC-Acc and 3-mer correlation each evaluation; keep beta within the studied range |
| R-12 | Results differ from paper due to reduced scale, a single seed, or library versions | M | M | Report as measured; state that no variance estimate exists (BR-015) |
| R-13 | Upstream stack (Python 3.9, wandb, local modules) differs from the sponsor's tracking choice (new MLflow experiment) | M | M | Disable wandb, add MLflow logging in a wrapper around the unmodified training and evaluation functions (BR-016); confirm MLflow installs in the chosen environment |
| R-14 | Limited effort (about 2 hours per day) and Colab session or GPU availability delay milestones | M | H | Stage gates in Section 8.1; Stage 1 prioritized; Stages 2-3 can move into the week 4 buffer or be dropped with documentation |
| R-15 | Git operations on a Drive mount are slow or fail on large or many files, and Drive sync can leave stale files; authentication to a private GitHub repository needs a token | M | M | Keep large data and checkpoints out of the Git repository (ignore them); run heavy I/O on the local Colab disk and copy results to Drive per stage; store any GitHub token in Colab secrets, never in code or output |

### Assumptions

* The Dropbox package is downloadable from the sponsor's network (sponsor decision D12) and contains the files listed in BR-005, including `processed_data/gosai_all.csv`, which `finetune_sdpo.py` reads by default. The file contents are not yet verified; week 1 checks the manifest.
* The T4 runtime will be available for sessions long enough to complete Stage 1 at reduced scale.
* The upstream code at the pinned commit is functionally correct apart from the items in the risk register.

### Dependencies

* GitHub repository `hanjq17/discrete-diffusion-sdpo` (MIT).
* Dropbox data package; `gReLU` 1.0.2; PyTorch with CUDA; Lightning, Hydra, OmegaConf, timm, scipy, pandas.
* Google account for Colab and Drive.

### Constraints

* Free-tier Colab T4 only; limits can change without notice.
* DNA task only.
* One seed.
* Delivery in 3-4 weeks at about 2 hours per day.
* Upstream algorithm code stays unmodified except for the documented patch set.

## 12. Sponsor Decisions and Open Questions

### Decisions recorded (2026-11-06)

| ID | Decision | Effect |
|----|----------|--------|
| D1 | Stage 1 is mandatory; Stages 2 and 3 are planned and delivered as good to have | BR-010 Must, BR-012 Should, Section 8.1 |
| D2 | Proposed targets in BO-2 and BO-3 accepted | Section 3 |
| D3 | Track with a new MLflow experiment for this project | BR-016 |
| D4 | Python 3.9 fallback environment on Colab is acceptable | R-01, BR-003 |
| D5 | One seed | BR-015 |
| D6 | Artifacts stored on Google Drive | BR-017 |
| D7 | 3-4 weeks, about 2 hours per day | NFR-03, Section 8.1, R-14 |
| D8 | MLflow experiment name is `sdpo-dna` | BR-016 |
| D9 | MLflow store is files on Google Drive | BR-016, BR-017 |
| D10 | Deliver both a notebook and a report; modular code that the notebook executes is expected | BR-018, BR-022 |
| D11 | Beta sweep is wanted if time remains | BR-020 |
| D12 | Assume the Dropbox package can be downloaded; keep the manual-upload fallback | R-02, assumptions |
| D13 | Project modular code lives in the sponsor's GitHub repository, cloned into Google Drive | BR-022, R-15 |
| D14 | The report is delivered as PDF | BR-018 |

### Open questions

None blocking. Items to settle during week 1 are listed in the quality gates.

## 13. Quality Gates

* Objectives are specific and measurable (Section 3).
* Each requirement traces to an objective (Section 7).
* Risks have mitigations (Section 11); owners to be assigned.
* Pending before approval: verification of the data package manifest (BR-005) and the result of the dependency install test (R-01), both in week 1. The report length is not specified; default is a concise report (about 8-12 pages) unless the sponsor says otherwise.
