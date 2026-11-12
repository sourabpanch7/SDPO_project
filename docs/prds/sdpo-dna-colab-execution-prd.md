---
title: SDPO DNA Sequence Generation on Colab T4 - Product Requirements Document
description: Product requirements for a modular, notebook-driven workflow that executes the SDPO_dna codebase on general-tier Google Colab T4 compute
author: DMGAI project team
ms.date: 2026-11-07
ms.topic: overview
keywords:
  - SDPO
  - discrete diffusion
  - DNA enhancer design
  - Google Colab
  - T4
  - MLflow
---

## 1. Overview

### 1.1 Purpose

This PRD defines the product that satisfies the [SDPO DNA Colab Execution BRD](../brds/sdpo-dna-colab-execution-brd.md). The product is a reproducible workflow that runs the `SDPO_dna` folder of `hanjq17/discrete-diffusion-sdpo` (pinned to commit `f244b97b711d598e5d6ed826b342379289b5efb0`, MIT license) on a free-tier Google Colab T4 GPU. It delivers measured evidence for the paper's DNA enhancer result (ICLR 2026, "Discrete Diffusion Trajectory Alignment via Stepwise Decomposition") at a scale a T4 can support.

### 1.2 Product Summary

The product has three parts:

* A modular Python package, hosted in the sponsor's GitHub repository and cloned into Google Drive, where each module has one responsibility.
* A thin driver Colab notebook that imports the modules and runs top to bottom from a fresh runtime.
* A PDF comparison report against paper Table 1, with deviation and patch lists.

### 1.3 Source Documents

* BRD: [sdpo-dna-colab-execution-brd.md](../brds/sdpo-dna-colab-execution-brd.md). Requirement IDs BR-xxx, NFR-xx, R-xx, and D-xx used below refer to this file.
* Paper: ICLR 2026 PDF in the project folder (Sections 5.1, 5.4, Appendix B.1, B.5, C.1, C.2).
* Upstream code: `SDPO_dna` at the pinned commit.

## 2. Goals and Non-Goals

### 2.1 Goals

| ID | Goal | BRD objective | Success measure |
|----|------|---------------|-----------------|
| G-1 | Complete one end-to-end run (setup, baseline eval, Stage 1, eval, report) from a fresh runtime | BO-1 | At least 1 complete, repeatable run |
| G-2 | Show a measurable reward gain | BO-2 | Median predicted HepG2 activity on 640 samples at least 4.0 after Stage 1 (pretrained 0.17); at least 6.0 after Stages 2-3 if delivered |
| G-3 | Preserve sequence naturalness | BO-3 | ATAC-Acc at least 0.80, 3-mer correlation at least 0.80, log-likelihood not worse than pretrained |
| G-4 | Make the run repeatable by another person | BO-4 | At most 3 manual actions (account login, data upload or link confirmation, Run all) |
| G-5 | Report honestly | BO-5 | 100% of deviations from paper settings documented with reason |

### 2.2 Non-Goals

* Running `SDPO_protein` or `SDPO_llada`.
* Pretraining the diffusion model (`main_gosai.py`) or training the oracles (`train_oracle.py`).
* Re-implementing the SDPO loss or changing the model architecture.
* Baselines other than the pretrained model.
* Multi-GPU, multi-node, or paid-tier compute.
* Wet-lab validation, multi-seed variance estimates, or a user interface beyond the notebook.

## 3. Users and Use Cases

| Persona | Need | Primary interaction |
|---------|------|---------------------|
| Assignment owner (sponsor, executor) | Run and iterate on stages within about 2 hours per day, resume after session loss | Notebook, Drive folder, MLflow UI |
| Course reviewer | Verify correctness and reproducibility without reading all code | PDF report, notebook outputs, MLflow store |
| Future reuser | Rerun the recipe on a new Colab runtime | README, notebook, pinned config |

### 3.1 User Stories

| ID | Story | Acceptance criteria | BRD trace |
|----|-------|---------------------|-----------|
| US-01 | As the executor, I open the notebook on a T4 runtime and see a verified runtime summary before any work starts | Python, PyTorch, CUDA, GPU name, VRAM, RAM, and free disk are printed and stored; the run stops with a clear error when no GPU exists | BR-002 |
| US-02 | As the executor, I install pinned dependencies once and know the outcome | All modules import; installed versions are recorded; the Python 3.9 fallback is used if `gReLU` 1.0.2 cannot install, and the decision is recorded | BR-003, R-01, D4 |
| US-03 | As the executor, I get the exact upstream source and data without hand edits | Clone uses the pinned SHA; data files and checkpoints pass manifest and SHA-256 checks | BR-004, BR-005 |
| US-04 | As the executor, I run one smoke test before any long job | 64 sequences sampled, all length 200 over A, C, G, T, oracle outputs finite, seconds per sample and per training step recorded | BR-007 |
| US-05 | As the executor, I evaluate the pretrained model with the same protocol as the fine-tuned model | Baseline metrics on 640 samples (10 batches of 64) stored | BR-009 |
| US-06 | As the executor, I fine-tune Stage 1 with a T4-sized configuration | No out-of-memory error, finite loss at every step, weights saved, configuration documented | BR-010, BR-011 |
| US-07 | As the executor, I resume from the last completed stage after a disconnect | Re-running the notebook skips completed stages and reuses their saved outputs | BR-017, NFR-03 |
| US-08 | As the executor, I optionally run Stages 2 and 3 | `sdpo_retrain.py` defect patched, 10k samples labeled per stage, both stages evaluated; if not completed, the report says why | BR-012 |
| US-09 | As a reviewer, I read one report that compares pretrained, Stage 1, Stage 2-3, and paper values | PDF contains the comparison table, reduced-scale attribution, activity versus ATAC-Acc figures, deviation list, patch list | BR-018 |
| US-10 | As a reviewer, I inspect every run in MLflow | One experiment `sdpo-dna`; each atomic execution is a separate run with required parameters, metrics, tags, and artifacts | BR-016 |
| US-11 | As the executor, I run a beta sweep if time remains | At least three beta values evaluated, each its own MLflow run, trade-off plotted | BR-020 |

## 4. Scope

### 4.1 In Scope

* Environment check, dependency install, pinned clone, data acquisition and verification.
* Patch set applied to the pinned clone (paths, `wandb` flag, `GosaiFPODataset`, device placement checks).
* Smoke test, baseline evaluation, Stage 1 fine-tuning (`finetune_sdpo.py`), evaluation (`eval.py`).
* Optional Stages 2 and 3 (`gen_data.py`, `sdpo_retrain.py`) and beta sweep.
* MLflow tracking, Drive persistence, resumable stages, PDF report.

### 4.2 Out of Scope

See Section 2.2. The upstream algorithm code stays unmodified except for the documented patch set.

## 5. Solution Design

### 5.1 Architecture

```text
Colab T4 runtime
  |
  |-- Driver notebook (thin; imports modules, runs top to bottom)
  |     |
  |     |-- sdpo_colab package (cloned from sponsor GitHub repo into Drive)
  |           env_check -> deps -> source_pin -> data_assets -> patches
  |           -> smoke_test -> baseline_eval -> stage1_train -> eval
  |           -> [labeling -> stage2_train -> stage3_train] -> sweep -> report
  |           (cross-cutting: config, tracking, persistence, errors)
  |
  |-- Pinned clone of SDPO_dna (local Colab disk, patches applied, not hand-edited)
  |-- Heavy I/O on local disk; results copied to Drive after each stage
  |
Google Drive (dedicated project folder, limited access)
  |-- checkpoints, generated sequence CSVs, metrics, resolved configs
  |-- MLflow file store (sdpo-dna)
  |-- stage-completion markers
```

### 5.2 Module Responsibilities

The package name and layout are proposed and can change in design review. Each module needs at least one automated check that runs on the T4 (BR-022).

| Module | Responsibility | BRD trace |
|--------|----------------|-----------|
| `config` | Single `BASE_PATH`, stage budgets, seed, paths, resolved configuration dump | BR-006, BR-008, BR-015 |
| `env_check` | Runtime verification, GPU requirement, precision check (bf16 not silently emulated) | BR-002, NFR-04 |
| `deps` | Pinned dependency install, Python 3.9 fallback decision, version record | BR-003, R-01 |
| `source_pin` | Clone and update the pinned upstream commit, guard against protein and LLaDA code | BR-001, BR-004 |
| `data_assets` | Download or mount package, manifest, SHA-256, row count and sequence length checks | BR-005, R-02 |
| `patches` | Apply and list the patch set, then search for residual cluster paths | BR-004, BR-006, BR-012, R-08 |
| `tracking` | MLflow experiment `sdpo-dna`, run lifecycle, parameter, metric, tag, and artifact logging, wrapper around unmodified train and eval functions | BR-016, BR-008, R-13 |
| `persistence` | Drive mount with limited access, per-stage copy, completion markers, resume logic | BR-017, NFR-03, R-03, R-15 |
| `smoke_test` | Checkpoint load, 64-sample generation, validity checks, timing and device logging | BR-007, R-07 |
| `stages` | Baseline eval, Stage 1, labeling, Stage 2, Stage 3, beta sweep, each independently restartable | BR-009, BR-010, BR-012, BR-020 |
| `evaluation` | Median Pred-Activity, ATAC-Acc, 3-mer correlation, approximate log-likelihood, optional JASPAR and entropy, consistent units | BR-013, BR-014 |
| `report` | Tables, figures, deviation list, patch list, PDF generation | BR-011, BR-018, BR-021 |
| `errors` | Explicit failure with stage name for out-of-memory, non-finite loss, missing file, oracle error | BR-019 |

### 5.3 Notebook Flow

The notebook cells run top to bottom in a fresh runtime and contain no hidden state or manual file copies.

1. Mount Drive (project folder only), clone or update the project repository, read secrets from Colab secrets.
2. Runtime check (`env_check`), dependency install (`deps`), restart if the fallback requires it.
3. Pinned source clone, data verification, patch application.
4. Smoke test, then budget calculation from measured throughput.
5. Baseline evaluation.
6. Stage 1 training and evaluation.
7. Optional: labeling, Stage 2 and Stage 3 training and evaluation.
8. Optional: beta sweep.
9. Report generation and export to Drive.

### 5.4 Compute Budget Method

The smoke test measures seconds per sample, seconds per training step, and peak GPU memory. The notebook then derives, before any long run starts:

* Stage 1 step count and `K` that fit a 2-hour window or a resumable sequence of windows.
* Sampling time for 10k sequences at 128 diffusion steps.
* Oracle labeling time.

The paper Stage 1 setting (N 25, 10 epochs, about 294k steps at 0.77 s per step on paper hardware) is infeasible on a T4. The starting configuration uses the code defaults (beta 0.5, K 2000, 2 epochs, lr 1e-5; about 736 optimizer steps) and is adjusted by measurement.

## 6. Functional Requirements

Priority uses MoSCoW. The last column names the BRD requirement each item implements.

### 6.1 Environment and Source

| ID | Requirement | Priority | BRD |
|----|-------------|----------|-----|
| FR-01 | Print and persist Python, PyTorch, CUDA, GPU name, VRAM, RAM, and free disk; raise an error when no GPU is present | M | BR-002 |
| FR-02 | Install all dependencies needed by `finetune_sdpo.py`, `eval.py`, `oracle.py`, and `gen_data.py`, including `gReLU` 1.0.2; fall back to a Python 3.9 environment when installation fails and record the outcome | M | BR-003 |
| FR-03 | Clone upstream at the pinned SHA; record every local change as a named patch with reason | M | BR-004 |
| FR-04 | Fail an import or path check if any executed module references `SDPO_protein` or `SDPO_llada` | M | BR-001 |
| FR-05 | Expose one `BASE_PATH`; remove hard-coded paths in `oracle.py`, `dataloader_gosai.py`, and `hydra.run.dir`; a text search finds no residual cluster path | M | BR-006 |

### 6.2 Data and Smoke Test

| ID | Requirement | Priority | BRD |
|----|-------------|----------|-----|
| FR-06 | Verify presence of `dataset.csv.gz`, `processed_data/gosai_all.csv`, `binary_atac_cell_lines.ckpt`, `pretrained.ckpt`, `reward_oracle_ft.ckpt`, and `reward_oracle_eval.ckpt`; record SHA-256; check about 735k rows and sequence length 200 | M | BR-005 |
| FR-07 | Support Dropbox download with manual Drive upload as fallback | M | R-02, D12 |
| FR-08 | Run the smoke test: load pretrained checkpoint, sample at least 64 sequences, assert length 200 and alphabet ACGT, assert finite oracle outputs, record timings and parameter device | M | BR-007, R-07 |

### 6.3 Execution and Evaluation

| ID | Requirement | Priority | BRD |
|----|-------------|----------|-----|
| FR-09 | Evaluate the pretrained model on the same 640-sample protocol as fine-tuned models | M | BR-009 |
| FR-10 | Run Stage 1 with a documented T4 configuration; assert finite loss each step; save weights; log peak GPU memory | M | BR-010, NFR-01 |
| FR-11 | Write a deviation table comparing paper Table 5 values (Stage 1: beta 0.92, N 25, 10 epochs, lr 9e-5) with values used and reasons | M | BR-011 |
| FR-12 | Patch `sdpo_retrain.py` so `GosaiFPODataset` resolves; generate 10k samples per stage, label with the fine-tuning oracle (`mode='train'`), train Stage 2 (beta 0.4, N 200, 2 epochs, lr 1e-5) and Stage 3 (beta 0.064, N 918, 2 epochs, lr 7.4e-6), evaluate with the evaluation oracle | S | BR-012 |
| FR-13 | Report median Pred-Activity, ATAC-Acc, 3-mer correlation, and approximate log-likelihood; report JASPAR correlation (`jaspar=True`) and sequence entropy or mark them not computed with the reason | S | BR-013 |
| FR-14 | Use medians and one ATAC-Acc unit (fraction or percent) throughout; convert code outputs accordingly | M | BR-014 |
| FR-15 | Use one seed (default 0) for every stage and state it in the report with the 3-seed note | M | BR-015 |
| FR-16 | Run the beta sweep with at least three values (for example 0.1, 0.4, 0.7) on the Stage 1 setup; plot Pred-Activity versus ATAC-Acc | S | BR-020 |
| FR-17 | Stop with a message naming the stage on out-of-memory, non-finite loss, missing file, or oracle error; never emit placeholder metrics | S | BR-019 |

### 6.4 Tracking, Persistence, and Reporting

| ID | Requirement | Priority | BRD |
|----|-------------|----------|-----|
| FR-18 | Use the single MLflow experiment `sdpo-dna`, stored as files on Drive | M | BR-016, D8, D9 |
| FR-19 | Start a new MLflow run for each atomic execution: smoke test, baseline eval, Stage 1 training, each evaluation, each labeling generation, Stage 2 and 3 training, each beta sweep run | M | BR-016 |
| FR-20 | Log per run: parameters (seed, beta, K, epochs, lr, stage), metrics, runtime, status tag, resolved config, generated-sample CSV; log checkpoints as artifacts and git SHAs as tags | M | BR-016, BR-008 |
| FR-21 | Disable `wandb` by patching the `type=bool` flag or omitting it so no login prompt appears | M | BR-016, R-08 |
| FR-22 | Wrap unmodified train and eval functions for MLflow logging instead of editing the algorithm | M | R-13 |
| FR-23 | Mount Drive restricted to the project folder; after each stage write checkpoint, sample CSV, metrics, resolved config, and MLflow store; skip completed stages on rerun | M | BR-017 |
| FR-24 | Add checkpointing outside the core algorithm so long stages survive session loss | S | R-03 |
| FR-25 | Record the project repository commit used for each run; update an existing clone rather than recloning | M | BR-022 |
| FR-26 | Generate a PDF report (about 8-12 pages) with the comparison table (pretrained, Stage 1, Stage 2-3 if run, paper Table 1), reduced-scale attribution, activity versus ATAC-Acc figures, deviation list, patch list, README differences, and the in silico limitation statement | M | BR-018, BR-021, R-09 |

## 7. Non-Functional Requirements

| ID | Requirement | Verification | BRD |
|----|-------------|--------------|-----|
| NFR-P1 | Peak GPU memory fits a T4 (about 15 GB usable); evaluation batches oracle calls | Peak memory logged for Stage 1 and eval | NFR-01, R-04 |
| NFR-P2 | Dataset of about 735k sequences loads within about 12 GB system RAM | RAM logged during load | NFR-02 |
| NFR-P3 | Every stage runs or resumes within a 2-hour window including setup and Drive sync | Timing logged per stage | NFR-03 |
| NFR-P4 | Record the precision actually used; fail on silent bf16 emulation or non-finite values | Check in `env_check` and training wrapper | NFR-04 |
| NFR-P5 | Seeds set through `utils.set_seed`; state residual nondeterminism (cuDNN not forced deterministic) | Seed logged; report note | NFR-05 |
| NFR-P6 | No credentials in source or output; GitHub token only in Colab secrets; retain MIT license and attributions (MDLM, DRAKES, gReLU, Gosai et al.) | Output scan; license file check | NFR-06, R-15 |
| NFR-P7 | Scale all budgets to measured throughput | Budget cell output stored | NFR-07 |
| NFR-P8 | Keep large data and checkpoints out of Git; run heavy I/O on local disk and copy to Drive per stage | `.gitignore` check; stage logs | R-15 |

## 8. Data and Metrics Specification

### 8.1 Inputs

| Item | Detail |
|------|--------|
| Training data | Gosai et al. 2023 MPRA, about 735k sequences of 200 bp; reward is the `hepg2` column |
| Pretrained model | `pretrained.ckpt` (DRAKES data package) |
| Oracles | `reward_oracle_ft.ckpt` for labeling, `reward_oracle_eval.ckpt` for reporting, `binary_atac_cell_lines.ckpt` for ATAC-Acc |
| Source package | Dropbox `DRAKES_data.zip`; size to be confirmed in week 1 |

### 8.2 Evaluation Metrics

| Metric | Definition and unit | Paper pretrained | Target |
|--------|---------------------|------------------|--------|
| Median Pred-Activity | Median HepG2 prediction of the evaluation oracle on 640 samples | 0.17 | Stage 1 at least 4.0; Stage 2-3 at least 6.0 (paper 6.30) |
| ATAC-Acc | Fraction of samples classified accessible; reported as a fraction in this project (paper uses percent) | 1.5% | At least 0.80 |
| 3-mer correlation | Pearson correlation of 3-mer frequencies | -0.061 | At least 0.80 |
| Approximate log-likelihood | Median | -261 | Not worse than pretrained |
| JASPAR correlation, sequence entropy | Reported or marked not computed with reason | n/a | Should |

### 8.3 MLflow Schema

| Element | Content |
|---------|---------|
| Experiment | `sdpo-dna` (the only experiment for this project) |
| Run name | `<stage>-<method>-seed<seed>[-beta<value>]` |
| Parameters | `stage`, `seed`, `beta`, `K`, `epochs`, `lr`, precision, upstream and project git SHAs |
| Metrics | Metrics from 8.2, training loss per step, runtime seconds, peak GPU memory |
| Tags | Status (`success`, `failed`), method, experiment family (`smoke`, `baseline`, `stage1`, `labeling`, `stage2`, `stage3`, `sweep`), comparison tag |
| Artifacts | Resolved config, generated-sample CSV, figures, tables, checkpoints, software and hardware context |

> [!NOTE]
> The repository-wide Copilot instructions require the experiment name `reverse-diffusion-state-reconstruction` for the reverse-diffusion assignment. The BRD records sponsor decision D8, which names this project's experiment `sdpo-dna` and requires it to stay distinct from other project experiments. This PRD follows D8. Confirm the intent before implementation (see Section 12).

## 9. Delivery Plan

Delivery takes 3-4 weeks at about 2 hours per day. Week 4 is buffer.

| Week | Deliverables | Exit gate |
|------|--------------|-----------|
| 1 | `config`, `env_check`, `deps`, `source_pin`, `data_assets`, `patches`, `tracking`, `persistence`, `smoke_test`, baseline eval; R-01 decision; data manifest; measured step time | FR-01 to FR-09, FR-18 to FR-23 met |
| 2 | Stage 1 training and evaluation; deviation table; unit and metric conversion | FR-10, FR-11, FR-13, FR-14 met; Stage 1 milestone reached |
| 3 | `sdpo_retrain.py` patch, labeling, Stages 2 and 3 | FR-12 met or blocker documented |
| 4 | Report, rerun of failures, beta sweep, fresh-runtime rerun | FR-16, FR-25, FR-26 met; G-4 verified |

Scheduling rules:

* Stage 1 has priority. If week 1 slips by more than 3 days, Stages 2 and 3 move into week 4, and if they do not fit they are dropped and documented.
* Budgets for Stage 1, sampling, and labeling are set from smoke-test measurements before any long run.

## 10. Test and Acceptance Plan

| Level | Check | Runs on |
|-------|-------|---------|
| Module | One automated check per module (for example `env_check` fails without GPU, `data_assets` rejects a bad checksum, `patches` finds no cluster paths) | T4 |
| Integration | Smoke test: checkpoint load, 64 valid sequences, finite oracle outputs | T4 |
| Stage | Finite loss at every step, weights saved, metrics logged to MLflow | T4 |
| Resume | Interrupt a stage, rerun the notebook, confirm completed stages are skipped and the interrupted stage restarts | T4 |
| End to end | Fresh runtime, Run all, at most 3 manual actions | T4 |
| Report | Every number in the PDF traces to an MLflow run ID | Local or Colab |

The product is accepted when all Must requirements pass, the Stage 1 targets in Section 2.1 are met or the shortfall is explained against reduced scale, and a reviewer can trace each reported metric to a run.

## 11. Risks, Assumptions, Dependencies

Risks follow BRD Section 11 (R-01 to R-15). Product-level handling:

| BRD risk | Product handling |
|----------|------------------|
| R-01 `gReLU` install failure | `deps` module with fallback; decision made in week 1 |
| R-03 Session loss | `persistence` markers and `stages` resume; optional checkpointing (FR-24) |
| R-04, R-05 Memory and scale | Budget from smoke test; reduce `K`; batch oracle calls |
| R-06 `GosaiFPODataset` missing | Patch in `patches`; Stages 2 and 3 are Should |
| R-08, R-13 `wandb` and MLflow | Patch flag, MLflow wrapper (FR-21, FR-22) |
| R-10 Metric mismatch | `evaluation` unit and statistic conversion (FR-13, FR-14) |
| R-14 Limited effort | Weekly gates in Section 9 |
| R-15 Drive and Git behavior | Local disk for heavy I/O, Drive copy per stage, token in Colab secrets |

Assumptions and dependencies are those in BRD Sections 11 and 12, including the Dropbox package being downloadable (D12), a T4 runtime available for long enough sessions, and the Python 3.9 fallback being acceptable (D4).

### 11.1 Environment Note

Repository-wide Copilot guidance targets Python 3.14 for local Jupyter execution and a single project-root `.venv`. This product runs on Colab, where the Python version is managed by the runtime and the upstream stack may require the Python 3.9 fallback. The notebook records the actual runtime version (FR-01). Local development of the modules and report generation uses the project-root `.venv`.

## 12. Open Items for Review

| ID | Item | Owner | Needed by |
|----|------|-------|-----------|
| OI-1 | Confirm MLflow experiment name `sdpo-dna` against the repository-wide `reverse-diffusion-state-reconstruction` rule | Sponsor | Before week 1 implementation |
| OI-2 | Confirm package name and layout in Section 5.2 | Sponsor | Week 1 |
| OI-3 | Verify data package manifest and size (BR-005) | Executor | Week 1 |
| OI-4 | Record the R-01 dependency install outcome | Executor | Week 1 |
| OI-5 | Confirm report length (default 8-12 pages) | Sponsor | Week 4 |
| OI-6 | Assign owners to risks R-01 to R-15 | Sponsor | Week 1 |

## 13. Traceability Summary

| BRD requirement | PRD requirement |
|-----------------|-----------------|
| BR-001 | FR-04 |
| BR-002 | FR-01 |
| BR-003 | FR-02 |
| BR-004 | FR-03 |
| BR-005 | FR-06, FR-07 |
| BR-006 | FR-05 |
| BR-007 | FR-08 |
| BR-008 | FR-20 |
| BR-009 | FR-09 |
| BR-010, BR-011 | FR-10, FR-11 |
| BR-012 | FR-12 |
| BR-013, BR-014 | FR-13, FR-14 |
| BR-015 | FR-15 |
| BR-016 | FR-18 to FR-22 |
| BR-017 | FR-23, FR-24 |
| BR-018, BR-021 | FR-26 |
| BR-019 | FR-17 |
| BR-020 | FR-16 |
| BR-022 | FR-25, Section 5.2 |
| NFR-01 to NFR-07 | NFR-P1 to NFR-P7 |
