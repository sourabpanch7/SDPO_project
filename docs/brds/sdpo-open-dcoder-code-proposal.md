---
title: SDPO on Open-dCoder-0.5B for Python Code Generation - Research Proposal
description: Proposal to transfer SDPO from DNA enhancer design to a small masked-diffusion code model with executable rewards on collaborative Colab-class compute
author: DMGAI project team
ms.date: 2026-11-26
ms.topic: proposal
keywords:
  - SDPO
  - Open-dCoder
  - discrete diffusion
  - code generation
  - HumanEval
  - MBPP
  - Colab
---

# SDPO for Code Generation with Open-dCoder-0.5B

## 1. Executive summary

We propose applying **SDPO** (Discrete Diffusion Trajectory Alignment via Stepwise Decomposition; Han et al., ICLR 2026) to **Open-dCoder-0.5B**, a public ~0.5–0.6B masked diffusion code model. The goal is to show that the same offline preference-optimization recipe that improved DNA enhancer design also improves **Python code generation**, using **unit-test pass rate** as a clean, executable reward.

This extends our completed DNA Colab-TPU reproduction (`sdpo_jax`, 3 seeds, paper Stages 1–3) into a second domain without requiring 7–8B models or multi-node A100 clusters.

| Item | Proposal |
|------|----------|
| Base model | `fredzzp/open-dcoder-0.5B` (masked diffusion, Qwen2-style) |
| Method | SDPO + optional iterative labeling (paper DNA recipe) |
| Reward | Executable: fraction of unit tests passed (0/1 or soft) |
| Primary metrics | HumanEval / HumanEval+ and MBPP / MBPP+ Pass@1 and Pass@10 |
| Compute | Colab T4/L4 (LoRA-SDPO) or short full fine-tune on a single 24–40 GB GPU |
| Delivery | 3–4 weeks part-time; modular package + Colab notebook + comparison report |

---

## 2. Motivation and problem

### 2.1 Why this extension

1. **Domain transfer of a method we already validated.** DNA SDPO is done; reviewers/sponsors ask what else the method can do.
2. **Code is a better reward domain than DNA oracles.** Pass/fail on hidden tests is ground-truth-ish; Enformer rewards are noisy predictors (paper Appendix D limitation).
3. **Open-dCoder is the smallest serious public code dLLM.** DiffuCoder / Dream-Coder / LLaDA are 7–8B and need multi-GPU. Open-dCoder reports HumanEval Pass@1 **20.8** / Pass@10 **38.4** and MBPP Pass@1 **16.7** / Pass@10 **38.4** at 0.5B.
4. **SDPO is a natural fit.** DiffuCoder already explored diffusion-native RL (coupled-GRPO) at 7B; an offline SDPO study at 0.5B is complementary, cheaper, and aligned with our DNA work.

### 2.2 Why not reuse `sdpo_jax` as-is

The DNA stack is ACGT / CNN / Enformer-specific. Code needs:

- large tokenizer vocab and transformer backbone  
- prompt-conditioned generation (`diffusion_generate`)  
- sandboxed code execution as the reward  

This proposal is a **new PyTorch track** that reuses SDPO *math* and project process (BRD/PRD style, Colab, Drive persistence, honest deviation report), not the DNA JAX code.

---

## 3. Objectives and success metrics

| ID | Objective | Metric | Baseline | Target | Notes |
|----|-----------|--------|----------|--------|-------|
| CO-1 | Run SDPO end-to-end on Open-dCoder | Complete pipeline: baseline eval → train → eval → report | 0 | ≥1 complete run | Must |
| CO-2 | Improve code correctness | HumanEval Pass@1 (primary); also Pass@10, HumanEval+, MBPP, MBPP+ | Re-measure Open-dCoder baseline on our harness | **+2 to +5 absolute Pass@1** on HumanEval vs our baseline, without large Pass@10 collapse | Must; paper DNA had large reward lift—code lifts are typically smaller |
| CO-3 | Avoid reward hacking / syntax collapse | Share of syntactically valid Python; mean tests passed; length stats | Baseline | Validity not worse than baseline by >5 pp; no empty/repetitive dumps | Must |
| CO-4 | Stay on collaborative compute | Peak VRAM fits T4 (LoRA) or ≤1×24–40 GB GPU (full/LoRA) | — | Documented peak memory + wall-clock | Must |
| CO-5 | Honest scientific reporting | Deviation table vs DNA SDPO / upstream SDPO_llada | — | 100% of setting changes documented | Must |

**Non-goals (v1):** beating DiffuCoder-7B; multi-language beyond Python; wet-lab-style formal verification; re-pretraining Open-dCoder; porting to JAX.

---

## 4. Technical approach

### 4.1 Base model

| Property | Value |
|----------|--------|
| Checkpoint | [`fredzzp/open-dcoder-0.5B`](https://huggingface.co/fredzzp/open-dcoder-0.5B) |
| Family | Masked diffusion LM (bidirectional attention) |
| Size | ~0.5–0.6B parameters (bf16) |
| Generation API | `model.diffusion_generate(...)` with `trust_remote_code=True` |
| Reference code / eval | [pengzhangzhi/Open-dLLM](https://github.com/pengzhangzhi/Open-dLLM) |
| Prior fine-tunes (context) | CDLM/MDLM continued training for ~2k steps on code SFT corpora shows the checkpoint is a usable starting point |

Frozen **reference** = the same pretrained checkpoint for the entire run (DNA protocol). Optionally ablate Stage-2 reference = Stage-1 policy (protein protocol in the SDPO paper).

### 4.2 Reward model (executable oracle)

For each prompt \(c\) and completion \(x_0\):

\[
r(x_0, c) = \frac{\#\text{ tests passed}}{\#\text{ tests}} \in [0,1]
\]

Implementation requirements:

- Isolated subprocess / container with timeout (e.g. 5–8 s), memory cap, no network  
- Extract code from model output (fence stripping)  
- Cache rewards by `(prompt_id, completion_hash)`  
- Log failures distinctly: syntax error vs runtime vs wrong answer vs timeout  

**Preferred training sources (public, verifiable):**

| Dataset | Role | Why |
|---------|------|-----|
| MBPP (train split) / MBPP+ style | Primary offline preference pool | Short Python, built-in tests |
| Filtered AceCoder / similar verified instruction–code sets | Scale / diversity | Harder prompts with tests |
| Self-generated pool | Iterative labeling | Sample from current policy, score with tests, SDPO on labeled set |

**Held-out eval (never train on these problems):** HumanEval / HumanEval+, MBPP test / MBPP+. Pin versions and seeds.

### 4.3 SDPO training recipe (proposed)

Mirror DNA Stages, scaled to code:

| Stage | Data | β (start) | N (batch / softmax size) | Epochs / steps | Notes |
|-------|------|-----------|---------------------------|----------------|-------|
| 0 Baseline | — | — | — | — | Eval pretrained Open-dCoder |
| 1 Offline SDPO | Existing (prompt, code, reward) pairs | 0.5–1.0 | 4–16 | ~1–2k optimizer steps (smoke → scale) | Prefer LoRA on attn/MLP |
| 2 Iterative label | Generate K completions/prompt on train prompts; keep top / all with rewards | 0.1–0.4 | 8–32 | Short | DNA Stage 2 analog |
| 3 Optional 2nd round | Relabel from Stage 2 policy | smaller β | larger N | Short | Only if Stage 2 helps |

Hyperparameters will be fixed after a Week-1 smoke test (VRAM, steps/s, reward variance). DNA’s exact Table 5 numbers do **not** transfer; we document every deviation (CO-5).

**Parameterization default:** LoRA (r=16–64) on Qwen attention/MLP projections; freeze embeddings/lm_head initially (matches prior Open-dCoder fine-tune practice in CDLM). Full fine-tune is a Stretch if a 24–40 GB GPU is available.

**Loss:** SDPO distribution-matching on masked steps (same as paper / `SDPO_llada` spirit): soft labels from rewards vs implicit reward from policy–reference likelihood gap under random masks. Prefer implementing against Open-dCoder’s masking utilities rather than inventing a new diffusion math.

### 4.4 Evaluation protocol

| Metric | Protocol |
|--------|----------|
| Pass@1 / Pass@10 | Official HumanEval(+), MBPP(+) with Open-dLLM or evalplus-compatible harness |
| Decoding | Fixed: `diffusion_generate` steps (e.g. 16 and 64), temperature, max_new_tokens; report both |
| Seeds | ≥2 sampling seeds for final table; training seed stated |
| Validity | AST parse rate; mean completion length; duplicate rate |
| Efficiency | Wall-clock, steps/s, peak VRAM, # labeled completions |

Comparison table in the report:

- Open-dCoder pretrained (our harness)  
- SDPO Stage 1  
- SDPO Stage 1+2 (if run)  
- Published Open-dCoder numbers (for harness sanity, not as sole baseline)  
- Optional: continued MDLM SFT without SDPO (control for “any fine-tune helps”)

---

## 5. System design (product shape)

```text
Colab / single GPU runtime
  |
  |-- Driver notebook (thin)
  |     |
  |     +-- sdpo_code package
  |           env_check, deps, model_load
  |           data (MBPP / verified sets), sandbox_reward
  |           sdpo_loss, lora_train, iterative_label
  |           evaluate (HumanEval/MBPP), report
  |           tracking (MLflow experiment: sdpo-code), persistence (Drive)
  |
Google Drive
  |-- checkpoints (LoRA adapters), labeled CSVs, metrics, configs, logs
```

Reuse DNA project process: resumable stages, one experiment name (`sdpo-code`), PDF/Markdown comparison report, explicit failure modes (OOM, non-finite loss, sandbox crash).

---

## 6. Compute and feasibility

| Resource | Expected use |
|----------|----------------|
| Free Colab T4 (~15 GB) | Smoke tests, eval, **LoRA-SDPO** with short seq / small N, gradient checkpointing |
| Colab L4 / campus 24–40 GB GPU | Comfortable LoRA; possible small full FT |
| Multi-A100 | Out of scope for v1 |

Rough memory intuition for 0.5B: LoRA + frozen bf16 base fits T4 more readily than full SDPO (policy + ref + Adam). Generation + sandboxed scoring dominate wall-clock for iterative labeling, not the CNN-style Stage 1 of DNA.

**Tentative wall-clock on Colab (refine with Week-1 smoke timings):**

Assumptions: LoRA-SDPO; `diffusion_generate` with ~16 steps, ~128–256 new tokens; bf16; HumanEval = 164 tasks; MBPP-test ≈ 500; sandbox timeout 5–8 s. T4 ≈ free Colab; L4 ≈ faster / more VRAM headroom. Numbers are **order-of-magnitude**, not guarantees — Colab throttling and disconnects dominate.

| Work | Samples / steps | T4 (tentative) | L4 (tentative) | Notes |
|------|-----------------|----------------|----------------|-------|
| Smoke (load + 8 gens + 8 reward calls) | — | 10–20 min | 5–15 min | Install + download dominate first time |
| Baseline Pass@1 (HumanEval + MBPP) | ~664 gens | **1.5–3.5 h** | **1–2.5 h** | ~1.5–4 s/gen on T4 is a working guess |
| Baseline Pass@1 + Pass@10 (both) | ~7.3k gens | **8–20 h** | **5–14 h** | Split across sessions; cache gens |
| Stage 1 LoRA-SDPO | 1–2k steps | **2–6 h** | **1.5–4 h** | N=4–8; checkpoint every 200–500 steps |
| Iterative label (gen + tests) | 5k completions | **3–8 h** | **2–6 h** | Often sandbox/CPU bound, not GPU |
| Iterative label | 10k completions | **6–14 h** | **4–10 h** | Cap size if sessions are short |
| Stage 2 short LoRA | few hundred steps | **0.5–2 h** | **0.3–1.5 h** | After labels exist |
| Final eval Pass@1 only | ~664 gens | **1.5–3.5 h** | **1–2.5 h** | Same as baseline |
| Final Pass@10 (optional) | ~7.3k gens | **8–20 h** | **5–14 h** | Should, not Must |

**End-to-end “Must” path (baseline Pass@1 → Stage 1 → Pass@1 re-eval):** about **5–13 h GPU-ish work on T4**, usually **2–4 Colab sessions** if you budget ~3–4 h/session and Drive resume.

**Should path (+ 5k iterative labels + Stage 2 + re-eval):** add roughly **5–12 h** → total **~10–25 h** wall-clock across a week, not one sitting.

**Session strategy:** treat every stage as resumable; prefer Pass@1 for daily loops; run Pass@10 overnight or on L4 only for the final table.

---

## 7. Delivery plan (3–4 weeks, ~2 h/day or equivalent burst)

| Week | Focus | Exit gate |
|------|-------|-----------|
| **1** | Env, load Open-dCoder, `diffusion_generate` smoke, sandbox reward on MBPP toy, baseline HumanEval/MBPP numbers, VRAM/timing | CO-4 partial; baseline table exists |
| **2** | Implement SDPO loss + LoRA Stage 1 on offline labeled set; finite loss; checkpoint; mid eval | CO-1 Stage 1 running; CO-2 direction visible or explained |
| **3** | Iterative labeling Stage 2; full eval suite; validity metrics; optional β mini-sweep | CO-2/CO-3 measured |
| **4** | Report, fresh-runtime rerun, ablations if time (β, LoRA vs full, with/without iterative labeling) | CO-5; proposal acceptance checklist |

Scheduling rule: **Stage 1 + honest baseline/eval is Must.** Iterative labeling is Should. β sweep and SFT control are Could.

---

## 8. Work breakdown (backlog sketch)

| ID | Item | Priority |
|----|------|----------|
| BL-C01 | Runtime/deps pin (`transformers`, torch, sandbox) | M |
| BL-C02 | Model load + generation wrapper | M |
| BL-C03 | Sandbox reward + cache | M |
| BL-C04 | Offline dataset builder (MBPP train + verified set) | M |
| BL-C05 | Baseline eval harness (HumanEval/MBPP) | M |
| BL-C06 | SDPO loss for masked diffusion (policy vs ref) | M |
| BL-C07 | LoRA train loop + Drive checkpoints | M |
| BL-C08 | Iterative labeling (gen → score → train) | S |
| BL-C09 | β / N mini-ablation | C |
| BL-C10 | SFT-without-SDPO control | C |
| BL-C11 | Comparison report | M |

---

## 9. Risks and mitigations

| ID | Risk | P | I | Mitigation |
|----|------|---|---|------------|
| RC-1 | T4 OOM with policy+ref | H | H | LoRA; `ref_model` via adapter disable; seq length cap; grad checkpoint |
| RC-2 | `trust_remote_code` / API drift | M | H | Pin commit + transformers version; smoke cell |
| RC-3 | Reward hacking (comments, cheats, memorization) | M | H | Held-out HumanEval; syntax/validity monitors; strip non-code; timeout |
| RC-4 | Sandbox unsafe or flaky | M | H | subprocess jail, no net, resource limits; retry policy |
| RC-5 | No Pass@1 lift | M | M | Report as measured; try Stage 2 + β; SFT control to separate method vs data |
| RC-6 | Eval harness mismatch vs published 20.8 | H | M | Always compare to **our** baseline; cite published numbers with caveat |
| RC-7 | Effort overrun | M | H | Stage 1 prioritized; Stage 2 optional |

---

## 10. Ethics and limitations

- Generated code may be incorrect or unsafe; sandbox only.  
- Results are **in silico** execution on public benchmarks, not production software quality.  
- SDPO still depends on the reward definition; unit tests can be incomplete (false positives/negatives).  
- Retain licenses/attribution: Open-dCoder / Open-dLLM, SDPO authors, benchmark licenses (HumanEval, MBPP, EvalPlus).

---

## 11. Alternatives considered

| Option | Decision |
|--------|----------|
| LLaDA-8B / DiffuCoder-7B | Rejected for v1 (compute) |
| Train tiny MDLM from scratch on Python | Rejected as primary (weak capability); optional toy Stretch |
| Autoregressive small coder + DPO | Out of scope (not discrete diffusion / not SDPO transfer) |
| Stay DNA-only (β / cell-line) | Parallel track; does not answer domain-transfer question |

---

## 12. Acceptance checklist

The proposal is accepted as delivered when:

1. Baseline and SDPO (at least Stage 1) metrics exist on the same harness.  
2. HumanEval Pass@1 change is reported with Pass@10, validity, and compute cost.  
3. Every hyperparameter deviation from DNA / paper language setups is listed.  
4. A fresh runtime can reproduce eval from saved adapters with ≤3 manual steps (login, mount, Run all).  
5. Limitations (sandbox, test incompleteness, scale) are stated in the report.

---

## 13. Decision requests for sponsor

| ID | Decision needed | Suggested default |
|----|-----------------|-------------------|
| D-C1 | Approve Open-dCoder-0.5B as the code base model | Yes |
| D-C2 | LoRA-first on Colab T4/L4 vs wait for campus GPU for full FT | LoRA-first |
| D-C3 | Primary success metric = HumanEval Pass@1 | Yes |
| D-C4 | Iterative labeling in scope for v1 | Should (Week 3) |
| D-C5 | MLflow experiment name `sdpo-code` | Yes |

---

## 14. One-page pitch

> We already reproduced SDPO for DNA on Colab TPUs. Next, we take the **smallest serious open masked-diffusion code model (Open-dCoder-0.5B)** and fine-tune it with **SDPO using unit-test rewards**, measuring **HumanEval/MBPP Pass@k**. This tests whether SDPO transfers to a domain with a crisp executable oracle, on collaborative GPU budgets, in 3–4 weeks, with LoRA as the default adaptation method.
