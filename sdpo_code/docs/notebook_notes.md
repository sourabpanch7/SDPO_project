# sdpo_code_colab_execution.ipynb (code-SDPO track)

> Since the split into modules the notebook's definitions live in `sdpo_code/colab/`, and the experiment of decision D-C2 is `sdpo_code` (it was `SDPO-code`). See `sdpo_code/README.md`.

Added 2026-11-30. A companion to `sdpo_dna_colab_execution.ipynb` that uses the same layout (configuration authority, GPU-free checks, a verification table, live stage cells and a final report). It fine-tunes `fredzzp/open-dcoder-0.5B` with SDPO and logs results to MLflow.

## Decisions
- **D-C1, training prompts:** the MBPP `full` train split (374 problems, ids 601–974). Each item becomes a HumanEval-style stub: the reference solution's imports and signature, then the task text and the first assert in an r-docstring. The reward is the fraction of the item's asserts that pass. The ids and exact texts are checked to be disjoint from the MBPP test splits.
- **D-C2, tracking:** experiment `SDPO-code` in `sqlite:///<BASE_PATH>/mlruns/mlflow.db`, with artifacts in `mlruns/artifacts/SDPO-code`. On Drive, the database is worked on as a local copy in `/content/sdpo_code_mlflow/` and copied back after each run. Runs are deduplicated by a `content_sha256` tag computed from input file hashes; set `tracking.relog` to force a new run.
- **D-C3, grading:** the fixed grader runs `prompt + completion + test + check()` in a `python -I` subprocess with an 8 s timeout. The legacy grader (`prompt + completion.lstrip()`, `ast.parse` for syntax) reproduces all 164 stage-1 labels. Every eval row stores both `status` and `status_legacy`.
- **Default BASE_PATH:** `/content/drive/MyDrive/sdpo_code_runs`. The `rescore` stage finds old sample files under `runs/`.

## Model and sampler facts (Hub files and the Open-dLLM repo)
- The Hub modeling file calls `attention_interface(q, k, v, attention_mask=, dropout=, is_causal=)` with no module argument and transposes the output itself. That is why stock transformers SDPA breaks it (confirmed with a local mock: `TypeError: missing 'value'`). The notebook swaps the module's `ALL_ATTENTION_FUNCTIONS` for `local_sdpa_attention`.
- Generation is bidirectional (`is_causal=False`) and uses a Dream-style one-position logit shift. The attention mask is `x != pad`, where pad = EOS 151643. The mask token is `<M>` = 151665.
- `p2` sampling, as in `run_eval.sh`: 128 steps, 128 tokens, T 0.8, top_p 0.95, top_k 200. After step i, keep floor(G·(1−(i+1)/steps)) positions masked, choosing the lowest-confidence generated positions. The notebook has its own port of this loop, checked against a literal transcription of the official loop under greedy decoding.

## SDPO as implemented
- One t ~ U(t_min=0.1, 1) per group, with independent Bernoulli(t) masks over completion tokens.
- r̃ = β·(log p_θ − log p_ref)/t, where the reference is the same network with the adapter disabled.
- Loss = KL(softmax(λr) ‖ softmax(r̃)), the paper's Eq. 9–10 minus a constant.
- Defaults: β 0.5, lr 1e-4, LoRA r16/α32 on q/k/v/o (as in stage 1), group_size 4, groups_per_step 4, 3 epochs. Groups with uniform rewards are skipped.
- dtype `auto`: fp16 is used only when it gives finite log-probs within a 0.05-nat gap of fp32 on a denoising probe. LoRA weights stay fp32 and training uses a GradScaler.

## State
- Offline checks C1–C7 all pass in a CPU sandbox.
- The rescore stage on the uploaded files gives stage-1 24.39% (fixed) vs 20.12% (harness), with legacy labels reproduced at agreement 1.0.
- An end-to-end toy run passed: stages B → O → T (interrupted, then resumed from its checkpoint) → E → report, and a second pass logged no duplicate MLflow runs.
- A loader test with a Hub-convention mock snapshot and the real tokenizer passed.
- Not yet run against the real weights, because Hugging Face is blocked in the sandbox. The live S-checks (bidirectional, shift accuracy > 0.3 and > unshifted + 0.15, backbone = full forward, fresh LoRA is a no-op) guard that path and stop sampling if wiring is wrong.