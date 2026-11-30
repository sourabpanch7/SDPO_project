# Open-dCoder baseline notes (Colab T4)

**Date:** 2026-11-26  
**Runtime:** Tesla T4, 14.56 GB, torch 2.14.1+cu130, transformers 4.51.3  
**Model:** `fredzzp/open-dcoder-0.5B`

## Measured wall-clock (our harness)

| Benchmark | Problems | Wall time | Mean gen s |
|-----------|----------|-----------|------------|
| HumanEval Pass@1 | 164 | 879.5 s (~14.7 min) | 5.3 |
| MBPP Pass@1 | 257 | 1071.9 s (~17.9 min) | 4.2 |
| **Total** | | **~33 min** | |

## HumanEval with official Open-dLLM sampler (`alg=p2`, 128 steps, T=0.8, top_p=0.95, top_k=200)

| Benchmark | Ours | Published README | Independent `run_eval.sh` reproductions |
|-----------|------|------------------|------------------------------------------|
| HumanEval Pass@1 | **16.46%** (27/164) | 20.8% | ~16.6–17.6% |
| Wall time | 4397 s (~73 min) | | mean 26.8 s/gen |

Statuses: 27 pass, 89 fail, 48 syntax.

The README 20.8 used extra sampling-hyperparameter search (authors, GitHub issue #17). The public `run_eval.sh` recipe itself lands near 17%. This run uses that recipe on our T4 harness.

## Earlier broken harness (do not cite)

| Benchmark | Ours | Published (Open-dLLM README) |
|-----------|------|------------------------------|
| HumanEval | **0.0%** (0/164; 142 syntax, 21 fail, 1 timeout) | 20.8% |
| MBPP | **0.0%** (0/257; 226 syntax, 31 fail) | 16.7% |

## Why the gap (action items before trusting metrics)

1. Hub `config.json` has **no `auto_map`**, so stock `AutoModelForCausalLM` drops `diffusion_generate`.
2. Hub `generation_config.json` sets `mask_token_id=151643` (EOS); real mask is tokenizer `<M>` = **151665** (we patch this).
3. Custom `modeling_qwen2.py` does not match transformers 4.51 attention APIs; we patch attention to local SDPA. That likely **hurts sample quality** vs the authors’ stack.
4. Next: run baseline via **Open-dLLM official eval suite** (or pin their exact transformers + modeling) until HumanEval is in the ballpark of ~20% before SDPO.

Artifacts: `runs/baseline/*_metrics.json`, `*_samples.jsonl`, `baseline_summary.json` (also on Drive `MyDrive/sdpo_code_runs`).
