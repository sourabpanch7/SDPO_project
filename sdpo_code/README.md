# SDPO for Open-dCoder (code generation)

Baseline + (planned) LoRA-SDPO on [`fredzzp/open-dcoder-0.5B`](https://huggingface.co/fredzzp/open-dcoder-0.5B).

Proposal: [`docs/brds/sdpo-open-dcoder-code-proposal.md`](../docs/brds/sdpo-open-dcoder-code-proposal.md)

## Colab GPU from your laptop

```bash
cd sdpo_code
python scripts/colab_run.py up                 # T4 + Drive + deps
python scripts/colab_run.py quick              # 8 problems / benchmark smoke
python scripts/colab_run.py baseline           # full HumanEval + MBPP Pass@1
python scripts/colab_run.py download
python scripts/colab_run.py down
```

Results land in Drive at `MyDrive/sdpo_code_runs/runs/baseline/`.
