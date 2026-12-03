"""Live wiring probes of stage S: bidirectional attention, the one-position logit shift, the forward-path gap (definitions of notebook cell 27).

Extracted from the definition cells of sdpo_code_colab_execution.ipynb; the notebook imports this module.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from .config import derive_seed
from .model import backbone_hidden, LoadedModel, model_core, region_logits


PROBE_PROBLEMS = 8
PROBE_MASK_RATE = 0.15


def probe_inputs(lm: LoadedModel, problems: Sequence[Mapping[str, Any]]) -> list[tuple[Any, Any, Any, int]]:
    """(x0, x_t, masked, prompt_len) on canonical HumanEval solutions with a fixed 15% mask of the solution."""
    import torch

    inputs = []
    for index, problem in enumerate(problems[:PROBE_PROBLEMS]):
        prompt = lm.tokenizer(problem["prompt"], add_special_tokens=False).input_ids
        solution = lm.tokenizer(problem["canonical_solution"], add_special_tokens=False).input_ids
        x0 = torch.tensor([prompt + solution], device=lm.device)
        generator = torch.Generator().manual_seed(derive_seed(0, "probe", index))
        masked = torch.rand((1, len(solution)), generator=generator) < PROBE_MASK_RATE
        masked[0, 0] = True
        masked = masked.to(lm.device)
        x_t = x0.clone()
        x_t[:, len(prompt):][masked] = lm.mask_id
        inputs.append((x0, x_t, masked, len(prompt)))
    return inputs


def denoise_probe(lm: LoadedModel, inputs: Sequence[tuple[Any, Any, Any, int]]) -> dict[str, Any]:
    """Accuracy of shifted vs unshifted predictions at masked positions, and the shifted per-token log-probs."""
    import torch

    _backbone, head = model_core(lm.model)
    correct_shift = correct_plain = total = 0
    token_logprobs = []
    with torch.no_grad():
        for x0, x_t, masked, prompt_len in inputs:
            hidden = backbone_hidden(lm.model, x_t, (x_t != lm.pad_id).long())
            length = masked.shape[1]
            targets = x0[:, prompt_len:][masked]
            shifted = head(hidden[:, prompt_len - 1 : prompt_len - 1 + length][masked]).float()
            plain = head(hidden[:, prompt_len : prompt_len + length][masked]).float()
            correct_shift += int((shifted.argmax(-1) == targets).sum())
            correct_plain += int((plain.argmax(-1) == targets).sum())
            total += int(targets.numel())
            token_logprobs.append(torch.log_softmax(shifted, -1).gather(-1, targets[:, None]).squeeze(-1).cpu())
    values = torch.cat(token_logprobs)
    return {"shift_accuracy": correct_shift / total, "unshifted_accuracy": correct_plain / total, "masked_tokens": total,
            "mean_logprob": float(values.mean()), "finite": bool(torch.isfinite(values).all()), "_values": values}


def bidirectional_probe(lm: LoadedModel, problem: Mapping[str, Any]) -> float:
    """Max change of the first hidden state when only the last token changes. 0 would mean causal attention."""
    import torch

    ids = torch.tensor([lm.tokenizer(problem["prompt"], add_special_tokens=False).input_ids], device=lm.device)
    edited = ids.clone()
    edited[0, -1] = (int(ids[0, -1]) + 7) % 1000 + 200
    with torch.no_grad():
        first = backbone_hidden(lm.model, ids, torch.ones_like(ids))
        second = backbone_hidden(lm.model, edited, torch.ones_like(ids))
    return float((first[0, : ids.shape[1] - 1] - second[0, : ids.shape[1] - 1]).abs().max())


def forward_path_gap(lm: LoadedModel, x: Any, prompt_len: int) -> float:
    """Max |full forward (shifted) - backbone+head region| on one input, in float32."""
    import torch

    attention_mask = (x != lm.pad_id).long()
    with torch.no_grad():
        full = lm.model(input_ids=x, attention_mask=attention_mask, is_causal=False, use_cache=False, return_dict=True).logits
        shifted = torch.cat([full[:, :1], full[:, :-1]], dim=1)[:, prompt_len:]
        region = region_logits(lm.model, x, attention_mask, prompt_len, x.shape[1] - prompt_len)
    return float((shifted.float() - region).abs().max())
