"""SDPO loss for a masked diffusion code model (same KL as the DNA run)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def sdpo_kl(rewards: torch.Tensor, model_nll: torch.Tensor, reference_nll: torch.Tensor,
            beta: float) -> torch.Tensor:
    """KL(softmax(rewards) || softmax(implicit reward)).

    implicit reward = -beta * (NLL_model - NLL_reference).
    """
    implicit = -beta * (model_nll - reference_nll)
    log_target = torch.log_softmax(rewards.float(), dim=0)
    log_model = torch.log_softmax(implicit.float(), dim=0)
    return torch.sum(torch.exp(log_target) * (log_target - log_model))


def mask_completion(input_ids: torch.Tensor, prompt_lens: torch.Tensor,
                    mask_token_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Hide a random fraction of completion tokens. Prompt tokens stay visible."""
    batch, length = input_ids.shape
    device = input_ids.device
    # One diffusion time per sequence, in (0, 1). Higher t => more masks.
    t = torch.rand(batch, device=device).clamp(1e-3, 1 - 1e-3)
    positions = torch.arange(length, device=device).unsqueeze(0)
    completion = positions >= prompt_lens.unsqueeze(1)
    drop = torch.rand(batch, length, device=device) < t.unsqueeze(1)
    masked = completion & drop
    # Keep at least one supervised token so the NLL is defined.
    empty = ~masked.any(dim=1)
    if empty.any():
        for index in empty.nonzero(as_tuple=False).flatten().tolist():
            start = int(prompt_lens[index])
            if start < length:
                masked[index, start] = True
    noisy = input_ids.clone()
    noisy[masked] = mask_token_id
    return noisy, masked


def sequence_nll(model, input_ids: torch.Tensor, noisy_ids: torch.Tensor,
                 masked: torch.Tensor) -> torch.Tensor:
    """Mean negative log-prob of the clean tokens at masked positions.

    Logits are shifted the same way Open-dCoder's sampler shifts them.
    """
    outputs = model(input_ids=noisy_ids, is_causal=False)
    logits = outputs.logits
    logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_log_prob = log_probs.gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)
    denom = masked.sum(dim=1).clamp(min=1).float()
    return -(token_log_prob * masked).sum(dim=1) / denom


def sdpo_loss_on_batch(model, input_ids: torch.Tensor, prompt_lens: torch.Tensor,
                       rewards: torch.Tensor, mask_token_id: int, beta: float) -> torch.Tensor:
    """One SDPO step. The frozen reference is the same model with LoRA off."""
    noisy, masked = mask_completion(input_ids, prompt_lens, mask_token_id)
    model_nll = sequence_nll(model, input_ids, noisy, masked)
    with torch.no_grad():
        with model.disable_adapter():
            reference_nll = sequence_nll(model, input_ids, noisy, masked)
    return sdpo_kl(rewards, model_nll, reference_nll, beta)
