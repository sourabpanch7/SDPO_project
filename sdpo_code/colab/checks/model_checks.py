"""C-005 GPU-free checks on a toy bidirectional model (notebook cell 13).

Extracted from the definition cells of sdpo_code_colab_execution.ipynb; the notebook imports this module.
"""

import math
import types

from ..model import (
    local_p2_generate, local_sdpa_attention, LocalAttentionRegistry, region_logits, top_k_logits,
    top_p_logits,
)
from ..verification import CHECK_NOT_RUN, CheckSkipped, run_check, VERIFICATION_TABLE


try:
    import torch
    import torch.nn as nn

    TORCH_IMPORT_ERROR = None
except ImportError as exc:  # torch ships with Colab; this only triggers on a bare local runtime
    torch = nn = None
    TORCH_IMPORT_ERROR = exc


def _require_torch() -> None:
    if torch is None:
        raise CheckSkipped(CHECK_NOT_RUN, f"torch is not installed: {TORCH_IMPORT_ERROR}")


if torch is not None:

    class ToyAttention(nn.Module):
        def __init__(self, hidden: int, heads: int, kv_heads: int) -> None:
            super().__init__()
            self.heads, self.kv_heads, self.head_dim = heads, kv_heads, hidden // heads
            self.q_proj = nn.Linear(hidden, heads * self.head_dim)
            self.k_proj = nn.Linear(hidden, kv_heads * self.head_dim)
            self.v_proj = nn.Linear(hidden, kv_heads * self.head_dim)
            self.o_proj = nn.Linear(heads * self.head_dim, hidden, bias=False)

        def forward(self, hidden_states, attention_mask, is_causal):
            batch, length, _ = hidden_states.shape
            shape = (batch, length, -1, self.head_dim)
            query = self.q_proj(hidden_states).view(shape).transpose(1, 2)
            key = self.k_proj(hidden_states).view(shape).transpose(1, 2)
            value = self.v_proj(hidden_states).view(shape).transpose(1, 2)
            output, _ = local_sdpa_attention(query, key, value, attention_mask=attention_mask, dropout=0.0, is_causal=is_causal)
            return self.o_proj(output.transpose(1, 2).contiguous().reshape(batch, length, -1))

    class ToyBackbone(nn.Module):
        def __init__(self, vocab: int, hidden: int, heads: int = 4, kv_heads: int = 2, layers: int = 2) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, hidden)
            self.position = nn.Embedding(512, hidden)
            self.layers = nn.ModuleList(ToyAttention(hidden, heads, kv_heads) for _ in range(layers))
            self.norm = nn.LayerNorm(hidden)

        def forward(self, input_ids=None, attention_mask=None, is_causal=True, use_cache=False, return_dict=True):
            positions = torch.arange(input_ids.shape[1], device=input_ids.device)
            hidden = self.embed_tokens(input_ids) + self.position(positions)
            for layer in self.layers:
                hidden = hidden + layer(hidden, attention_mask, is_causal)
            return types.SimpleNamespace(last_hidden_state=self.norm(hidden))

    class ToyLM(nn.Module):
        """Stands in for Qwen2ForCausalLM: .model is the backbone, .lm_head the head, forward gives all logits."""

        def __init__(self, vocab: int = 48, hidden: int = 32) -> None:
            super().__init__()
            self.model = ToyBackbone(vocab, hidden)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

        def forward(self, input_ids=None, attention_mask=None, is_causal=True, **_unused):
            hidden = self.model(input_ids=input_ids, attention_mask=attention_mask, is_causal=is_causal).last_hidden_state
            return types.SimpleNamespace(logits=self.lm_head(hidden).float())

else:  # without torch the toy classes do not exist; every check that needs them reports NOT RUN via _require_torch
    ToyAttention = ToyBackbone = ToyLM = None


TOY_VOCAB, TOY_MASK_ID, TOY_PAD_ID = 48, 47, 0


def _explicit_attention(query, key, value, keep, scale):
    groups = query.shape[1] // key.shape[1]
    key, value = key.repeat_interleave(groups, 1), value.repeat_interleave(groups, 1)
    scores = (query @ key.transpose(-1, -2)) * scale
    scores = scores.masked_fill(~keep, float("-inf"))
    return torch.softmax(scores, -1) @ value


def check_local_attention() -> None:
    _require_torch()
    generator = torch.Generator().manual_seed(0)
    query = torch.randn(2, 6, 5, 8, generator=generator)
    key = torch.randn(2, 2, 5, 8, generator=generator)
    value = torch.randn(2, 2, 5, 8, generator=generator)
    scale = 8 ** -0.5
    padding = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    keep = padding[:, None, None, :].bool().expand(2, 6, 5, 5)
    expected = _explicit_attention(query, key, value, keep, scale)
    output, weights = local_sdpa_attention(query, key, value, attention_mask=padding)
    assert weights is None and output.shape == (2, 6, 5, 8)
    assert torch.allclose(output, expected, atol=1e-5)
    module_style, _ = local_sdpa_attention(object(), query, key, value, padding, dropout=0.0)
    assert torch.allclose(module_style, expected, atol=1e-5)
    additive = torch.zeros(2, 1, 5, 5).masked_fill(~padding[:, None, None, :].bool(), torch.finfo(torch.float32).min)
    assert torch.allclose(local_sdpa_attention(query, key, value, attention_mask=additive)[0], expected, atol=1e-5)
    causal_keep = torch.ones(5, 5, dtype=torch.bool).tril().expand(2, 6, 5, 5) & keep
    causal = local_sdpa_attention(query, key, value, attention_mask=padding, is_causal=True)[0]
    assert torch.allclose(causal, _explicit_attention(query, key, value, causal_keep, scale), atol=1e-5)
    registry = LocalAttentionRegistry()
    assert registry.get("sdpa") is registry["eager"] is local_sdpa_attention and "anything" in registry


def _official_p2_reference(model, prompt_ids, *, mask_id, pad_id, max_new_tokens, steps):
    """Literal transcription of the official greedy (temperature 0) p2 loop: full-sequence logits and sampling."""
    x = torch.cat([prompt_ids, prompt_ids.new_full((prompt_ids.shape[0], max_new_tokens), mask_id)], 1)
    fix_mask = x != mask_id
    for step in range(steps):
        mask_index = x == mask_id
        if not mask_index.any():
            break
        logits = model(input_ids=x, attention_mask=(x != pad_id).long(), is_causal=False).logits
        logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
        probs = torch.softmax(logits.float(), -1)
        x0_full = probs.argmax(-1)
        conf_full = torch.gather(probs, -1, x0_full.unsqueeze(-1)).squeeze(-1)
        full_conf = conf_full.clone()
        full_conf[fix_mask] = float("inf")
        num_positions = (~fix_mask).sum(1)
        num_to_mask = torch.minimum(torch.floor(num_positions.float() * (1 - (step + 1) / steps)).long().clamp(min=0), num_positions)
        sorted_idx = torch.argsort(full_conf, dim=1)
        to_mask = torch.zeros_like(x, dtype=torch.bool)
        for row in range(x.shape[0]):
            to_mask[row, sorted_idx[row, : int(num_to_mask[row])]] = True
        x[to_mask] = mask_id
        keep = mask_index & ~to_mask
        x[keep] = x0_full[keep]
    return x


def check_p2_port() -> None:
    _require_torch()
    torch.manual_seed(0)
    model = ToyLM(TOY_VOCAB).eval()
    prompt = torch.randint(1, TOY_MASK_ID, (3, 7), generator=torch.Generator().manual_seed(1))
    common = dict(mask_id=TOY_MASK_ID, pad_id=TOY_PAD_ID, max_new_tokens=12)
    with torch.no_grad():
        greedy = local_p2_generate(model, prompt.clone(), steps=12, temperature=0.0, top_p=None, top_k=None,
                                   generator=torch.Generator().manual_seed(0), **common)
        reference = _official_p2_reference(model, prompt.clone(), steps=12, **common)
        assert torch.equal(greedy, reference), "greedy p2 port differs from the official loop"
        full = model(input_ids=greedy, attention_mask=(greedy != TOY_PAD_ID).long(), is_causal=False).logits
        shifted = torch.cat([full[:, :1], full[:, :-1]], 1)[:, 7:19]
        assert torch.allclose(region_logits(model, greedy, (greedy != TOY_PAD_ID).long(), 7, 12), shifted, atol=1e-5)
        trace: list = []
        sampled = local_p2_generate(model, prompt.clone(), steps=8, temperature=0.8, top_p=0.95, top_k=20,
                                    generator=torch.Generator().manual_seed(5), trace=trace, **common)
        again = local_p2_generate(model, prompt.clone(), steps=8, temperature=0.8, top_p=0.95, top_k=20,
                                  generator=torch.Generator().manual_seed(5), **common)
    assert torch.equal(sampled, again), "same seed, different samples"
    assert torch.equal(sampled[:, :7], prompt) and not bool((sampled == TOY_MASK_ID).any())
    expected_masked = [3 * math.floor(12 * (1 - (step + 1) / 8)) for step in range(8)]
    assert [entry["masked_after"] for entry in trace] == expected_masked, trace
    logits = torch.tensor([[2.0, 1.0, 0.5, -1.0, -3.0]])
    kept = top_p_logits(logits, 0.7) > torch.finfo(torch.float32).min
    assert kept.tolist() == [[True, True, False, False, False]], kept
    assert (top_k_logits(logits, 2) > torch.finfo(torch.float32).min).sum() == 2


def run_model_checks() -> None:
    """Run the C5 checks."""
    run_check("C5-ATTN", "local SDPA attention patch", "matches explicit attention: GQA, 2-D/4-D masks, both call styles, causal",
              "local_sdpa_attention", "S, B, O, T, E", check_local_attention)
    run_check("C5-P2", "p2 sampler port on a toy model", "greedy run equals the official loop; seeded runs repeat; remask "
              "schedule floor(G(1-(i+1)/steps))", "local_p2_generate", "S, B, O, E", check_p2_port)
    for row in VERIFICATION_TABLE[-2:]:
        print(f"{row['criterion']:<12} {row['status']:<8} {row['check']}" + (f" -> {row['detail']}" if row["detail"] else ""))
