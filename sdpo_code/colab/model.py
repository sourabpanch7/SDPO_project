"""C-005 model loading, the local SDPA attention patch and the `p2` sampler port (notebook cell 12).

Extracted from the definition cells of sdpo_code_colab_execution.ipynb; the notebook imports this module.
"""

import contextlib
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import ModelConfig, SamplerConfig
from .grading import truncate_at_stop


MODELING_CLASS_REFERENCE = "modeling_qwen2.Qwen2ForCausalLM"
SNAPSHOT_PATTERNS = ["*.json", "*.py", "*.safetensors", "*.txt"]  # skips the demo video in the repo
EXPECTED_MASK_TOKEN_ID = 151665


def local_sdpa_attention(*args: Any, attention_mask: Any = None, dropout: float = 0.0, is_causal: bool = False,
                         scaling: float | None = None, **_unused: Any) -> tuple[Any, None]:
    """Attention for the Open-dCoder modeling file.

    Accepts f(query, key, value, ...) as the Hub file calls it and f(module, query, key, value, ...) as transformers
    does. Returns the SDPA layout [batch, heads, query_len, head_dim]; the caller transposes.
    """
    import torch
    import torch.nn.functional as F

    tensors = [arg for arg in args if torch.is_tensor(arg)]
    if len(tensors) < 3:
        raise TypeError("local_sdpa_attention needs query, key and value tensors")
    query, key, value = tensors[:3]
    if attention_mask is None and len(tensors) > 3:
        attention_mask = tensors[3]
    if query.shape[1] % key.shape[1]:
        raise ValueError(f"{query.shape[1]} query heads do not divide into {key.shape[1]} key/value heads")
    groups = query.shape[1] // key.shape[1]
    if groups > 1:
        key = key.repeat_interleave(groups, dim=1)  # same order as transformers repeat_kv
        value = value.repeat_interleave(groups, dim=1)
    query_len, key_len = query.shape[-2], key.shape[-2]
    mask = None
    if attention_mask is not None:
        if attention_mask.dim() == 2:  # [batch, key_len], 1 = attend
            mask = attention_mask[:, None, None, :key_len].to(torch.bool)
        elif attention_mask.dim() == 4:
            mask = attention_mask[:, :, :, :key_len]
            if mask.dtype != torch.bool:
                mask = mask.to(query.dtype)
        else:
            raise ValueError(f"attention_mask must be 2-D or 4-D, got {attention_mask.dim()}-D")
    if is_causal:
        causal = torch.ones(query_len, key_len, dtype=torch.bool, device=query.device).tril(key_len - query_len)
        if mask is None:
            mask = causal
        elif mask.dtype == torch.bool:
            mask = mask & causal
        else:
            mask = mask.masked_fill(~causal, torch.finfo(mask.dtype).min)
    output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, dropout_p=dropout, scale=scaling)
    return output, None


class LocalAttentionRegistry(dict):
    """Stands in for ALL_ATTENTION_FUNCTIONS in the custom modeling module: every name maps to local SDPA."""

    def get(self, key: Any, default: Any = None) -> Any:
        return local_sdpa_attention

    def __getitem__(self, key: Any) -> Any:
        return local_sdpa_attention

    def __contains__(self, key: Any) -> bool:
        return True


@dataclass
class LoadedModel:
    model: Any
    tokenizer: Any
    device: str
    mask_id: int
    pad_id: int
    eos_id: int
    dtype_name: str
    snapshot_dir: str
    commit: str
    modeling_module: str
    notes: dict[str, Any] = field(default_factory=dict)


def load_open_dcoder(model_config: ModelConfig, device: str) -> LoadedModel:
    """Download the Hub snapshot (code, config, weights, tokenizer; not the demo video) and load it."""
    from huggingface_hub import snapshot_download

    snapshot_dir = snapshot_download(model_config.model_id, revision=model_config.revision, allow_patterns=SNAPSHOT_PATTERNS)
    return load_from_snapshot(snapshot_dir, model_config, device)


def load_from_snapshot(snapshot_dir: str | Path, model_config: ModelConfig, device: str) -> LoadedModel:
    """Load in fp32 with the attention patch applied. The dtype is decided later (S-DTYPE)."""
    import torch
    from transformers import AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    snapshot_dir = str(snapshot_dir)
    model_class = get_class_from_dynamic_module(MODELING_CLASS_REFERENCE, snapshot_dir)
    module = sys.modules[model_class.__module__]
    if not hasattr(module, "ALL_ATTENTION_FUNCTIONS"):
        raise RuntimeError(f"{model_class.__module__} has no ALL_ATTENTION_FUNCTIONS; the modeling file changed")
    module.ALL_ATTENTION_FUNCTIONS = LocalAttentionRegistry()
    tokenizer = AutoTokenizer.from_pretrained(snapshot_dir)
    model = model_class.from_pretrained(snapshot_dir, torch_dtype=torch.float32, attn_implementation="sdpa")
    model.config.use_cache = False
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    mask_id = tokenizer.convert_tokens_to_ids(model_config.mask_token)
    if mask_id != tokenizer.mask_token_id or mask_id != EXPECTED_MASK_TOKEN_ID:
        raise RuntimeError(f"mask token {model_config.mask_token!r} is id {mask_id}, tokenizer.mask_token_id is "
                           f"{tokenizer.mask_token_id}, expected {EXPECTED_MASK_TOKEN_ID}")
    if tokenizer.pad_token_id is None:
        raise RuntimeError("the tokenizer has no pad token; the sampler's attention mask needs one")
    return LoadedModel(model=model, tokenizer=tokenizer, device=device, mask_id=mask_id, pad_id=tokenizer.pad_token_id,
                       eos_id=tokenizer.eos_token_id, dtype_name="fp32", snapshot_dir=snapshot_dir,
                       commit=Path(snapshot_dir).name, modeling_module=model_class.__module__)


def model_core(model: Any) -> tuple[Any, Any]:
    """(backbone, lm_head) of the causal-LM wrapper, looking through a PEFT wrapper."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model, base.lm_head


def adapter_context(model: Any, enabled: bool):
    """Adapter on (policy) or off (reference/baseline). A model without an adapter is always the base model."""
    if not enabled and hasattr(model, "disable_adapter"):
        return model.disable_adapter()
    return contextlib.nullcontext()


def backbone_hidden(model: Any, input_ids: Any, attention_mask: Any) -> Any:
    backbone, _head = model_core(model)
    output = backbone(input_ids=input_ids, attention_mask=attention_mask, is_causal=False, use_cache=False, return_dict=True)
    return output.last_hidden_state if hasattr(output, "last_hidden_state") else output[0]


def region_logits(model: Any, input_ids: Any, attention_mask: Any, start: int, length: int) -> Any:
    """float32 logits for tokens start .. start+length-1, each predicted from the hidden state one position earlier."""
    if start < 1:
        raise ValueError("the shifted logits need at least one prompt token")
    _backbone, head = model_core(model)
    hidden = backbone_hidden(model, input_ids, attention_mask)
    return head(hidden[:, start - 1 : start - 1 + length]).float()


def top_p_logits(logits: Any, top_p: float) -> Any:
    import torch

    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
    remove = cumulative > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, sorted_indices, remove)
    return logits.masked_fill(mask, torch.finfo(logits.dtype).min)


def top_k_logits(logits: Any, top_k: int | None) -> Any:
    import torch

    if not top_k:
        return logits
    top_k = min(top_k, logits.size(-1))
    threshold = torch.topk(logits, top_k)[0][..., -1, None]
    return logits.masked_fill(logits < threshold, torch.finfo(logits.dtype).min)


def sample_tokens(logits: Any, temperature: float, top_p: float | None, top_k: int | None, generator: Any) -> tuple[Any, Any]:
    """Official sample_tokens for alg='p2': confidence is the probability of the sampled token."""
    import torch

    if temperature > 0:
        logits = logits / temperature
    if top_p is not None and top_p < 1:
        logits = top_p_logits(logits, top_p)
    if top_k is not None:
        logits = top_k_logits(logits, top_k)
    probs = torch.softmax(logits.float(), dim=-1)
    if temperature > 0:
        flat = probs.reshape(-1, probs.shape[-1])
        tokens = torch.multinomial(flat, 1, generator=generator).view(probs.shape[:-1])
    else:
        tokens = probs.argmax(dim=-1)
    confidence = torch.gather(probs, -1, tokens.unsqueeze(-1)).squeeze(-1)
    return confidence, tokens


def local_p2_generate(model: Any, prompt_ids: Any, *, mask_id: int, pad_id: int | None, max_new_tokens: int, steps: int,
                      temperature: float, top_p: float | None, top_k: int | None, generator: Any,
                      trace: list | None = None) -> Any:
    """Port of Open-dLLM `_mdm_sample` with alg='p2' for a batch of equal-length prompts."""
    import torch

    batch, prompt_len = prompt_ids.shape
    if bool((prompt_ids == mask_id).any()):
        raise ValueError("the prompt contains the mask token")
    x = torch.cat([prompt_ids, prompt_ids.new_full((batch, max_new_tokens), mask_id)], dim=1)
    fix_mask = x != mask_id
    num_positions = (~fix_mask).sum(dim=1)
    rows = torch.arange(batch, device=x.device)
    for step in range(steps):
        mask_index = x == mask_id
        if not bool(mask_index.any()):
            break
        attention_mask = (x != pad_id).long() if pad_id is not None else None
        logits = region_logits(model, x, attention_mask, prompt_len, max_new_tokens)
        confidence, tokens = sample_tokens(logits, temperature, top_p, top_k, generator)
        full_conf = torch.full(x.shape, float("inf"), device=x.device, dtype=confidence.dtype)
        full_conf[:, prompt_len:] = confidence
        full_conf = torch.where(torch.isfinite(full_conf), full_conf, torch.full_like(full_conf, float("inf")))
        x0_full = x.clone()
        x0_full[:, prompt_len:] = tokens
        kappa = (step + 1) / steps
        num_to_mask = torch.floor(num_positions.float() * (1.0 - kappa)).long().clamp(min=0)
        num_to_mask = torch.minimum(num_to_mask, num_positions)
        sorted_idx = torch.argsort(full_conf, dim=1, descending=False)
        to_mask = torch.zeros_like(x, dtype=torch.bool)
        max_k = int(num_to_mask.max())
        if max_k > 0:
            top_idx = sorted_idx[:, :max_k]
            row_mask = torch.arange(max_k, device=x.device).unsqueeze(0) < num_to_mask.unsqueeze(1)
            to_mask[rows.unsqueeze(1).expand(-1, max_k)[row_mask], top_idx[row_mask]] = True
        x[to_mask] = mask_id
        keep = mask_index & ~to_mask
        x[keep] = x0_full[keep]
        if trace is not None:
            trace.append({"step": step, "masked_after": int((x == mask_id).sum()), "remasked": int(to_mask.sum())})
    return x


def generate_completions(lm: LoadedModel, prompt: str, n: int, sampler: SamplerConfig, *, seed: int,
                         use_adapter: bool, steps: int | None = None) -> dict[str, Any]:
    """n samples for one prompt. Returns token ids of the generated region, decoded completions, and timing."""
    import torch

    encoded = lm.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    prompt_ids = encoded.to(lm.device).repeat(n, 1)
    generator = torch.Generator(device=lm.device).manual_seed(seed)
    started = time.perf_counter()
    lm.model.eval()
    with torch.no_grad(), adapter_context(lm.model, use_adapter):
        sequences = local_p2_generate(
            lm.model, prompt_ids, mask_id=lm.mask_id, pad_id=lm.pad_id, max_new_tokens=sampler.max_new_tokens,
            steps=steps or sampler.steps, temperature=sampler.temperature, top_p=sampler.top_p, top_k=sampler.top_k,
            generator=generator,
        )
    if lm.device.startswith("cuda"):
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    generated = sequences[:, encoded.shape[1]:].cpu()
    if bool((generated == lm.mask_id).any()):
        raise RuntimeError("generation finished with mask tokens left")
    raw = [lm.tokenizer.decode(row, skip_special_tokens=True) for row in generated]
    return {
        "prompt_ids": encoded[0].tolist(),
        "completion_ids": generated.tolist(),
        "raw_texts": raw,
        "completions": [truncate_at_stop(text) for text in raw],
        "seconds": seconds,
    }
