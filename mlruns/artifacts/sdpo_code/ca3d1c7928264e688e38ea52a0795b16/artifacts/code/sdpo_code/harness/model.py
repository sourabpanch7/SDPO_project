"""Load Open-dCoder and generate completions with diffusion_generate."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoTokenizer

from .config import MODEL_ID, GenConfig

_CUSTOM_MODEL_CACHE: dict[str, type] = {}
_CUSTOM_MODULE_CACHE: dict[str, object] = {}


def _patch_transformers_doc_decorator():
    """Open-dCoder's modeling_qwen2 uses @replace_return_docstrings on methods
    that sometimes have None __doc__, which crashes newer transformers."""
    import transformers.utils as utils_mod
    import transformers.utils.doc as doc_mod

    original = doc_mod.replace_return_docstrings

    def safe_replace_return_docstrings(*args, **kwargs):
        decorator = original(*args, **kwargs)

        def wrapper(func):
            if func.__doc__ is None:
                func.__doc__ = "Returns:\n"
            return decorator(func)

        return wrapper

    doc_mod.replace_return_docstrings = safe_replace_return_docstrings
    utils_mod.replace_return_docstrings = safe_replace_return_docstrings


def _load_custom_causal_lm_class(model_id: str = MODEL_ID):
    """Open-dCoder ships modeling_qwen2.py with diffusion_generate, but config.json
    has no auto_map, so AutoModelForCausalLM loads plain Qwen2. Import the hub file.
    """
    if model_id in _CUSTOM_MODEL_CACHE:
        return _CUSTOM_MODEL_CACHE[model_id]

    _patch_transformers_doc_decorator()
    # Ensure weights/config are cached, then load a patched copy of modeling_qwen2.py.
    snapshot_download(model_id)
    src = Path(hf_hub_download(model_id, "modeling_qwen2.py"))
    repo = src.parent
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    # Strip brittle docstring decorators that break on newer transformers.
    # Match the full line (including leading spaces) so `def forward` keeps its indent.
    import re
    patched = repo / "modeling_qwen2_sdpo_patched.py"
    text = src.read_text(encoding="utf-8")
    text = re.sub(
        r"^[ \t]*@replace_return_docstrings\(output_type=CausalLMOutputWithPast, "
        r"config_class=_CONFIG_FOR_DOC\)\n",
        "",
        text,
        flags=re.M,
    )
    # Replace ALL_ATTENTION_FUNCTIONS dispatch (signature drifts across transformers)
    # with local SDPA. Diffusion decoding uses is_causal=False (bidirectional).
    old_attn = '''        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get(self.config._attn_implementation, None)
        if attention_interface is None:
             raise ValueError(f"Attention implementation {self.config._attn_implementation} not found.")

        if self.config._attn_implementation == "sdpa" and output_attentions:
            logger.warning_once("Using SDPA with `output_attentions=True` requires eager attention.")
            attention_interface = ALL_ATTENTION_FUNCTIONS["eager"]


        attn_output, attn_weights = attention_interface(
            query_states,
            key_states,
            value_states,
            attention_mask=attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            is_causal=is_causal,
            **kwargs,
        )
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.config.hidden_size)
        attn_output = self.o_proj(attn_output)'''
    new_attn = '''        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        causal = bool(is_causal and attention_mask is None and query_states.size(-2) > 1)
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=None if causal else attention_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=causal,
            scale=self.scaling,
        )
        attn_weights = None
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)'''
    if old_attn not in text:
        raise RuntimeError("Failed to locate attention block to patch in modeling_qwen2.py")
    text = text.replace(old_attn, new_attn)
    patched.write_text(text, encoding="utf-8")

    name = f"open_dcoder_modeling_{abs(hash(model_id))}"
    spec = importlib.util.spec_from_file_location(name, patched)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    cls = module.Qwen2ForCausalLM
    _CUSTOM_MODEL_CACHE[model_id] = cls
    _CUSTOM_MODULE_CACHE[model_id] = module
    return cls


def load_model(model_id: str = MODEL_ID, device: str | None = None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model_cls = _load_custom_causal_lm_class(model_id)
    load_kwargs = {"attn_implementation": "sdpa"}
    try:
        model = model_cls.from_pretrained(model_id, dtype=dtype, **load_kwargs)
    except TypeError:
        model = model_cls.from_pretrained(model_id, torch_dtype=dtype, **load_kwargs)
    model.config._attn_implementation = "sdpa"
    model = model.to(device)
    model.eval()
    if not hasattr(model, "diffusion_generate"):
        raise AttributeError(
            "Loaded model has no diffusion_generate; custom Open-dCoder code failed to load.")
    # Hub generation_config.json incorrectly sets mask_token_id to EOS (151643).
    # The tokenizer mask token is <M> (151665); without this, samples are garbage.
    if tokenizer.mask_token_id is not None:
        model.generation_config.mask_token_id = int(tokenizer.mask_token_id)
    model._sdpo_model_id = model_id
    _bind_mdm_generation(model, model_id)
    return model, tokenizer, device


def _bind_mdm_generation(model, model_id: str = MODEL_ID):
    """Force MDM mixin methods onto the instance (beat PreTrainedModel MRO)."""
    import types

    if model_id not in _CUSTOM_MODULE_CACHE:
        _load_custom_causal_lm_class(model_id)
    module = _CUSTOM_MODULE_CACHE[model_id]
    mixin = module.MDMGenerationMixin
    model._prepare_generation_config = types.MethodType(
        mixin._prepare_generation_config, model)
    model.diffusion_generate = types.MethodType(mixin.diffusion_generate, model)
    model._sample = types.MethodType(mixin._sample, model)
    model._expand_inputs_for_generation = staticmethod(mixin._expand_inputs_for_generation)
    return model


# HumanEval / MBPP stop strings used by lm-eval code tasks.
_STOPS = ("\nclass ", "\ndef ", "\n#", "\nif ", "\nprint", "\n```")


def _truncate_completion(text: str) -> str:
    cut = len(text)
    for stop in _STOPS:
        index = text.find(stop)
        if index != -1:
            cut = min(cut, index)
    return text[:cut]


@torch.inference_mode()
def generate_completion(model, tokenizer, device: str, prompt: str,
                        gen: GenConfig) -> str:
    """Official Open-dLLM p2 diffusion sampler (not the broken hub generate())."""
    import types

    from .official_generation import MDMGenerationConfig, MDMGenerationMixin

    mixin = MDMGenerationMixin
    model.diffusion_generate = types.MethodType(mixin.diffusion_generate, model)
    model._mdm_prepare_generation_config = types.MethodType(
        mixin._mdm_prepare_generation_config, model)
    model._mdm_sample = types.MethodType(mixin._mdm_sample, model)
    model._expand_inputs_for_generation = mixin._expand_inputs_for_generation

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    mask_id = int(tokenizer.mask_token_id)
    config = MDMGenerationConfig(
        mask_token_id=mask_id,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=gen.max_new_tokens,
        steps=gen.steps,
        temperature=gen.temperature,
        top_p=gen.top_p,
        top_k=gen.top_k,
        alg=gen.alg,
        alg_temp=gen.alg_temp,
        do_sample=True,
        num_return_sequences=1,
        return_dict_in_generate=True,
    )
    outputs = model.diffusion_generate(inputs=input_ids, generation_config=config)
    prompt_len = input_ids.shape[1]
    text = tokenizer.decode(outputs.sequences[0][prompt_len:], skip_special_tokens=True)
    return _truncate_completion(text)


def runtime_summary() -> dict:
    info = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["gpu_total_memory_gb"] = round(props.total_memory / (1024 ** 3), 2)
    return info
