"""Lazy Gemma 3 and Gemma Scope 2 loading plus activation extraction."""
from __future__ import annotations

import os
from dataclasses import dataclass
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "google/gemma-3-1b-it"
SAE_RELEASE = "gemma-scope-2-1b-it-resid_post"
DEFAULT_SAE_ID = "layer_12_width_16k_l0_small"

@dataclass(frozen=True)
class RuntimePolicy:
    device: str; dtype: torch.dtype

def runtime_policy() -> RuntimePolicy:
    if torch.cuda.is_available(): return RuntimePolicy("cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    if torch.backends.mps.is_available(): return RuntimePolicy("mps", torch.float16)
    return RuntimePolicy("cpu", torch.float32)

def auth_token(fallback: str = "") -> str | None:
    return os.environ.get("HF_TOKEN", "").strip() or fallback.strip() or None

def load_model(token: str | None = None, quantized: bool = False):
    policy = runtime_policy()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=token)
    kwargs = {"token": token, "torch_dtype": policy.dtype, "low_cpu_mem_usage": True}
    if quantized:
        if policy.device != "cuda": raise ValueError("Optional 8-bit quantisation requires CUDA")
        kwargs.update(load_in_8bit=True, device_map="auto")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kwargs)
    if not quantized: model.to(policy.device)
    model.eval(); return tokenizer, model, policy

def layers(model):
    for path in (("model", "language_model", "layers"), ("model", "layers")):
        obj = model
        try:
            for name in path: obj = getattr(obj, name)
            return obj
        except AttributeError: pass
    raise RuntimeError("Could not locate decoder layers dynamically")

def validate_and_load_sae(sae_id: str = DEFAULT_SAE_ID, device: str = "cpu"):
    from sae_lens import SAE
    try:
        sae = SAE.from_pretrained(release=SAE_RELEASE, sae_id=sae_id, device=device)
    except Exception as exc:
        raise RuntimeError(f"Real Gemma Scope 2 SAE unavailable ({SAE_RELEASE}/{sae_id}): {exc}") from exc
    return sae
