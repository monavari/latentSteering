"""Interactive activation steering for Gemma 2 with Streamlit."""

from __future__ import annotations

import os
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_IDS = {"Gemma 2 2B": "google/gemma-2-2b-it", "Gemma 2 9B": "google/gemma-2-9b-it"}
DEFAULT_LAYERS = {"Gemma 2 2B": (12, 20), "Gemma 2 9B": (23, 31)}


def local_hf_token() -> str:
    token = os.getenv("HF_TOKEN", "").strip()
    if token:
        return token
    try:
        with open(os.path.join(os.path.dirname(__file__), ".token"), encoding="utf-8") as token_file:
            return token_file.read().strip()
    except OSError:
        return ""


def device_and_dtype() -> tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.bfloat16
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16
    return torch.device("cpu"), torch.bfloat16


@st.cache_resource(show_spinner="Loading Gemma model...")
def load_model(model_id: str, token: str, load_in_4bit: bool):
    device, dtype = device_and_dtype()
    kwargs = {"token": token or None, "low_cpu_mem_usage": True, "dtype": dtype}
    if load_in_4bit and device.type == "cuda":
        kwargs.update(load_in_4bit=True, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token or None)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if not (load_in_4bit and device.type == "cuda"):
        model.to(device)
    model.eval()
    return tokenizer, model


def layer_module(model: torch.nn.Module, layer: int) -> torch.nn.Module:
    try:
        return model.model.layers[layer]
    except AttributeError as exc:
        raise RuntimeError("The model does not expose the expected model.layers structure.") from exc


def output_hidden(output):
    return output[0] if isinstance(output, tuple) else output


@dataclass
class Diagnostics:
    cosine: float = 1.0
    norm_change: float = 0.0
    profile: dict[str, list[float]] | None = None


class MockSAE:
    def __init__(self, hidden_size: int, device: torch.device, dtype: torch.dtype):
        self.hidden_size = hidden_size
        self.device = device
        self.dtype = dtype

    def edit(self, hidden: torch.Tensor, alpha: float) -> torch.Tensor:
        direction = F.normalize(hidden.mean(dim=1, keepdim=True), dim=-1)
        z = F.relu(hidden - hidden.mean(dim=-1, keepdim=True))
        return hidden + alpha * direction * z.mean(dim=-1, keepdim=True)


class JumpReluSAE:
    def __init__(self, params: dict[str, np.ndarray], device: torch.device, dtype: torch.dtype):
        self.encoder = torch.as_tensor(params["W_enc"], device=device, dtype=dtype)
        self.decoder = torch.as_tensor(params["W_dec"], device=device, dtype=dtype)
        self.b_dec = torch.as_tensor(params.get("b_dec", 0), device=device, dtype=dtype)
        self.threshold = torch.as_tensor(params.get("threshold", params.get("thresholds", 0)), device=device, dtype=dtype)

    def edit(self, hidden: torch.Tensor, alpha: float, top_fraction: float = 0.01) -> torch.Tensor:
        pre = (hidden - self.b_dec) @ self.encoder
        z = torch.where(pre > self.threshold, pre, torch.zeros_like(pre))
        count = max(1, int(z.shape[-1] * top_fraction))
        values = z.abs().topk(min(count, z.shape[-1]), dim=-1).values[..., -1:]
        selected = torch.where(z.abs() >= values, z, torch.zeros_like(z))
        return hidden + alpha * (selected @ self.decoder + self.b_dec - hidden)


@st.cache_resource(show_spinner=False)
def load_gemmascope(model_name: str, layer: int, token: str):
    repo = "google/gemma-scope-2b-pt-res" if model_name == "Gemma 2 2B" else "google/gemma-scope-9b-pt-res"
    try:
        files = HfApi().list_repo_files(repo, token=token or None)
        candidates = [f for f in files if f"layer_{layer}" in f and f.endswith((".npz", ".safetensors"))]
        if not candidates:
            return None
        path = hf_hub_download(repo, filename=next((f for f in candidates if "width_131k" in f or "width_128k" in f), candidates[0]), token=token or None)
        if path.endswith(".npz"):
            raw = np.load(path)
            keys = {"W_enc": "W_enc", "W_dec": "W_dec", "b_dec": "b_dec", "threshold": "threshold"}
            return JumpReluSAE({key: raw[source] for key, source in keys.items() if source in raw}, *device_and_dtype())
        raw = load_file(path)
        aliases = {"W_enc": ("W_enc", "encoder", "encoder.weight"), "W_dec": ("W_dec", "decoder", "decoder.weight"), "b_dec": ("b_dec", "b_dec.bias"), "threshold": ("threshold", "thresholds")}
        params = {name: next((raw[key] for key in names if key in raw), None) for name, names in aliases.items()}
        if params["W_enc"] is not None and params["W_dec"] is not None:
            return JumpReluSAE({key: value for key, value in params.items() if value is not None}, *device_and_dtype())
    except Exception:
        return None
    return None


@contextmanager
def steering_hook(model, layer: int, transform, diagnostics: Diagnostics) -> Iterator[None]:
    def hook(_module, _inputs, output):
        hidden = output_hidden(output)
        edited = transform(hidden)
        diagnostics.cosine = F.cosine_similarity(hidden.float(), edited.float(), dim=-1).mean().item()
        diagnostics.norm_change = (edited.float().norm(dim=-1) - hidden.float().norm(dim=-1)).abs().mean().item()
        if diagnostics.profile is None and hidden.shape[1] > 1:
            diagnostics.profile = {"before": hidden.float().norm(dim=-1)[0].detach().cpu().tolist(), "after": edited.float().norm(dim=-1)[0].detach().cpu().tolist(), "edit": (edited.float() - hidden.float()).norm(dim=-1)[0].detach().cpu().tolist()}
        return (edited, *output[1:]) if isinstance(output, tuple) else edited

    handle = layer_module(model, layer).register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def generate(model, tokenizer, prompt: str, layer: int, transform=None) -> tuple[str, Diagnostics]:
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    diagnostics = Diagnostics()
    context = steering_hook(model, layer, transform, diagnostics) if transform else nullcontext()
    with context, torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=160, do_sample=True, temperature=0.7, top_p=0.9)
    return tokenizer.decode(output[0][inputs.input_ids.shape[-1] :], skip_special_tokens=True), diagnostics


def concept_delta(model, tokenizer, concept: str, layer: int) -> torch.Tensor:
    device = next(model.parameters()).device
    captured: list[torch.Tensor] = []

    def capture(_module, _inputs, output):
        captured.append(output_hidden(output)[:, -1].detach())

    handle = layer_module(model, layer).register_forward_hook(capture)
    try:
        with torch.inference_mode():
            for text in (f"Answer in the desired style or concept: {concept}.", f"Answer in the opposite of this concept: {concept}."):
                model(**tokenizer(text, return_tensors="pt").to(device))
    finally:
        handle.remove()
    return F.normalize(captured[0] - captured[1], dim=-1)


st.set_page_config(page_title="Gemma Activation Steering", page_icon=">", layout="wide")
st.markdown("""
<style>
.hero { padding: 1.2rem 1.4rem 1.1rem; border: 1px solid #d7d2c8; border-radius: 8px; background: linear-gradient(120deg, #f7f1e7 0%, #eef4f1 100%); margin-bottom: 1rem; }
.hero-kicker { color: #126b62; font-size: .76rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; }
.hero-title { color: #172b2a; font-family: Georgia, serif; font-size: 2.15rem; line-height: 1.05; margin: .25rem 0 .35rem; }
.hero-copy { color: #53605d; margin: 0; }
.flow { display: flex; align-items: center; gap: .55rem; margin: .5rem 0 1rem; color: #53605d; font-size: .88rem; }
.flow-node { padding: .55rem .7rem; border: 1px solid #d7d2c8; border-radius: 6px; background: #fffdf8; }
.flow-node.active { border-color: #e07a5f; color: #9c442e; background: #fff3ed; }
.flow-arrow { color: #126b62; font-size: 1.1rem; }
</style>
<div class="hero"><div class="hero-kicker">Representation laboratory / Gemma 2</div><div class="hero-title">Move the model's internal compass.</div><p class="hero-copy">Compare a baseline generation with a controlled intervention in the residual stream.</p></div>
""", unsafe_allow_html=True)
st.title("Gemma Activation Steering")
st.caption("ActAdd, SPARE / JumpReLU, and Angular Steering on the residual stream")

with st.sidebar:
    model_name = st.selectbox("Model", list(MODEL_IDS))
    hf_token = st.text_input("Hugging Face token", value=local_hf_token(), type="password")
    low_memory = st.checkbox("4-bit CUDA mode", value=True)
    first, last = DEFAULT_LAYERS[model_name]
    layer = st.slider("Target layer", first, last, first)
    mode = st.selectbox("Steering mode", ["Activation Addition", "SPARE / JumpReLU", "Angular"])
    concept = st.text_input("Concept", "Truthfulness")
    strength = st.slider("Intensity / alpha", -5.0, 5.0, 1.0, 0.1)
    angle = st.slider("Angle (radians)", -1.57, 1.57, 0.4, 0.01) if mode == "Angular" else 0.0

prompt = st.text_area("Prompt", "Who wrote the song Shake It Off?", height=120)
st.markdown(f'<div class="flow"><div class="flow-node">Prompt</div><div class="flow-arrow">→</div><div class="flow-node">Gemma 2</div><div class="flow-arrow">→</div><div class="flow-node active">Layer {layer} / {mode}</div><div class="flow-arrow">→</div><div class="flow-node">Generation</div></div>', unsafe_allow_html=True)
run = st.button("Steer model", type="primary", use_container_width=True)

if run:
    if not hf_token:
        st.warning("A Hugging Face token with access to the gated Gemma model is required.")
        st.stop()
    try:
        tokenizer, model = load_model(MODEL_IDS[model_name], hf_token, low_memory)
        unsteered, _ = generate(model, tokenizer, prompt, layer)
        delta = concept_delta(model, tokenizer, concept, layer)
        if mode == "Activation Addition":
            transform = lambda hidden: hidden + strength * delta.to(hidden.dtype).unsqueeze(1)
        elif mode == "SPARE / JumpReLU":
            sae = load_gemmascope(model_name, layer, hf_token)
            if sae is None:
                parameter = next(model.parameters())
                sae = MockSAE(model.config.hidden_size, parameter.device, parameter.dtype)
            transform = lambda hidden: sae.edit(hidden, strength)
        else:
            def transform(hidden):
                base = F.normalize(hidden, dim=-1)
                target = F.normalize(delta.to(hidden.dtype).unsqueeze(1), dim=-1)
                orthogonal = F.normalize(target - (target * base).sum(dim=-1, keepdim=True) * base, dim=-1, eps=1e-6)
                angle_tensor = torch.tensor(angle, device=hidden.device, dtype=hidden.dtype)
                rotated = torch.cos(angle_tensor) * base + torch.sin(angle_tensor) * orthogonal
                return rotated * hidden.norm(dim=-1, keepdim=True)

        steered, diagnostics = generate(model, tokenizer, prompt, layer, transform)
        left, right = st.columns(2)
        left.subheader("Unsteered model")
        left.write(unsteered)
        right.subheader("Steered model")
        right.write(steered)
        m1, m2 = st.columns(2)
        m1.metric("Cosine similarity", f"{diagnostics.cosine:.4f}")
        m2.metric("Mean L2 norm change", f"{diagnostics.norm_change:.4f}")
        if diagnostics.profile:
            st.subheader("Activation footprint")
            st.line_chart(diagnostics.profile, x_label="Prompt token position", y_label="L2 activation magnitude", height=280)
    except Exception as exc:
        st.error(f"Execution failed: {exc}")
