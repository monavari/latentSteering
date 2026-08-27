"""Lazy Gemma 3 loading plus activation extraction and detection."""
from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "google/gemma-3-1b-it"

@dataclass(frozen=True)
class RuntimePolicy:
    device: str; dtype: torch.dtype

def runtime_policy() -> RuntimePolicy:
    if torch.cuda.is_available(): return RuntimePolicy("cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    if torch.backends.mps.is_available(): return RuntimePolicy("mps", torch.float16)
    return RuntimePolicy("cpu", torch.float32)

def auth_token(fallback: str = "") -> str | None:
    token = os.environ.get("HF_TOKEN", "").strip() or fallback.strip()
    if token:
        return token
    try:
        local = Path(".token").read_text(encoding="utf-8").strip()
        if local.startswith("HF_TOKEN="):
            local = local.split("=", 1)[1].strip().strip("\"\x27")
        return local or None
    except OSError:
        return None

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

def chat_token_ids(tokenizer, user_prompt: str, assistant_response: str | None = None,
                   *, add_generation_prompt: bool = False) -> list[int]:
    """Tokenize one conversation with the model's native chat template."""
    messages = [{"role": "user", "content": user_prompt}]
    if assistant_response is not None:
        messages.append({"role": "assistant", "content": assistant_response})
    token_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=add_generation_prompt)
    if isinstance(token_ids, torch.Tensor):
        token_ids = token_ids.flatten().tolist()
    return [int(token_id) for token_id in token_ids]


def render_chat_prompt(tokenizer, user_prompt: str) -> str:
    """Render a user message ending at the native assistant-generation prefix."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}], tokenize=False,
        add_generation_prompt=True)


def paired_choice_token_ids(tokenizer, record: dict) -> tuple[list[int], list[int], int]:
    """Return positive/negative chat tokens and their unique behavior-token index."""
    positive = chat_token_ids(tokenizer, record["user_prompt"], record["positive_response"])
    negative = chat_token_ids(tokenizer, record["user_prompt"], record["negative_response"])
    if len(positive) != len(negative):
        raise ValueError("Positive and negative chat transcripts must have equal token lengths")
    differing = [index for index, pair in enumerate(zip(positive, negative))
                 if pair[0] != pair[1]]
    if len(differing) != 1:
        raise ValueError(
            f"Expected one randomized A/B behavior token, found {len(differing)} differences")
    return positive, negative, differing[0]


def paired_choice_activations(model, tokenizer, records: list[dict],
                              layer_ids: list[int], batch_size: int = 4
                              ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Capture residual-post activity at the differing assistant choice token."""
    if not records:
        raise ValueError("At least one CAA record is required")
    decoder_layers = layers(model)
    invalid = [i for i in layer_ids if i < 0 or i >= len(decoder_layers)]
    if invalid:
        raise ValueError(f"Invalid layer indices: {invalid}")
    positive_sequences, negative_sequences, positions = [], [], []
    for record in records:
        positive, negative, position = paired_choice_token_ids(tokenizer, record)
        positive_sequences.append(positive)
        negative_sequences.append(negative)
        positions.append(position)
    device = next(model.parameters()).device
    previous_padding = tokenizer.padding_side
    tokenizer.padding_side = "right"

    def capture(sequences: list[list[int]]) -> dict[int, torch.Tensor]:
        captured: dict[int, list[torch.Tensor]] = {layer: [] for layer in layer_ids}
        for start in range(0, len(sequences), batch_size):
            part = sequences[start:start + batch_size]
            part_positions = positions[start:start + batch_size]
            features = [{"input_ids": ids, "attention_mask": [1] * len(ids)} for ids in part]
            batch = tokenizer.pad(features, padding=True, return_tensors="pt").to(device)
            current, handles = {}, []

            def make_hook(layer_id: int):
                def hook(_module, _inputs, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    rows = torch.arange(hidden.shape[0], device=hidden.device)
                    indices = torch.tensor(part_positions, device=hidden.device)
                    current[layer_id] = hidden[rows, indices].detach().float().cpu()
                return hook

            try:
                for layer_id in layer_ids:
                    handles.append(decoder_layers[layer_id].register_forward_hook(
                        make_hook(layer_id)))
                with torch.inference_mode():
                    model(**batch, use_cache=False)
            finally:
                for handle in handles:
                    handle.remove()
            missing = set(layer_ids) - set(current)
            if missing:
                raise RuntimeError(f"Failed to capture layers: {sorted(missing)}")
            for layer_id in layer_ids:
                captured[layer_id].append(current[layer_id])
        return {layer: torch.cat(parts) for layer, parts in captured.items()}

    try:
        return capture(positive_sequences), capture(negative_sequences)
    finally:
        tokenizer.padding_side = previous_padding

def final_token_activations(model, tokenizer, texts: list[str], layer_ids: list[int],
                            batch_size: int = 4) -> dict[int, torch.Tensor]:
    """Capture residual-post activations at the final non-padding token on CPU."""
    if not texts:
        raise ValueError("At least one calibration text is required")
    decoder_layers = layers(model)
    invalid = [i for i in layer_ids if i < 0 or i >= len(decoder_layers)]
    if invalid:
        raise ValueError(f"Invalid layer indices: {invalid}")
    device = next(model.parameters()).device
    captured: dict[int, list[torch.Tensor]] = {i: [] for i in layer_ids}
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(texts[start:start + batch_size], return_tensors="pt", padding=True).to(device)
        positions = (torch.arange(batch.attention_mask.shape[1], device=device)[None]
                     * batch.attention_mask.long()).max(dim=1).values
        handles, current = [], {}
        def make_hook(layer_id: int):
            def hook(_module, _inputs, output):
                hidden = output[0] if isinstance(output, tuple) else output
                rows = torch.arange(hidden.shape[0], device=hidden.device)
                current[layer_id] = hidden[rows, positions].detach().float().cpu()
            return hook
        try:
            for layer_id in layer_ids:
                handles.append(decoder_layers[layer_id].register_forward_hook(make_hook(layer_id)))
            with torch.inference_mode():
                model(**batch, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        missing = set(layer_ids) - set(current)
        if missing:
            raise RuntimeError(f"Failed to capture layers: {sorted(missing)}")
        for layer_id in layer_ids:
            captured[layer_id].append(current[layer_id])
    return {layer_id: torch.cat(parts) for layer_id, parts in captured.items()}

def token_projection_trajectory(model,tokenizer,text: str,layer_id: int,direction: torch.Tensor,
                                threshold: float = 0.0) -> list[dict]:
    """Read a normalized direction score for every input token without intervention."""
    from steering import projection_score
    decoder_layers=layers(model)
    if layer_id<0 or layer_id>=len(decoder_layers):
        raise ValueError(f"Invalid layer index: {layer_id}")
    device=next(model.parameters()).device
    batch=tokenizer(text,return_tensors="pt").to(device)
    captured={}
    def hook(_module,_inputs,output):
        hidden=output[0] if isinstance(output,tuple) else output
        captured["hidden"]=hidden[0].detach()
    handle=decoder_layers[layer_id].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            model(**batch,use_cache=False)
    finally:
        handle.remove()
    hidden=captured.get("hidden")
    if hidden is None:
        raise RuntimeError("Layer hook did not capture activations")
    scores=projection_score(hidden,direction,threshold).float().cpu().tolist()
    token_ids=batch.input_ids[0].detach().cpu().tolist()
    tokens=tokenizer.convert_ids_to_tokens(token_ids)
    return [{"position":i,"token":token,"score":score}
            for i,(token,score) in enumerate(zip(tokens,scores))]
