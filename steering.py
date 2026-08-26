"""Mathematically explicit steering transforms and safe generation hooks."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterator

import torch
import torch.nn.functional as F


class InterventionScope(str, Enum):
    FINAL_PREFILL = "final input token during prefill only"
    EVERY_INPUT = "every input token"
    GENERATED_ONLY = "generated tokens only"
    ALL = "all tokens"


def jump_relu(preactivation: torch.Tensor, threshold: torch.Tensor | float) -> torch.Tensor:
    """Gemma Scope JumpReLU: retain u (not u-theta) whenever u > theta."""
    return torch.where(preactivation > threshold, preactivation, torch.zeros_like(preactivation))


def contrastive_direction(positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
    if positive.shape != negative.shape:
        raise ValueError("Positive and negative activations must have matching shapes")
    return positive.float().mean(0) - negative.float().mean(0)


def actadd(hidden: torch.Tensor, direction: torch.Tensor, strength: float, *,
           relative: bool = False, typical_norm: float | torch.Tensor = 1.0) -> torch.Tensor:
    direction = direction.to(device=hidden.device, dtype=hidden.dtype)
    if relative:
        direction = F.normalize(direction.float(), dim=-1).to(hidden.dtype)
        scale = torch.as_tensor(typical_norm, device=hidden.device, dtype=hidden.dtype)
    else:
        scale = torch.ones((), device=hidden.device, dtype=hidden.dtype)
    return hidden + strength * scale * direction


def angular_rotate(hidden: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor,
                   angle: float, *, absolute: bool = False,
                   adaptive: bool = False) -> torch.Tensor:
    """Rotate only the component in a fixed orthonormal plane."""
    original_dtype = hidden.dtype
    h, q1, q2 = hidden.float(), b1.float().to(hidden.device), b2.float().to(hidden.device)
    q1 = F.normalize(q1, dim=-1)
    q2 = F.normalize(q2 - (q2 * q1).sum(-1, keepdim=True) * q1, dim=-1)
    x, y = (h * q1).sum(-1, keepdim=True), (h * q2).sum(-1, keepdim=True)
    theta = torch.atan2(y, x)
    rotation = torch.as_tensor(angle, device=h.device) - theta if absolute else torch.as_tensor(angle, device=h.device)
    if adaptive:
        rotation = torch.where(x > 0, rotation, torch.zeros_like(rotation))
    c, s = torch.cos(rotation), torch.sin(rotation)
    plane = x * q1 + y * q2
    rotated = (c * x - s * y) * q1 + (s * x + c * y) * q2
    return (h - plane + rotated).to(original_dtype)


def fixed_plane(feature_direction: torch.Tensor, candidates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the fixed angular-steering plane from a feature direction and PC1."""
    b1 = F.normalize(feature_direction.float(), dim=-1)
    centered = candidates.float() - candidates.float().mean(0)
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    pc1 = vh[0]
    residual = pc1 - torch.dot(b1, pc1) * b1
    if residual.norm() < 1e-7:
        raise ValueError("PC1 is collinear with the feature direction")
    return b1, F.normalize(residual, dim=-1)


@dataclass
class HookDiagnostics:
    applications: int = 0
    calls: int = 0
    before: list[torch.Tensor] = field(default_factory=list)
    after: list[torch.Tensor] = field(default_factory=list)
    modified_positions: list[list[int]] = field(default_factory=list)


def final_non_padding(attention_mask: torch.Tensor) -> torch.Tensor:
    positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    return (positions.unsqueeze(0) * attention_mask.long()).max(dim=1).values


def _hidden(output):
    return output[0] if isinstance(output, tuple) else output


@contextmanager
def intervention_hook(module: torch.nn.Module, transform: Callable[[torch.Tensor], torch.Tensor],
                      attention_mask: torch.Tensor, scope: InterventionScope,
                      diagnostics: HookDiagnostics | None = None) -> Iterator[HookDiagnostics]:
    """Register an exception-safe hook aware of prefill versus cached decode calls."""
    info = diagnostics or HookDiagnostics()

    def hook(_module, _inputs, output):
        hidden = _hidden(output)
        is_prefill = info.calls == 0
        info.calls += 1
        positions: list[list[int]] = []
        if scope == InterventionScope.FINAL_PREFILL and is_prefill:
            positions = [[int(p)] for p in final_non_padding(attention_mask)]
        elif scope == InterventionScope.EVERY_INPUT and is_prefill:
            positions = [torch.where(row.bool())[0].tolist() for row in attention_mask]
        elif scope == InterventionScope.GENERATED_ONLY and not is_prefill:
            positions = [[hidden.shape[1] - 1] for _ in range(hidden.shape[0])]
        elif scope == InterventionScope.ALL:
            positions = [list(range(hidden.shape[1])) for _ in range(hidden.shape[0])]
        if not positions:
            return output
        edited = hidden.clone()
        for batch, indices in enumerate(positions):
            if indices:
                original = hidden[batch, indices]
                changed = transform(original).to(device=hidden.device, dtype=hidden.dtype)
                edited[batch, indices] = changed
                info.before.append(original.detach().float().cpu())
                info.after.append(changed.detach().float().cpu())
                info.applications += 1
        info.modified_positions.extend(positions)
        return (edited, *output[1:]) if isinstance(output, tuple) else edited

    handle = module.register_forward_hook(hook)
    try:
        yield info
    finally:
        handle.remove()


@dataclass
class CompactSAEArtifact:
    feature_ids: torch.Tensor
    encoder_rows: torch.Tensor
    decoder_columns: torch.Tensor
    thresholds: torch.Tensor
    b_enc: torch.Tensor
    b_dec: torch.Tensor
    contextual_targets: torch.Tensor
    parametric_targets: torch.Tensor

    def encode(self, hidden: torch.Tensor) -> torch.Tensor:
        u = (hidden - self.b_dec.to(hidden)) @ self.encoder_rows.to(hidden).T + self.b_enc.to(hidden)
        return jump_relu(u, self.thresholds.to(hidden))

    def spare(self, hidden: torch.Tensor, alpha: float, toward_parametric: bool = True) -> torch.Tensor:
        z = self.encode(hidden)
        remove_target, add_target = ((self.contextual_targets, self.parametric_targets)
                                     if toward_parametric else (self.parametric_targets, self.contextual_targets))
        z_minus = torch.minimum(z, remove_target.to(z))
        z_plus = torch.clamp(add_target.to(z) - z, min=0)
        delta = (-z_minus + z_plus) @ self.decoder_columns.to(hidden)
        return hidden + alpha * delta  # decoder bias is intentionally excluded


def edit_sae_feature(hidden: torch.Tensor, activation: torch.Tensor, decoder_direction: torch.Tensor,
                     mode: str, value: float) -> tuple[torch.Tensor, torch.Tensor]:
    if mode == "clamp to zero": edited = torch.zeros_like(activation)
    elif mode == "multiply": edited = activation * value
    elif mode == "set target": edited = torch.full_like(activation, value)
    elif mode == "add decoder direction": return hidden + value * decoder_direction.to(hidden), activation
    elif mode == "subtract decoder direction": return hidden - value * decoder_direction.to(hidden), activation
    else: raise ValueError(f"Unknown feature edit: {mode}")
    return hidden + (edited - activation).unsqueeze(-1) * decoder_direction.to(hidden), edited
