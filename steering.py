"""Mathematically explicit steering transforms and safe generation hooks."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterator

import torch
import torch.nn.functional as F


class InterventionScope(str, Enum):
    FINAL_PREFILL = "final input token during prefill only"
    GENERATION_PATH = "last input token + every generated token"
    EVERY_INPUT = "every input token"
    GENERATED_ONLY = "generated tokens only"
    ALL = "all tokens"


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


def projection_score(hidden: torch.Tensor, direction: torch.Tensor, threshold: float | torch.Tensor = 0.0) -> torch.Tensor:
    """Signed alignment with a normalized candidate behavior direction."""
    unit = F.normalize(direction.float().to(hidden.device), dim=-1)
    offset = torch.as_tensor(threshold, device=hidden.device, dtype=torch.float32)
    return hidden.float() @ unit - offset

def directional_ablate(hidden: torch.Tensor, direction: torch.Tensor, amount: float = 1.0) -> torch.Tensor:
    """Remove an amount in [0, 1] of the component parallel to direction."""
    if not 0.0 <= amount <= 1.0:
        raise ValueError("Ablation amount must be in [0, 1]")
    unit = F.normalize(direction.float().to(hidden.device), dim=-1)
    projection = (hidden.float() @ unit).unsqueeze(-1) * unit
    return (hidden.float() - amount * projection).to(hidden.dtype)


def scale_directional_projection(hidden: torch.Tensor, direction: torch.Tensor,
                                 factor: float = 1.0) -> torch.Tensor:
    """Scale or reflect only the component parallel to a fixed direction.

    Factor 1 leaves the hidden state unchanged, 0 removes its axis component,
    values above 1 amplify it, and negative values reflect it without rotating
    the calibrated axis.
    """
    if not torch.isfinite(torch.as_tensor(factor)):
        raise ValueError("Projection scale must be finite")
    unit = F.normalize(direction.float().to(hidden.device), dim=-1)
    projection = (hidden.float() @ unit).unsqueeze(-1) * unit
    return (hidden.float() + (factor - 1.0) * projection).to(hidden.dtype)

def angular_rotate(hidden: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor,
                   angle: float, *, absolute: bool = False,
                   adaptive: bool = False) -> torch.Tensor:
    """Rotate only the component in a fixed orthonormal plane.

    With ``adaptive=True``, positive angles move vectors toward ``+b1`` and
    negative angles move them toward ``-b1``. The movement is capped at the
    nearest target axis so the corresponding cosine moves monotonically.
    """
    original_dtype = hidden.dtype
    h, q1, q2 = hidden.float(), b1.float().to(hidden.device), b2.float().to(hidden.device)
    q1 = F.normalize(q1, dim=-1)
    q2 = F.normalize(q2 - (q2 * q1).sum(-1, keepdim=True) * q1, dim=-1)
    x, y = (h * q1).sum(-1, keepdim=True), (h * q2).sum(-1, keepdim=True)
    theta = torch.atan2(y, x)
    requested = torch.as_tensor(angle, device=h.device)
    if adaptive:
        target = torch.where(requested >= 0, torch.zeros_like(theta),
                             torch.full_like(theta, torch.pi))
        delta = torch.atan2(torch.sin(target - theta), torch.cos(target - theta))
        rotation = torch.sign(delta) * torch.minimum(delta.abs(), requested.abs())
    else:
        rotation = requested - theta if absolute else requested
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
        elif scope == InterventionScope.GENERATION_PATH:
            positions = ([[int(p)] for p in final_non_padding(attention_mask)] if is_prefill
                         else [[hidden.shape[1] - 1] for _ in range(hidden.shape[0])])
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

@contextmanager
def multi_intervention_hooks(layer_modules: dict[int, torch.nn.Module],
                             transforms: dict[int, Callable[[torch.Tensor], torch.Tensor]],
                             attention_mask: torch.Tensor,scope: InterventionScope):
    """Apply layer-specific transforms while retaining diagnostics per layer."""
    if layer_modules.keys()!=transforms.keys():
        raise ValueError("Layer modules and transforms must have identical layer keys")
    diagnostics={layer:HookDiagnostics() for layer in layer_modules}
    with ExitStack() as stack:
        for layer in sorted(layer_modules):
            stack.enter_context(intervention_hook(layer_modules[layer],transforms[layer],
                                                  attention_mask,scope,diagnostics[layer]))
        yield diagnostics
