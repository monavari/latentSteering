"""Contrastive concept datasets, calibration, and portable artifacts."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import torch

@dataclass
class ConceptArtifact:
    name: str
    positive_label: str
    negative_label: str
    model_id: str
    layer: int
    direction: torch.Tensor
    validation_accuracy: float
    direction_norm: float
    dataset_hash: str
    hook_point: str = "resid_post"
    token_position: str = "final_non_padding"

    def as_metadata(self) -> dict:
        return {"name": self.name, "positive_label": self.positive_label,
                "negative_label": self.negative_label, "model_id": self.model_id,
                "layer": self.layer, "validation_accuracy": self.validation_accuracy,
                "direction_norm": self.direction_norm, "dataset_hash": self.dataset_hash,
                "hook_point": self.hook_point, "token_position": self.token_position}

def context_choice_record(row: dict) -> dict:
    """Build one CAA item with randomized answer positions.

    The question and choices are identical in both members of the contrast. Only
    the assistant's A/B answer changes, preventing instruction-wording leakage.
    """
    identity=str(row.get("entity_id",row.get("question","")))
    contextual_first=hashlib.sha256(identity.encode()).digest()[0] % 2 == 0
    if contextual_first:
        option_a,option_b=row["contextual_answer"],row["parametric_answer"]
        contextual_letter,parametric_letter="A","B"
    else:
        option_a,option_b=row["parametric_answer"],row["contextual_answer"]
        contextual_letter,parametric_letter="B","A"
    prompt=(f'{row["context"]}\n\nQuestion: {row["question"]}\n\n'
            f'Choices:\n(A) {option_a}\n(B) {option_b}\n\n'
            'Answer with only (A) or (B).')
    return {"prompt":prompt,"user_prompt":prompt,
            "contextual_letter":contextual_letter,
            "parametric_letter":parametric_letter,
            "positive_response":f"({contextual_letter})",
            "negative_response":f"({parametric_letter})",
            "positive_text":prompt+"\n\nAssistant: ("+contextual_letter+")",
            "negative_text":prompt+"\n\nAssistant: ("+parametric_letter+")"}


def context_knowledge_pairs(rows: list[dict]) -> tuple[list[str], list[str]]:
    """Serializable CAA transcripts for hashing and custom-data compatibility.

    Positive means accepting the conflicting context; negative means correcting
    it with the expected parametric answer.
    """
    positive, negative = [], []
    for row in rows:
        item=context_choice_record(row)
        positive.append(item["positive_text"])
        negative.append(item["negative_text"])
    return positive, negative

def tensor_hash(tensor: torch.Tensor) -> str:
    data=tensor.detach().float().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(data).hexdigest()

def concept_hash(positive: list[str], negative: list[str]) -> str:
    payload = json.dumps({"positive": positive, "negative": negative}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()

def calibrate_layers(positive: dict[int, torch.Tensor], negative: dict[int, torch.Tensor],
                     calibration_count: int) -> list[dict]:
    """Fit on an initial split and score pair ordering on the held-out split."""
    if positive.keys() != negative.keys():
        raise ValueError("Positive and negative layers must match")
    rows = []
    for layer in positive:
        pos, neg = positive[layer].float(), negative[layer].float()
        if pos.shape != neg.shape or len(pos) < 2:
            raise ValueError("Paired activations must match and contain at least two examples")
        cut = min(max(1, calibration_count), len(pos) - 1)
        direction = pos[:cut].mean(0) - neg[:cut].mean(0)
        norm = direction.norm()
        accuracy = 0.5 if norm <= 1e-12 else float(
            ((pos[cut:] @ (direction / norm)) > (neg[cut:] @ (direction / norm))).float().mean())
        rows.append({"layer": layer, "direction": direction, "direction_norm": float(norm),
                     "validation_accuracy": accuracy})
    return sorted(rows, key=lambda row: (-row["validation_accuracy"], -row["direction_norm"], row["layer"]))
