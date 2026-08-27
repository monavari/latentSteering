"""Leakage-resistant direction calibration and layer recommendation."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Sequence

import numpy as np

def grouped_split(rows: Sequence[dict], seed: int = 42) -> dict[str, list[dict]]:
    groups = sorted({str(r.get("entity_id", r.get("question"))) for r in rows})
    rng = np.random.default_rng(seed); rng.shuffle(groups)
    n = len(groups); a, b = max(1, round(.6*n)), max(1, round(.8*n))
    mapping = {g: ("calibration" if i < a else "validation" if i < b else "test") for i, g in enumerate(groups)}
    return {name: [r for r in rows if mapping[str(r.get("entity_id", r.get("question")))] == name]
            for name in ("calibration", "validation", "test")}



@dataclass
class LayerMetrics:
    layer: int; auroc: float; probe_accuracy: float; cohens_d: float
    stability: float; direction_norm: float; median_activation_norm: float


def screen_layer(positive: np.ndarray, negative: np.ndarray, val_x: np.ndarray,
                 val_y: np.ndarray, layer: int) -> LayerMetrics:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    delta = positive.mean(0) - negative.mean(0)
    x = np.concatenate([positive, negative]); y = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
    scores = x @ delta
    auroc = roc_auc_score(y, scores)
    probe = LogisticRegression(C=.1, max_iter=1000).fit(x, y)
    acc = float(probe.score(val_x, val_y))
    pooled = np.sqrt((np.var(scores[y == 1]) + np.var(scores[y == 0])) / 2 + 1e-12)
    d = float((scores[y == 1].mean() - scores[y == 0].mean()) / pooled)
    a, b = np.array_split(positive, 2); c, e = np.array_split(negative, 2)
    da, db = a.mean(0)-c.mean(0), b.mean(0)-e.mean(0)
    stability = float(da @ db / (np.linalg.norm(da)*np.linalg.norm(db)+1e-12))
    return LayerMetrics(layer, float(auroc), acc, d, stability, float(np.linalg.norm(delta)),
                        float(np.median(np.linalg.norm(x, axis=1))))


def recommend_layer(rows: Sequence[dict], constraints: dict[str, float]) -> dict | None:
    """Recommend exclusively from validation metrics; test fields are ignored."""
    eligible = [r for r in rows if r.get("split", "validation") == "validation"
                and r["neutral_kl"] <= constraints["max_kl"]
                and r["nll_increase"] <= constraints["max_nll"]
                and r["relative_norm"] <= constraints["max_relative_norm"]
                and r["stability"] >= constraints["min_stability"]]
    return min(eligible, key=lambda r: (-r["behavior_gain"], r["neutral_kl"], r["relative_norm"])) if eligible else None


def dataset_hash(rows: Sequence[dict]) -> str:
    return hashlib.sha256(json.dumps(list(rows), sort_keys=True).encode()).hexdigest()
