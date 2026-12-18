"""Smoke tests: CPU only, no data, no model download."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from recvis.data import CLASS_NAMES, balanced_subset
from recvis.heads import fit_head, fit_temperature, log_softmax, nll, prototypes
from recvis.prompts import OPENAI_IMAGENET_TEMPLATES, class_prompts

ROOT = Path(__file__).resolve().parents[1]
NUM_CLASSES = len(CLASS_NAMES)


class FakeStore:
    """Stands in for FeatureStore: random unit text embeddings, one fixed vector per prompt."""

    def __init__(self, dim: int = 16, seed: int = 0) -> None:
        self.dim, self.rng, self.cache = dim, np.random.default_rng(seed), {}

    def texts(self, prompts: list[str]) -> np.ndarray:
        for prompt in prompts:
            if prompt not in self.cache:
                vector = self.rng.standard_normal(self.dim).astype(np.float32)
                self.cache[prompt] = vector / np.linalg.norm(vector)
        return np.stack([self.cache[prompt] for prompt in prompts])


def separable_embeddings(n_per_class: int = 20, dim: int = 16, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = 3 * rng.standard_normal((NUM_CLASSES, dim))
    y = np.repeat(np.arange(NUM_CLASSES), n_per_class)
    x = centers[y] + rng.standard_normal((len(y), dim))
    return x.astype(np.float32), y


def test_prompts_ten_classes_times_80_templates() -> None:
    assert len(OPENAI_IMAGENET_TEMPLATES) == 80
    prompts = class_prompts()
    assert len(prompts) == NUM_CLASSES == 10
    for name, per_class in zip(CLASS_NAMES, prompts):
        assert len(per_class) == 80
        assert all(name in prompt for prompt in per_class)


def test_balanced_subset_is_deterministic_and_balanced() -> None:
    labels = np.random.default_rng(1).integers(0, NUM_CLASSES, size=2000)
    first = balanced_subset(labels, per_class=30, seed=0)
    assert np.array_equal(first, balanced_subset(labels, per_class=30, seed=0))
    assert not np.array_equal(first, balanced_subset(labels, per_class=30, seed=1))
    assert np.array_equal(first, np.sort(first))
    assert len(np.unique(first)) == len(first) == 30 * NUM_CLASSES
    assert np.array_equal(np.bincount(labels[first], minlength=NUM_CLASSES), np.full(NUM_CLASSES, 30))


def test_balanced_subset_rejects_small_class() -> None:
    labels = np.repeat(np.arange(NUM_CLASSES), 5)
    with pytest.raises(ValueError):
        balanced_subset(labels, per_class=6, seed=0)


def test_log_softmax_gives_probabilities() -> None:
    logits = 10 * np.random.default_rng(0).standard_normal((50, NUM_CLASSES))
    probs = np.exp(log_softmax(logits))
    assert probs.shape == (50, NUM_CLASSES)
    assert np.all(probs >= 0)
    np.testing.assert_allclose(probs.sum(1), 1.0, rtol=1e-6)


def test_prototypes_one_unit_vector_per_class() -> None:
    protos = prototypes(FakeStore(dim=16))
    assert protos.shape == (NUM_CLASSES, 16)
    np.testing.assert_allclose(np.linalg.norm(protos, axis=1), 1.0, rtol=1e-5)


def test_fit_temperature_lowers_nll() -> None:
    x, y = separable_embeddings()
    logits = 0.01 * (x @ np.random.default_rng(2).standard_normal((x.shape[1], NUM_CLASSES)))
    logits[np.arange(len(y)), y] += 0.05
    scale = fit_temperature(logits, y)
    assert scale > 0
    assert nll(logits, y, scale) <= nll(logits, y, 1.0)
    with pytest.raises(ValueError):
        fit_temperature(np.full_like(logits, np.nan), y)


def test_fit_head_on_random_embeddings() -> None:
    x, y = separable_embeddings()
    scaler, model, C, held = fit_head(x, y, Cs=[0.1, 1.0], seed=0)
    assert C in (0.1, 1.0)
    assert 0.0 <= held <= 1.0
    scores = model.decision_function(scaler.transform(x))
    assert scores.shape == (len(y), NUM_CLASSES)
    np.testing.assert_allclose(np.exp(log_softmax(scores)).sum(1), 1.0, rtol=1e-6)


def test_predict_help_exits_zero() -> None:
    result = subprocess.run(
        [sys.executable, "predict.py", "--help"], cwd=ROOT, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert "--head" in result.stdout
