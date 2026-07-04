"""The pluggable pieces CALISSTA is built on.

CALISSTA calibrates recommendations by steering a **sparse autoencoder (SAE)**
placed on top of a **recommendation backbone** that produces dense user
embeddings. Both are *pluggable*: the paper uses ELSA + an SAE, but anything
satisfying these two tiny protocols works — you can bring your own model
(matrix factorization, a neural recommender, …) as long as it exposes encode /
decode. That's the whole point: the algorithm is model-agnostic.

Array types are duck-typed: methods may return NumPy arrays or framework tensors
(e.g. torch); the calibrator only relies on ``+``, ``*``, indexing, and a
top-k helper that understands both. So this package has **no hard torch
dependency** — install the reference models with the ``[torch]`` extra.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Backbone(Protocol):
    """A recommender that maps a user history to a dense embedding and back to items."""

    def encode(self, history: Any) -> Any:
        """User interaction history -> dense user embedding(s)."""

    def decode(self, dense: Any) -> Any:
        """Dense user embedding(s) -> scores over all items."""


@runtime_checkable
class SparseAutoencoder(Protocol):
    """A sparse autoencoder hooked onto the backbone's embedding layer."""

    def encode(self, dense: Any) -> tuple[Any, Any]:
        """Dense embedding -> (sparse embedding, context) where context carries
        whatever ``decode`` needs to invert (e.g. per-row mean/std)."""

    def decode(self, sparse: Any, context: Any) -> Any:
        """(sparse embedding, context) -> reconstructed dense embedding."""


@dataclass
class Concepts:
    """The calibration concepts for a dataset (genres, tags, categories, …).

    This is what makes CALISSTA dataset-agnostic: describe *your* concepts here.

    Attributes
    ----------
    names : concept names, length ``n_concepts``.
    item_matrix : ``M`` of shape ``(n_concepts, n_items)`` — indicator (0/1) or
        counts of which items belong to which concept. Used to read a user's
        historical concept proportions.
    steering_vectors : ``s_g`` of shape ``(n_concepts, sae_dim)`` — the direction
        in the SAE's sparse space that pushes toward each concept. Fit these from
        item embeddings with :func:`calissta.steering.fit_steering_vectors`.
    """

    names: list[str]
    item_matrix: np.ndarray
    steering_vectors: np.ndarray
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.item_matrix = np.asarray(self.item_matrix)
        self.steering_vectors = np.asarray(self.steering_vectors)
        n = len(self.names)
        if self.item_matrix.shape[0] != n:
            raise ValueError(
                f"item_matrix has {self.item_matrix.shape[0]} rows but {n} concept names."
            )
        if self.steering_vectors.shape[0] != n:
            raise ValueError(
                f"steering_vectors has {self.steering_vectors.shape[0]} rows but {n} concept names."
            )

    @property
    def n_concepts(self) -> int:
        return len(self.names)

    @property
    def n_items(self) -> int:
        return self.item_matrix.shape[1]

    def save(self, path) -> None:
        """Save concept names, item matrix, and steering vectors to a ``.npz``."""
        np.savez(
            path,
            names=np.asarray(self.names, dtype=object),
            item_matrix=self.item_matrix,
            steering_vectors=self.steering_vectors,
        )

    @classmethod
    def load(cls, path) -> "Concepts":
        npz = np.load(path, allow_pickle=True)
        return cls(list(npz["names"]), npz["item_matrix"], npz["steering_vectors"])
