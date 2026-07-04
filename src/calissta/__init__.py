"""calissta — calibrated recommendations via SAE steering + top-k aggregation.

Calibrate a recommender's output so the concept mix (genres, tags, categories, …)
matches a target distribution — **in the candidate-retrieval phase**, by steering a
sparse autoencoder placed on your recommendation backbone, then interleaving the
per-concept lists with D'Hondt. Model-agnostic and dataset-agnostic.

>>> from calissta import CalisstaCalibrator, Concepts
>>> from calissta.steering import fit_steering_vectors
>>> s_g = fit_steering_vectors(item_sparse_embeddings, item_concept_matrix)
>>> concepts = Concepts(names, item_concept_matrix, s_g)
>>> cal = CalisstaCalibrator(backbone, sae, concepts)
>>> cal.recommend(user_history, target_distribution=D_u, alpha=0.5, k=10)

Reference: Dokoupil, Boratto & Peska, *CALISSTA: Calibrated Candidate Retrieval
Using Sparse Autoencoders and Top-k Aggregation*, UMAP '26.
https://doi.org/10.1145/3774935.3806154
"""

from . import metrics, steering
from .aggregation import dhondt, dhondt_batch
from .calibrator import CalisstaCalibrator
from .interfaces import Backbone, Concepts, SparseAutoencoder
from .metrics import genre_exposure_error, ndcg_at_k
from .steering import (
    alpha_per_concept,
    fit_steering_vectors,
    history_proportions,
    orthogonalize_vectors,
    steer,
)

__all__ = [
    "CalisstaCalibrator",
    "Concepts",
    "Backbone",
    "SparseAutoencoder",
    "steering",
    "fit_steering_vectors",
    "orthogonalize_vectors",
    "alpha_per_concept",
    "history_proportions",
    "steer",
    "dhondt",
    "dhondt_batch",
    "metrics",
    "genre_exposure_error",
    "ndcg_at_k",
]
__version__ = "0.1.0"
