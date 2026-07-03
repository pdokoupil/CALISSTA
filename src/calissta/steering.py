"""Concept steering: how much to steer, and fitting the steering vectors.

Two ingredients of CALISSTA's in-processing calibration (Algorithm 1 in the paper):

- **alpha mapping** — turn a global calibration strength ``alpha`` into a
  per-concept strength. The paper's default (``"discounted"``) corrects for the
  fact that concepts already frequent in a user's history over-respond to the same
  ``alpha``; it strengthens steering for rare concepts and eases it for dominant
  ones (Algorithm 1, line 8; ``beta = 0.5``).
- **steering vectors** ``s_g`` — the direction in the SAE's sparse space that
  pushes a user's embedding toward concept ``g``, fit from item embeddings.
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-6
ALPHA_MAPPINGS = ("discounted", "fixed", "proportional", "multiplied")
STEER_MODES = ("convex", "direction")


def _logit(p):
    p = np.clip(p, _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def history_proportions(history, item_matrix) -> np.ndarray:
    """Per-concept proportion ``p_g`` of a user's history (Algorithm 1, lines 4-7)."""
    hist = np.asarray(list(history), dtype=int)
    M = np.asarray(item_matrix)
    if hist.size == 0:
        return np.full(M.shape[0], 1.0 / M.shape[0])
    counts = M[:, hist].sum(axis=1).astype(float)
    total = counts.sum()
    return counts / total if total > 0 else np.full(M.shape[0], 1.0 / M.shape[0])


def alpha_per_concept(
    alpha: float,
    target_distribution,
    history_props,
    mapping: str = "discounted",
    beta: float = 0.5,
) -> np.ndarray:
    """Per-concept calibration strength from the global ``alpha``.

    Parameters
    ----------
    alpha : global calibration strength in [0, 1].
    target_distribution : ``D_u`` over concepts (only used by proportional/multiplied).
    history_props : per-concept history proportions ``p_g`` (see
        :func:`history_proportions`); used by ``"discounted"``.
    mapping : one of ``ALPHA_MAPPINGS``.
    beta : discount slope for ``"discounted"`` (paper uses 0.5).
    """
    D = np.asarray(target_distribution, dtype=float)
    p = np.asarray(history_props, dtype=float)

    if mapping == "fixed":
        return np.full(D.shape, float(alpha))
    if mapping == "proportional":
        s = D.sum()
        return alpha * (D / s if s > 0 else D)
    if mapping == "multiplied":
        m = D.max()
        return alpha * (D / m if m > 0 else D)
    if mapping == "discounted":
        p_bar = p.mean()
        return _sigmoid(_logit(alpha) + beta * (_logit(p_bar) - _logit(p)))
    raise ValueError(f"unknown alpha mapping {mapping!r}; choose from {ALPHA_MAPPINGS}.")


def steer(sparse, alpha_vec, steering_vectors, mode: str = "convex"):
    """Produce one steered sparse embedding per concept.

    ``convex`` (Algorithm 1, line 9): ``(1 - a_g) * e + a_g * s_g``.
    ``direction``: ``e + (a_g * ||e||) * ŝ_g`` (adds a scaled unit direction; this
    is the "direction(-orthogonalized)" variant explored in the paper's code).

    Returns an array of shape ``(n_concepts, sae_dim)``.
    """
    e = np.asarray(sparse, dtype=float).ravel()
    a = np.asarray(alpha_vec, dtype=float)[:, None]
    S = np.asarray(steering_vectors, dtype=float)
    if mode == "convex":
        return (1.0 - a) * e[None, :] + a * S
    if mode == "direction":
        norms = np.linalg.norm(S, axis=1, keepdims=True)
        unit = np.divide(S, norms, out=np.zeros_like(S), where=norms > 0)
        return e[None, :] + (a * np.linalg.norm(e)) * unit
    raise ValueError(f"unknown steer mode {mode!r}; choose from {STEER_MODES}.")


def orthogonalize_vectors(V: np.ndarray) -> np.ndarray:
    """Deflate each concept direction against the *others'* original directions.

    Matches the notebook's ``orthogonalize``: for concept ``g``, subtract the
    projection of its (contrastive) vector onto every *other* concept's **original**
    vector, then renormalize. This is a one-shot deflation (not iterative
    Gram-Schmidt), so rows are unit-norm but not a strictly orthonormal basis.
    """
    V = np.asarray(V, dtype=float)
    out = np.empty_like(V)
    for g in range(V.shape[0]):
        v = V[g].copy()
        for b in range(V.shape[0]):
            if b == g:
                continue
            v = v - np.dot(v, V[b]) * V[b]          # V[b] is the ORIGINAL direction
        n = np.linalg.norm(v)
        out[g] = v / n if n > _EPS else v
    return out


def fit_steering_vectors(item_sparse_embeddings, item_matrix, orthogonalize: bool = True) -> np.ndarray:
    """Fit per-concept **contrastive** steering vectors from item embeddings.

    For each concept ``g`` the steering direction is the unit-normalized difference
    between the mean embedding of items *in* the concept and of items *not* in it::

        s_g = normalize( mean(A[M_g > 0]) - mean(A[M_g == 0]) )

    By default the directions are then orthogonalized (:func:`orthogonalize_vectors`)
    — the configuration used in the paper's experiments (``direction_orthogonalized``).

    Parameters
    ----------
    item_sparse_embeddings : ``A`` of shape ``(n_items, sae_dim)`` — item sparse
        embeddings. The paper uses **user-based (UB)** item embeddings (ELSA item
        factors projected through the SAE encoder); an **item-based (IB)** variant
        (one-hot items through ELSA→SAE) also works — pass whichever you computed.
    item_matrix : ``M`` of shape ``(n_concepts, n_items)``; membership is ``M_g > 0``.
    orthogonalize : deflate the concept directions against each other (default True).
    """
    A = np.asarray(item_sparse_embeddings, dtype=float)
    M = np.asarray(item_matrix)
    V = np.zeros((M.shape[0], A.shape[1]), dtype=float)
    for g in range(M.shape[0]):
        pos = np.asarray(M[g] > 0).ravel()
        if not pos.any() or pos.all():
            continue                                # concept covers none / all items
        v = A[pos].mean(axis=0) - A[~pos].mean(axis=0)   # contrastive direction
        n = np.linalg.norm(v)
        V[g] = v / n if n > _EPS else v
    return orthogonalize_vectors(V) if orthogonalize else V
