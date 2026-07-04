"""Evaluation metrics for calibrated recommendation.

- :func:`genre_exposure_error` (GEE) — the paper's calibration metric: the mean
  absolute deviation between the target concept proportions and the concept
  exposure actually realized by a recommendation list (over the concepts the user
  asked for). Concept collocation is ignored: a concept present in an item counts
  once regardless of the item's other concepts.
- :func:`ndcg_at_k` — standard relevance metric (binary-gain nDCG).

Both are pure NumPy and operate on a produced recommendation list, so they work
with any backbone/SAE.
"""

from __future__ import annotations

import numpy as np


def genre_exposure_error(
    topk_list,
    target_proportions,
    concept_item_matrix,
    ndcg_weighted: bool = False,
) -> float:
    """Genre/concept Exposure Error (GEE) for one recommendation list.

    Parameters
    ----------
    topk_list : 1-D item indices of the recommendation, in rank order.
    target_proportions : ``(n_concepts,)`` desired proportions ``D_u`` (need not
        sum to 1); the error is averaged only over concepts with a positive target.
    concept_item_matrix : ``(n_concepts, n_items)`` boolean/indicator ``M`` (a
        concept is "present" in an item where ``M > 0``).
    ndcg_weighted : if True, weight positions by ``1/log2(i+2)`` instead of equally.

    Returns
    -------
    float — MAE between achieved and target concept exposure.
    """
    topk = np.asarray(topk_list, dtype=int)
    target = np.asarray(target_proportions, dtype=float)
    present = (np.asarray(concept_item_matrix) > 0)[:, topk].astype(float)   # (n_concepts, K)
    k = present.shape[1]
    if k == 0:
        return float("nan")

    if not ndcg_weighted:
        achieved = present.mean(axis=1)
    else:
        w = 1.0 / np.log2(np.arange(k) + 2.0)
        achieved = (present * w).sum(axis=1) / w.sum()

    of_interest = target > 0
    if not of_interest.any():
        return float("nan")
    return float(np.mean(np.abs(target[of_interest] - achieved[of_interest])))


def ndcg_at_k(topk_indices, target_relevance, k: int | None = None) -> np.ndarray | float:
    """Binary-gain nDCG@k of a recommendation against held-out relevant items.

    Parameters
    ----------
    topk_indices : ``(K,)`` or ``(batch, K)`` recommended item indices (rank order).
    target_relevance : ``(n_items,)`` or ``(batch, n_items)`` 0/1 relevance of items
        (e.g. the user's held-out interactions).
    k : cutoff (default: number of recommended items).

    Returns
    -------
    float for a single list, or ``(batch,)`` array for a batch.
    """
    idx = np.asarray(topk_indices, dtype=int)
    rel_full = np.asarray(target_relevance, dtype=float)
    single = idx.ndim == 1
    if single:
        idx = idx[None, :]
        rel_full = rel_full[None, :]
    k = int(k) if k is not None else idx.shape[1]
    idx = idx[:, :k]

    rel = np.take_along_axis(rel_full, idx, axis=1)                 # (batch, k)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = ((2.0**rel - 1.0) * discounts).sum(axis=1)

    ideal = np.sort(rel_full, axis=1)[:, ::-1][:, :k]
    idcg = ((2.0**ideal - 1.0) * discounts).sum(axis=1)
    idcg[idcg == 0] = 1.0

    ndcg = dcg / idcg
    return float(ndcg[0]) if single else ndcg
