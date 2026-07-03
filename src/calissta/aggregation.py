"""D'Hondt aggregation of per-concept candidate lists (Algorithm 1, lines 13-18).

Given one ranked candidate list per concept and target concept weights ``D_u``,
this interleaves them into a single top-k list whose concept composition is
proportional to ``D_u`` — the classic party-list (highest-averages) D'Hondt method
from proportional-representation elections: concepts are parties, per-concept lists
are their ranked candidates, and ``D_u`` are the vote shares.

(This is a *different*, simpler aggregation than the fuzzy-D'Hondt over continuous
marginal gains used by the `rlprop` package; CALISSTA picks the next pre-ranked
item from the winning concept.)
"""

from __future__ import annotations

import numpy as np


def dhondt(per_concept_candidates, weights, k: int) -> np.ndarray:
    """Interleave per-concept ranked lists into a proportional top-k.

    Parameters
    ----------
    per_concept_candidates : ``(n_concepts, n_candidates)`` item ids, each row
        ranked best-first for that concept.
    weights : ``(n_concepts,)`` target concept weights ``D_u`` (0 disables a concept).
    k : recommendation length.

    Returns
    -------
    np.ndarray of up to ``k`` distinct item ids, in selection order.
    """
    C = np.asarray(per_concept_candidates)
    w = np.asarray(weights, dtype=float)
    if C.ndim != 2:
        raise ValueError(f"per_concept_candidates must be 2-D; got shape {C.shape}.")
    n_concepts, n_cand = C.shape

    seats = np.zeros(n_concepts, dtype=float)
    ptr = np.zeros(n_concepts, dtype=int)
    active = w > 0
    seen: set[int] = set()
    chosen: list[int] = []

    for _ in range(int(k)):
        quot = np.where(active, w / (1.0 + seats), -np.inf)
        picked = None
        # Pick the highest-quotient concept that still has an unselected candidate;
        # fall through to the next concept if the winner's list is exhausted.
        for _attempt in range(n_concepts):
            g = int(np.argmax(quot))
            if not np.isfinite(quot[g]):
                break
            while ptr[g] < n_cand and int(C[g, ptr[g]]) in seen:
                ptr[g] += 1
            if ptr[g] >= n_cand:
                quot[g] = -np.inf
                active[g] = False
                continue
            picked = (g, int(C[g, ptr[g]]))
            break
        if picked is None:
            break
        g, item = picked
        chosen.append(item)
        seen.add(item)
        ptr[g] += 1
        seats[g] += 1.0

    return np.asarray(chosen, dtype=int)


def dhondt_batch(per_concept_candidates, weights, k: int) -> list[np.ndarray]:
    """Batched :func:`dhondt` over users. ``per_concept_candidates`` is
    ``(batch, n_concepts, n_candidates)``, ``weights`` is ``(batch, n_concepts)``."""
    C = np.asarray(per_concept_candidates)
    W = np.asarray(weights, dtype=float)
    return [dhondt(C[b], W[b], k) for b in range(C.shape[0])]
