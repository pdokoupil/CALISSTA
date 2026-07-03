"""Framework-agnostic top-k over item scores (NumPy or torch)."""

from __future__ import annotations

import numpy as np


def topk_indices(scores, k: int) -> np.ndarray:
    """Return the indices of the ``k`` highest scores, best-first, as a NumPy array.

    Accepts a NumPy array or a torch tensor (kept off the hard dependency list).
    """
    try:
        import torch

        if isinstance(scores, torch.Tensor):
            k = min(int(k), scores.shape[-1])
            return torch.topk(scores, k, dim=-1).indices.detach().cpu().numpy()
    except ImportError:  # pragma: no cover
        pass

    s = np.asarray(scores)
    k = min(int(k), s.shape[-1])
    idx = np.argpartition(-s, k - 1, axis=-1)[..., :k]
    order = np.argsort(-np.take_along_axis(s, idx, axis=-1), axis=-1)
    return np.take_along_axis(idx, order, axis=-1)
