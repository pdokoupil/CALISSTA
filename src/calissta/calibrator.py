"""CALISSTA: calibrated candidate retrieval by SAE steering + top-k aggregation.

Ties the pieces together (Algorithm 1): encode the user, steer the sparse
embedding toward each target concept, decode each into a per-concept candidate
list, and D'Hondt-aggregate those lists into a final calibrated recommendation.

The heavy models (backbone, SAE) are yours to bring — see
:mod:`calissta.interfaces`. Everything here is framework-agnostic and operates on
array-likes, converting to NumPy at the boundaries.
"""

from __future__ import annotations

import numpy as np

from . import steering
from ._topk import topk_indices
from .aggregation import dhondt
from .interfaces import Backbone, Concepts, SparseAutoencoder

_NEG_INF = -1e30


class CalisstaCalibrator:
    """Produce calibrated recommendations for a user.

    Parameters
    ----------
    backbone : a :class:`~calissta.interfaces.Backbone` (e.g. ELSA).
    sae : a :class:`~calissta.interfaces.SparseAutoencoder` hooked onto it.
    concepts : the dataset's :class:`~calissta.interfaces.Concepts`.
    beta : discount slope for the ``"discounted"`` alpha mapping (paper: 0.5).
    """

    def __init__(self, backbone: Backbone, sae: SparseAutoencoder, concepts: Concepts, beta: float = 0.5) -> None:
        self.backbone = backbone
        self.sae = sae
        self.concepts = concepts
        self.beta = float(beta)

    @classmethod
    def from_pretrained(cls, source, device: str = "cpu", beta: float = 0.5) -> "CalisstaCalibrator":
        """Build a ready calibrator from a bundle (needs ``calissta[torch]``).

        ``source`` is a local directory (or a Hugging Face Hub repo id) containing
        an ELSA checkpoint (``*elsa*.ckpt``), an SAE checkpoint (``*sae*.ckpt``), and
        a ``concepts.npz`` (from :meth:`Concepts.save` — names, item matrix, fitted
        steering vectors). Returns a :class:`CalisstaCalibrator` wired to the
        reference ELSA backbone + SAE.
        """
        from pathlib import Path

        from .models import ELSABackbone, SAEAdapter, load_elsa, load_sae

        p = Path(source)
        if not p.is_dir():
            from huggingface_hub import snapshot_download

            p = Path(snapshot_download(repo_id=str(source)))

        def _find(tag: str) -> Path:
            hits = [f for f in p.iterdir() if f.suffix == ".ckpt" and tag in f.name.lower()]
            if not hits:
                raise FileNotFoundError(f"no '*{tag}*.ckpt' checkpoint in {p}")
            return hits[0]

        elsa, _ = load_elsa(_find("elsa"), device)
        sae, _ = load_sae(_find("sae"), device)
        concepts = Concepts.load(p / "concepts.npz")
        return cls(ELSABackbone(elsa, device), SAEAdapter(sae, device), concepts, beta=beta)

    def recommend(
        self,
        history,
        target_distribution,
        alpha: float = 0.5,
        k: int = 10,
        n_candidates: int | None = None,
        alpha_mapping: str = "discounted",
        steer_mode: str = "direction",
        exclude_seen: bool = True,
    ) -> np.ndarray:
        """Recommend a calibrated top-``k`` list for one user.

        Parameters
        ----------
        history : 1-D array-like of the user's interacted item indices.
        target_distribution : ``D_u`` over concepts, shape ``(n_concepts,)``
            (need not sum to 1; only relative sizes and which are > 0 matter).
        alpha : global calibration strength in [0, 1].
        k : recommendation length.
        n_candidates : per-concept candidate-list length (default: ``min(n_items, 100)``).
        alpha_mapping : see :data:`calissta.steering.ALPHA_MAPPINGS`.
        steer_mode : see :data:`calissta.steering.STEER_MODES`.
        exclude_seen : mask the user's history items out of the results.

        Returns
        -------
        np.ndarray of up to ``k`` recommended item indices, in selection order.
        """
        hist = np.asarray(list(history), dtype=int)
        D = np.asarray(target_distribution, dtype=float)
        cons = self.concepts
        if D.shape[0] != cons.n_concepts:
            raise ValueError(f"target_distribution has {D.shape[0]} entries but {cons.n_concepts} concepts.")
        n_candidates = int(n_candidates or min(cons.n_items, 100))

        # 1) encode user -> dense -> sparse
        dense = self.backbone.encode(hist)
        sparse, context = self.sae.encode(dense)

        # 2) per-concept steering strength
        props = steering.history_proportions(hist, cons.item_matrix)
        alpha_vec = steering.alpha_per_concept(alpha, D, props, mapping=alpha_mapping, beta=self.beta)

        # 3) steer -> decode -> item scores, one row per concept
        steered = steering.steer(sparse, alpha_vec, cons.steering_vectors, mode=steer_mode)
        dense_g = self.sae.decode(steered, context)
        scores = np.asarray(self.backbone.decode(dense_g), dtype=float)
        if scores.ndim != 2 or scores.shape[0] != cons.n_concepts:
            raise ValueError(
                f"backbone.decode must return (n_concepts, n_items); got {scores.shape}."
            )

        # 4) per-concept candidate lists (mask seen), then D'Hondt aggregate by D_u
        if exclude_seen and hist.size:
            scores[:, hist] = _NEG_INF
        per_concept = topk_indices(scores, n_candidates)
        return dhondt(per_concept, D, k)
