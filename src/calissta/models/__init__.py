"""Reference torch models (optional — ``pip install calissta[torch]``).

These are convenient stand-ins so you can run CALISSTA on real data without
wiring up your own backbone/SAE. Neither is CALISSTA's contribution:

- :class:`ELSA` — the Efficient/Scalable Linear Shallow Autoencoder backbone
  (Vančura et al., RecSys 2022). Cite it if you use it.
- :class:`L1SAE` / :class:`TopKSAE` — sparse autoencoders for collaborative
  filtering following Spišák et al., "From Knots to Knobs" (arXiv:2601.11182, 2026),
  building on the k-sparse autoencoder (Makhzani & Frey 2013; Gao et al. 2024).
  Cite that work.

The ``*Backbone`` / ``*Adapter`` classes implement CALISSTA's protocols.
"""

from .elsa import ELSA, ELSABackbone
from .pretrained import load_elsa, load_sae
from .sae import (
    SAE,
    L1SAE,
    SAEAdapter,
    TopKSAE,
    item_sparse_embeddings_ib,
    item_sparse_embeddings_ub,
)

__all__ = [
    "ELSA",
    "ELSABackbone",
    "SAE",
    "L1SAE",
    "TopKSAE",
    "SAEAdapter",
    "item_sparse_embeddings_ub",
    "item_sparse_embeddings_ib",
    "load_elsa",
    "load_sae",
]
