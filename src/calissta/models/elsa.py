"""Reference ELSA backbone (optional, needs the ``[torch]`` extra).

ELSA (Efficient/Scalable Linear Shallow Autoencoder) is **not** part of CALISSTA —
it is one convenient recommendation backbone to demonstrate it on. Please cite the
ELSA paper if you use this model:

    Vančura, Alves, Kordík. "Scalable Linear Shallow Autoencoder for Collaborative
    Filtering." RecSys 2022. https://doi.org/10.1145/3523227.3551482

This is a clean-room reimplementation (single shared item-factor matrix with
unit-normalized rows; the recommendation score is the ReLU'd reconstruction
residual). :class:`ELSABackbone` adapts a trained model to CALISSTA's
:class:`~calissta.interfaces.Backbone` protocol (NumPy in/out).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

_EPS = 1e-8


def _unit_rows(w: torch.Tensor) -> torch.Tensor:
    return w / (w.norm(dim=-1, keepdim=True) + _EPS)


class ELSA(nn.Module):
    """Linear shallow autoencoder with a single tied, row-normalized item matrix."""

    def __init__(self, n_items: int, latent_dim: int):
        super().__init__()
        self.item_factors = nn.Parameter(
            nn.init.kaiming_uniform_(torch.empty(n_items, latent_dim))
        )
        self.renormalize()

    @torch.no_grad()
    def renormalize(self) -> None:
        self.item_factors.data = _unit_rows(self.item_factors.data)

    def encode(self, interactions: torch.Tensor) -> torch.Tensor:
        return interactions @ self.item_factors

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return latent @ self.item_factors.T

    def score(self, interactions: torch.Tensor) -> torch.Tensor:
        """Recommendation scores: ReLU of the reconstruction minus the input."""
        recon = self.decode(self.encode(interactions))
        return torch.relu(recon - interactions)

    def forward(self, interactions: torch.Tensor) -> torch.Tensor:
        return self.score(interactions)

    def training_loss(self, batch: torch.Tensor) -> torch.Tensor:
        pred = _unit_rows(self.score(batch))
        target = _unit_rows(batch)
        return (pred - target).pow(2).sum(-1).mean()

    def fit_step(self, optimizer: torch.optim.Optimizer, batch: torch.Tensor) -> float:
        loss = self.training_loss(batch)
        optimizer.zero_grad()
        loss.backward()
        self.renormalize()
        optimizer.step()
        return float(loss.detach())


class ELSABackbone:
    """Adapt a trained :class:`ELSA` to the CALISSTA ``Backbone`` protocol.

    ``encode`` takes the user's interacted item indices and remembers the user's
    interaction vector so that ``decode`` can apply ELSA's ``ReLU(reconstruction −
    interactions)`` scoring (the ``− interactions`` residual only affects already-seen
    items, which CALISSTA masks anyway, but this keeps scoring faithful).
    """

    def __init__(self, elsa: ELSA, device: str | torch.device | None = None):
        self.elsa = elsa.eval()
        self.device = torch.device(device) if device is not None else next(elsa.parameters()).device
        self.n_items = self.elsa.item_factors.shape[0]
        self._interactions: torch.Tensor | None = None

    @torch.no_grad()
    def encode(self, history) -> np.ndarray:
        x = torch.zeros(1, self.n_items, device=self.device)
        h = torch.as_tensor(np.asarray(list(history), dtype=np.int64), device=self.device)
        if h.numel():
            x[0, h] = 1.0
        self._interactions = x
        return self.elsa.encode(x).cpu().numpy()

    @torch.no_grad()
    def decode(self, dense) -> np.ndarray:
        d = torch.as_tensor(np.asarray(dense), dtype=torch.float32, device=self.device)
        recon = self.elsa.decode(d)
        if self._interactions is not None:
            recon = recon - self._interactions          # broadcast over concept rows
        return torch.relu(recon).cpu().numpy()
