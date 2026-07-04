"""Reference sparse autoencoder (optional, needs the ``[torch]`` extra).

The SAE is **not** CALISSTA's contribution. This sparse-autoencoder-for-collaborative
-filtering implementation follows:

    Spišák, Peška, Škoda, Vančura, Alves. "From Knots to Knobs: Towards Steerable
    Collaborative Filtering Using Sparse Autoencoders." arXiv:2601.11182 (2026).

which builds on the k-sparse / Top-k autoencoder (Makhzani & Frey 2013; Gao et al.
2024). Please cite that work if you use these models. Below are clean-room
reimplementations of an L1 SAE and a Top-k SAE (per-row input standardization,
tied-shape encoder/decoder, unit-normalized decoder rows).
:class:`SAEAdapter` adapts a trained model to CALISSTA's
:class:`~calissta.interfaces.SparseAutoencoder` protocol (NumPy in/out).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_EPS = 1e-7


def _unit_rows(w: torch.Tensor) -> torch.Tensor:
    return w / (w.norm(dim=-1, keepdim=True) + 1e-8)


class SAE(nn.Module):
    """Base sparse autoencoder; subclasses define how the code is sparsified."""

    def __init__(self, input_dim: int, code_dim: int, reconstruction: str = "L2"):
        super().__init__()
        self.reconstruction = reconstruction
        self.enc_w = nn.Parameter(nn.init.kaiming_uniform_(torch.empty(input_dim, code_dim)))
        self.enc_b = nn.Parameter(torch.zeros(code_dim))
        self.dec_w = nn.Parameter(nn.init.kaiming_uniform_(torch.empty(code_dim, input_dim)))
        self.dec_b = nn.Parameter(torch.zeros(input_dim))
        self.renormalize()

    def sparsify(self, code: torch.Tensor) -> torch.Tensor:  # pragma: no cover - overridden
        raise NotImplementedError

    @torch.no_grad()
    def renormalize(self) -> None:
        self.dec_w.data = _unit_rows(self.dec_w.data)

    @staticmethod
    def _standardize(x: torch.Tensor):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True) + _EPS
        return (x - mean) / std, mean, std

    def encode(self, x: torch.Tensor):
        """Return ``(sparse_code, pre_activation, mean, std)``."""
        x_std, mean, std = self._standardize(x)
        pre = F.relu((x_std - self.dec_b) @ self.enc_w + self.enc_b)
        return self.sparsify(pre), pre, mean, std

    def decode(self, code: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return mean + (code @ self.dec_w + self.dec_b) * std

    def forward(self, x: torch.Tensor):
        code, pre, mean, std = self.encode(x)
        return self.decode(code, mean, std), code, pre, mean, std

    def training_loss(self, batch: torch.Tensor, l1_coef: float = 0.0) -> torch.Tensor:
        out, code, _pre, _m, _s = self(batch)
        if self.reconstruction == "cosine":
            rec = (1 - F.cosine_similarity(batch, out, dim=1)).mean()
        else:
            rec = (out - batch).pow(2).mean()
        return rec + l1_coef * code.abs().sum(-1).mean()

    def fit_step(self, optimizer, batch, l1_coef: float = 0.0) -> float:
        loss = self.training_loss(batch, l1_coef)
        optimizer.zero_grad()
        loss.backward()
        self.renormalize()
        optimizer.step()
        return float(loss.detach())


class L1SAE(SAE):
    """Sparsity from an L1 penalty only; the code passes through unchanged."""

    def sparsify(self, code: torch.Tensor) -> torch.Tensor:
        return code


class TopKSAE(SAE):
    """Keep only the ``k`` largest activations per row (k-sparse autoencoder)."""

    def __init__(self, input_dim: int, code_dim: int, k: int, reconstruction: str = "L2"):
        super().__init__(input_dim, code_dim, reconstruction)
        self.k = int(k)

    def sparsify(self, code: torch.Tensor) -> torch.Tensor:
        top = torch.topk(code, self.k, dim=-1)
        return torch.zeros_like(code).scatter(-1, top.indices, top.values)


class SAEAdapter:
    """Adapt a trained :class:`SAE` to the CALISSTA ``SparseAutoencoder`` protocol."""

    def __init__(self, sae: SAE, device: str | torch.device | None = None):
        self.sae = sae.eval()
        self.device = torch.device(device) if device is not None else next(sae.parameters()).device

    @torch.no_grad()
    def encode(self, dense):
        d = torch.as_tensor(np.asarray(dense), dtype=torch.float32, device=self.device)
        code, _pre, mean, std = self.sae.encode(d)
        return code.cpu().numpy(), (mean, std)          # context = (mean, std) tensors

    @torch.no_grad()
    def decode(self, sparse, context):
        mean, std = context
        s = torch.as_tensor(np.asarray(sparse), dtype=torch.float32, device=self.device)
        return self.sae.decode(s, mean, std).cpu().numpy()


# -- item sparse embeddings for fitting steering vectors ----------------------
@torch.no_grad()
def item_sparse_embeddings_ub(elsa, sae: SAE) -> np.ndarray:
    """User-based (UB) item embeddings: ELSA item factors projected through the SAE
    encoder (the source used in the paper's experiments)."""
    factors = elsa.item_factors
    pre = F.relu(factors @ sae.enc_w + sae.enc_b)
    return sae.sparsify(pre).cpu().numpy()


@torch.no_grad()
def item_sparse_embeddings_ib(elsa, sae: SAE, batch_size: int = 1024) -> np.ndarray:
    """Item-based (IB) item embeddings: one-hot items pushed through ELSA then the
    SAE (with the SAE's standardization), stacked over all items."""
    n_items = elsa.item_factors.shape[0]
    device = elsa.item_factors.device
    out = []
    for start in range(0, n_items, batch_size):
        onehot = torch.zeros(min(batch_size, n_items - start), n_items, device=device)
        for row, item in enumerate(range(start, min(start + batch_size, n_items))):
            onehot[row, item] = 1.0
        code, _pre, _m, _s = sae.encode(elsa.encode(onehot))
        out.append(code.cpu().numpy())
    return np.vstack(out)
