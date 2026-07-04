"""Torch-path tests for the reference models (skipped if torch isn't installed)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from calissta import CalisstaCalibrator, Concepts
from calissta.models import (
    ELSA,
    ELSABackbone,
    SAEAdapter,
    TopKSAE,
    item_sparse_embeddings_ib,
    item_sparse_embeddings_ub,
)
from calissta.steering import fit_steering_vectors


@pytest.fixture(scope="module")
def trained():
    torch.manual_seed(0)
    n_items = 30
    X = (torch.rand(200, n_items) > 0.8).float()
    elsa = ELSA(n_items, latent_dim=16)
    opt = torch.optim.Adam(elsa.parameters(), lr=5e-3)
    for _ in range(20):
        elsa.fit_step(opt, X)
    sae = TopKSAE(16, code_dim=64, k=8)
    emb = elsa.encode(X).detach()
    opt2 = torch.optim.Adam(sae.parameters(), lr=1e-3)
    for _ in range(20):
        sae.fit_step(opt2, emb, l1_coef=1e-4)
    return elsa, sae, n_items


def test_elsa_shapes_and_renorm(trained):
    elsa, _, n_items = trained
    elsa.renormalize()          # projects item-factor rows back onto the unit sphere
    assert torch.allclose(elsa.item_factors.norm(dim=-1), torch.ones(n_items), atol=1e-5)
    e = elsa.encode(torch.zeros(1, n_items))
    assert e.shape == (1, 16)


def test_topk_sae_is_k_sparse(trained):
    _, sae, _ = trained
    code, _pre, _m, _s = sae.encode(torch.rand(5, 16))
    assert (code != 0).sum(-1).max().item() <= 8


def test_item_embeddings_ub_ib_shapes(trained):
    elsa, sae, n_items = trained
    ub = item_sparse_embeddings_ub(elsa, sae)
    ib = item_sparse_embeddings_ib(elsa, sae)
    assert ub.shape == (n_items, 64) and ib.shape == (n_items, 64)


def test_end_to_end_calibrator_runs(trained):
    elsa, sae, n_items = trained
    per = n_items // 3
    M = np.zeros((3, n_items))
    for g in range(3):
        M[g, g * per:(g + 1) * per] = 1.0
    s_g = fit_steering_vectors(item_sparse_embeddings_ub(elsa, sae), M)
    cal = CalisstaCalibrator(ELSABackbone(elsa), SAEAdapter(sae), Concepts(["a", "b", "c"], M, s_g))
    rec = cal.recommend([0, 1, 2], target_distribution=[0.6, 0.3, 0.1], alpha=0.7, k=10)
    assert rec.size == 10
    assert len(set(rec.tolist())) == 10                 # distinct
    assert set(rec.tolist()).isdisjoint({0, 1, 2})      # seen excluded
