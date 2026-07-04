"""Checkpoint key-remap round-trips (torch-gated; no real checkpoints needed)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from calissta import CalisstaCalibrator, Concepts
from calissta.models import ELSA, TopKSAE, load_elsa, load_sae
from calissta.steering import fit_steering_vectors


def _save_original_style(tmp_path, state_dict, job_cfg, name):
    path = tmp_path / name
    torch.save({"model_state_dict": state_dict, "job_cfg": job_cfg, "epoch": 1}, path)
    return path


def test_load_elsa_remaps_encoder(tmp_path):
    elsa = ELSA(20, 8)
    original = {"encoder": elsa.item_factors.data.clone()}     # original param name
    path = _save_original_style(tmp_path, original, {"model_class": "ELSA"}, "elsa.ckpt")
    loaded, cfg = load_elsa(path)
    assert torch.allclose(loaded.item_factors, elsa.item_factors)
    assert cfg["model_class"] == "ELSA"


def test_load_sae_remaps_and_picks_topk(tmp_path):
    sae = TopKSAE(8, 32, k=4)
    original = {
        "encoder_w": sae.enc_w.data.clone(),
        "encoder_b": sae.enc_b.data.clone(),
        "decoder_w": sae.dec_w.data.clone(),
        "decoder_b": sae.dec_b.data.clone(),
    }
    path = _save_original_style(tmp_path, original, {"model_class": "TopKSAE", "k": 4}, "sae.ckpt")
    loaded, cfg = load_sae(path)
    assert isinstance(loaded, TopKSAE) and loaded.k == 4
    assert torch.allclose(loaded.enc_w, sae.enc_w)
    assert torch.allclose(loaded.dec_b, sae.dec_b)


def test_from_pretrained_roundtrip(tmp_path):
    n_items = 30
    elsa = ELSA(n_items, 16)
    sae = TopKSAE(16, 64, k=8)
    # a bundle: elsa/sae ckpts (our-format state dicts) + concepts.npz
    torch.save({"model_state_dict": elsa.state_dict(), "job_cfg": {"model_class": "ELSA"}},
               tmp_path / "elsa.ckpt")
    torch.save({"model_state_dict": sae.state_dict(), "job_cfg": {"model_class": "TopKSAE", "k": 8}},
               tmp_path / "sae.ckpt")
    M = np.zeros((3, n_items), dtype=bool)
    for c in range(3):
        M[c, c * 10:(c + 1) * 10] = True
    from calissta.models import item_sparse_embeddings_ub
    s_g = fit_steering_vectors(item_sparse_embeddings_ub(elsa, sae), M)
    Concepts(["a", "b", "c"], M, s_g).save(tmp_path / "concepts.npz")

    cal = CalisstaCalibrator.from_pretrained(tmp_path)
    rec = cal.recommend([0, 1, 2], target_distribution=[0.6, 0.3, 0.1], alpha=0.7, k=10)
    assert rec.size == 10 and len(set(rec.tolist())) == 10
