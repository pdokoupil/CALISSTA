"""Load original CALISSTA checkpoints (OSF) into the clean reference models.

Because the reference models here use renamed parameters, the original state-dicts
need a small key remap. These loaders handle it, so the trained ELSA + SAE
checkpoints from the paper's OSF project (https://osf.io/8en5u) can be loaded
directly.
"""

from __future__ import annotations

import torch

from .elsa import ELSA
from .sae import L1SAE, SAE, TopKSAE

# original param name -> reference param name
_ELSA_KEYMAP = {"encoder": "item_factors"}
_SAE_KEYMAP = {
    "encoder_w": "enc_w",
    "encoder_b": "enc_b",
    "decoder_w": "dec_w",
    "decoder_b": "dec_b",
}


def _load(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    return ckpt["model_state_dict"], ckpt.get("job_cfg", {})


def load_elsa(checkpoint_path, device: str | torch.device = "cpu") -> tuple[ELSA, dict]:
    """Load an original ELSA checkpoint. Returns ``(model, config)``."""
    sd, cfg = _load(checkpoint_path, device)
    sd = {_ELSA_KEYMAP.get(k, k): v for k, v in sd.items()}
    w = sd["item_factors"]
    model = ELSA(w.shape[0], w.shape[1]).to(device)
    model.item_factors.data = w.to(device)
    model.eval()
    return model, cfg


def load_sae(checkpoint_path, device: str | torch.device = "cpu") -> tuple[SAE, dict]:
    """Load an original SAE checkpoint (Top-k or L1). Returns ``(model, config)``."""
    sd, cfg = _load(checkpoint_path, device)
    sd = {_SAE_KEYMAP.get(k, k): v for k, v in sd.items()}
    input_dim, code_dim = sd["enc_w"].shape
    loss = cfg.get("reconstruction_loss", "L2")
    if "k" in cfg and cfg.get("model_class", "") not in ("BasicSAE", "L1SAE"):
        model = TopKSAE(input_dim, code_dim, k=int(cfg["k"]), reconstruction=loss)
    else:
        model = L1SAE(input_dim, code_dim, reconstruction=loss)
    # strict=False: original MaskedTopKSAE checkpoints carry extra buffers we don't use.
    model.load_state_dict({k: v for k, v in sd.items() if k in dict(model.state_dict())}, strict=False)
    return model.to(device).eval(), cfg
