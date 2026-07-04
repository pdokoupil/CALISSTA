"""End-to-end CALISSTA with the reference torch models (needs `calissta[torch]`).

Trains a small ELSA backbone + a Top-k SAE on synthetic, genre-structured data,
fits user-based (UB) contrastive steering vectors, and calibrates — the full real
pipeline (unlike the toy identity `quickstart.py`).

This is *not* the paper reproduction (that needs ML25M + trained checkpoints from
OSF); it demonstrates the machinery end-to-end on data small enough to train in a
few seconds. Runs on CPU.
"""

import numpy as np
import torch

from calissta import CalisstaCalibrator, Concepts
from calissta.models import ELSA, ELSABackbone, SAEAdapter, TopKSAE, item_sparse_embeddings_ub
from calissta.steering import fit_steering_vectors


def synthetic_interactions(rng, n_users=800, n_items=60, n_genres=3):
    """Each user prefers one genre; interactions are mostly from that genre."""
    per = n_items // n_genres
    X = np.zeros((n_users, n_items), dtype=np.float32)
    for u in range(n_users):
        g = u % n_genres
        block = np.arange(g * per, (g + 1) * per)
        X[u, rng.choice(block, size=8, replace=False)] = 1.0          # in-genre
        X[u, rng.choice(n_items, size=2, replace=False)] = 1.0        # a little noise
    M = np.zeros((n_genres, n_items))
    for g in range(n_genres):
        M[g, g * per:(g + 1) * per] = 1.0
    return X, M


def train(model, data, epochs, lr, l1=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for i in range(0, len(data), 256):
            batch = data[i:i + 256]
            model.fit_step(opt, batch) if l1 is None else model.fit_step(opt, batch, l1)


def main() -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    X_np, M = synthetic_interactions(rng)
    X = torch.tensor(X_np)
    n_items = X.shape[1]

    elsa = ELSA(n_items, latent_dim=32)
    train(elsa, X, epochs=60, lr=5e-3)

    user_emb = elsa.encode(X).detach()
    sae = TopKSAE(user_emb.shape[1], code_dim=256, k=16)
    train(sae, user_emb, epochs=60, lr=1e-3, l1=1e-4)

    # UB contrastive steering vectors, then calibrate
    s_g = fit_steering_vectors(item_sparse_embeddings_ub(elsa, sae), M)
    concepts = Concepts(["action", "comedy", "drama"], M, s_g)
    cal = CalisstaCalibrator(ELSABackbone(elsa), SAEAdapter(sae), concepts)

    history = list(np.where(X_np[0] > 0)[0])          # a genre-0 user
    print("target D_u        ->  achieved concept mix over the top-10")
    for D in ([1, 0, 0], [0.6, 0.3, 0.1], [0.34, 0.33, 0.33]):
        rec = cal.recommend(history, target_distribution=D, alpha=0.7, k=10)
        mix = M[:, rec].sum(axis=1) / max(len(rec), 1)
        print(f"  {D}  ->  {np.round(mix, 2)}  (n={len(rec)})")


if __name__ == "__main__":
    main()
