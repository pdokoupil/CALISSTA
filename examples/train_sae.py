"""Retrain the Top-k SAE on the ELSA user embeddings (the paper's config).

Alternative to downloading the checkpoint from OSF. Matches
``TopKSAE-8192-a680418b.ckpt``: code_dim=8192, k=64, l1_coef=3e-4, L2 loss,
lr=1e-4, 475 epochs, seed 42. Needs a trained ELSA (OSF or ``train_elsa.py``).
Saves a checkpoint that ``calissta.models.load_sae`` reads directly.

    python examples/train_sae.py --data-dir data/ML-25M \
        --elsa checkpoints/ELSA-1024-10977915.ckpt --out checkpoints/sae.ckpt

Full training is heavy (475 epochs). Use --epochs / --max-users to smoke-test.
"""

import argparse
import os

import numpy as np
import torch
from _ml25m import load_ml25m, split_users

from calissta.models import TopKSAE, load_elsa


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/ML-25M")
    p.add_argument("--elsa", default="checkpoints/ELSA-1024-10977915.ckpt")
    p.add_argument("--out", default="checkpoints/sae.ckpt")
    p.add_argument("--code-dim", type=int, default=8192)
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--l1-coef", type=float, default=3e-4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=475)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-users", type=int, default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    elsa, _ = load_elsa(args.elsa, device)
    csr, _ = load_ml25m(args.data_dir)
    train_idx, _, _ = split_users(csr.shape[0], seed=args.seed)
    if args.max_users:
        train_idx = train_idx[: args.max_users]

    # SAE trains on the ELSA user embeddings, precomputed once.
    print(f"computing ELSA embeddings for {len(train_idx)} users...")
    with torch.no_grad():
        emb = torch.cat([
            elsa.encode(torch.tensor(csr[train_idx[s:s + args.batch_size]].toarray(), device=device))
            for s in range(0, len(train_idx), args.batch_size)
        ])
    print(f"embeddings={tuple(emb.shape)}, device={device}")

    sae = TopKSAE(emb.shape[1], args.code_dim, k=args.k, reconstruction="L2").to(device)
    opt = torch.optim.Adam(sae.parameters(), lr=args.lr, betas=(0.9, 0.99))
    for epoch in range(args.epochs):
        perm = torch.randperm(emb.shape[0])
        losses = [sae.fit_step(opt, emb[perm[s:s + args.batch_size]], args.l1_coef)
                  for s in range(0, emb.shape[0], args.batch_size)]
        if epoch % 25 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch + 1}/{args.epochs}  loss={np.mean(losses):.5f}")

    cfg = {
        "model_class": "TopKSAE", "code_dim": args.code_dim, "k": args.k,
        "l1_coef": args.l1_coef, "reconstruction_loss": "L2", "lr": args.lr,
        "epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed,
        "pretrained_elsa": os.path.basename(args.elsa),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"model_state_dict": sae.state_dict(), "job_cfg": cfg, "epoch": args.epochs}, args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
