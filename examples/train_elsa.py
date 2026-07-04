"""Retrain the ELSA backbone on MovieLens-25M (the paper's config).

Alternative to downloading the checkpoint from OSF. Matches
``ELSA-1024-10977915.ckpt``: latent_dim=1024, lr=3e-4, 25 epochs, batch 1024,
seed 42. Saves a checkpoint that ``calissta.models.load_elsa`` reads directly.

    pip install "calissta[torch]" polars
    ./download_ml25m.sh                    # or point --data-dir at your ML25M
    python examples/train_elsa.py --data-dir data/ML-25M --out checkpoints/elsa.ckpt

Full training is heavy (all ML25M users). Use --epochs / --max-users to smoke-test.
"""

import argparse

import numpy as np
import torch
from _ml25m import load_ml25m, split_users

from calissta.models import ELSA


def batches(csr, user_idx, batch_size, device):
    for s in range(0, len(user_idx), batch_size):
        rows = csr[user_idx[s:s + batch_size]].toarray()
        yield torch.tensor(rows, device=device)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/ML-25M")
    p.add_argument("--out", default="checkpoints/elsa.ckpt")
    p.add_argument("--latent-dim", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-users", type=int, default=None, help="cap #train users (for quick smoke tests)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    csr, _ = load_ml25m(args.data_dir)
    train_idx, _, _ = split_users(csr.shape[0], seed=args.seed)
    if args.max_users:
        train_idx = train_idx[: args.max_users]
    print(f"items={csr.shape[1]}, train users={len(train_idx)}, device={device}")

    model = ELSA(csr.shape[1], args.latent_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.99))
    for epoch in range(args.epochs):
        np.random.shuffle(train_idx)
        losses = [model.fit_step(opt, b) for b in batches(csr, train_idx, args.batch_size, device)]
        print(f"epoch {epoch + 1}/{args.epochs}  loss={np.mean(losses):.5f}")

    cfg = {
        "model_class": "ELSA", "latent_dim": args.latent_dim, "lr": args.lr,
        "epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed,
        "val_user_ratio": 0.1, "test_user_ratio": 0.1, "target_interaction_ratio": 0.2,
    }
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "job_cfg": cfg, "epoch": args.epochs}, args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
