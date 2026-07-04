"""Genre-calibration example on MovieLens-25M with the paper's checkpoints.

This *mimics* the paper's genre-calibration experiment on a sample of users. It is
**not** an exact reproduction — the user split, random seed, sample size, and target
distributions differ from the paper, and the numbers shift with the sample. For the
exact figures and full reproduction, use the OSF project (https://osf.io/8en5u).

What it shows: as the calibration strength ``alpha`` increases, Genre Exposure Error
(GEE) falls (better calibration) at a cost in relevance (nDCG@10) — the trade-off at
the heart of CALISSTA.

Needs, in a data dir, MovieLens-25M's ``ratings.csv`` + ``movies.csv`` (see
``download_ml25m.sh``) and a trained ELSA + Top-k SAE — the OSF checkpoints, or ones
you retrain with ``train_elsa.py`` / ``train_sae.py``.

    pip install "calissta[torch]" polars
    python examples/genre_calibration_ml25m.py --data-dir data/ML-25M \
        --elsa checkpoints/ELSA-1024-10977915.ckpt --sae checkpoints/TopKSAE-8192-a680418b.ckpt \
        --scenario editorial
"""

import argparse

import numpy as np
from _ml25m import genre_matrix, load_ml25m

from calissta import CalisstaCalibrator, Concepts
from calissta.metrics import genre_exposure_error, ndcg_at_k
from calissta.models import ELSABackbone, SAEAdapter, item_sparse_embeddings_ub, load_elsa, load_sae
from calissta.steering import fit_steering_vectors, history_proportions


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/ML-25M")
    p.add_argument("--elsa", default="checkpoints/ELSA-1024-10977915.ckpt")
    p.add_argument("--sae", default="checkpoints/TopKSAE-8192-a680418b.ckpt")
    p.add_argument("--n-users", type=int, default=300)
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.3, 0.6])
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--scenario", choices=["history", "editorial"], default="history",
                   help="target D_u from the user's history, or 3 random editorial genres (0.6/0.3/0.1)")
    args = p.parse_args()

    print("Loading models + data...")
    elsa, _ = load_elsa(args.elsa)
    sae, _ = load_sae(args.sae)
    csr, movie_ids = load_ml25m(args.data_dir)
    names, M = genre_matrix(args.data_dir, movie_ids)
    print(f"users={csr.shape[0]}, items={csr.shape[1]}, genres={len(names)}")

    print("Fitting UB contrastive steering vectors...")
    s_g = fit_steering_vectors(item_sparse_embeddings_ub(elsa, sae), M)
    cal = CalisstaCalibrator(ELSABackbone(elsa), SAEAdapter(sae), Concepts(names, M, s_g))

    rng = np.random.default_rng(42)
    users = rng.choice(csr.shape[0], size=min(args.n_users, csr.shape[0]), replace=False)

    print(f"\nEvaluating {len(users)} users  (GEE down = better calibration, nDCG@10 up = better relevance)")
    print(f"{'alpha':>6} | {'GEE':>8} | {'nDCG@10':>8}")
    for alpha in args.alphas:
        gees, ndcgs = [], []
        for u in users:
            items = csr[u].indices
            if items.size < 5:
                continue
            rng2 = np.random.default_rng(int(u))
            mask = rng2.random(items.size) < 0.2
            if mask.all() or (~mask).all():
                continue
            history, heldout = items[~mask], items[mask]
            if args.scenario == "history":
                D = history_proportions(history, M)                 # match the user's own mix
            else:
                D = np.zeros(len(names))                            # editorial: 3 random genres
                D[rng2.choice(len(names), 3, replace=False)] = [0.6, 0.3, 0.1]
            rec = cal.recommend(history, D, alpha=alpha, k=args.k)
            gees.append(genre_exposure_error(rec, D, M))
            rel = np.zeros(csr.shape[1]); rel[heldout] = 1.0
            ndcgs.append(ndcg_at_k(rec, rel, k=args.k))
        print(f"{alpha:>6.2f} | {np.mean(gees):>8.4f} | {np.mean(ndcgs):>8.4f}")


if __name__ == "__main__":
    main()
