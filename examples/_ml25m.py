"""Shared MovieLens-25M helpers for the CALISSTA examples (needs `polars`).

Preprocessing matches the paper's pipeline: keep ratings >= 4 as positive implicit
feedback, drop users with < 5 interactions, and assign item columns in order of
first appearance (so genres and trained models align to the same item order).
"""

from __future__ import annotations

import numpy as np


def load_ml25m(data_dir: str):
    """Return ``(user×item CSR, movieId-per-column)`` for MovieLens-25M."""
    import pandas as pd
    import polars as pl
    import scipy.sparse as sp

    df = (
        pl.scan_csv(f"{data_dir}/ratings.csv")
        .rename({"userId": "user_id", "movieId": "item_id", "rating": "value"})
        .select(["user_id", "item_id", "value"])
        .filter(pl.col("value") >= 4.0)
        .collect()
    )
    keep = df["user_id"].value_counts().filter(pl.col("count") >= 5)["user_id"]
    df = df.filter(df["user_id"].is_in(keep))
    u_codes, _ = pd.factorize(df["user_id"].to_numpy())
    i_codes, movie_ids = pd.factorize(df["item_id"].to_numpy())          # first-appearance order
    csr = sp.coo_matrix(
        (np.ones(len(df), np.float32), (u_codes, i_codes)),
        shape=(u_codes.max() + 1, i_codes.max() + 1),
    ).tocsr()
    return csr, np.asarray(movie_ids, dtype=np.int64)


def genre_matrix(data_dir: str, movie_ids):
    """``(n_genres, n_items)`` boolean membership aligned to the model's item order."""
    import polars as pl

    movies = pl.read_csv(f"{data_dir}/movies.csv")
    by_id = {int(m): g for m, g in zip(movies["movieId"], movies["genres"])}
    per_item = [
        [] if by_id.get(int(mid), "(no genres listed)") == "(no genres listed)"
        else by_id[int(mid)].split("|")
        for mid in movie_ids
    ]
    names = sorted({g for gs in per_item for g in gs})
    idx = {g: i for i, g in enumerate(names)}
    M = np.zeros((len(names), len(movie_ids)), dtype=bool)
    for item, gs in enumerate(per_item):
        for g in gs:
            M[idx[g], item] = True
    return names, M


def split_users(n_users: int, val_ratio: float = 0.1, test_ratio: float = 0.1, seed: int = 42):
    """Strong-generalization user split → (train_idx, val_idx, test_idx)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_users)
    n_test = int(test_ratio * n_users)
    n_val = int(val_ratio * n_users)
    return perm[n_val + n_test:], perm[n_test:n_val + n_test], perm[:n_test]
