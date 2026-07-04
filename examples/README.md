# CALISSTA examples

| Example | What it shows | Needs |
|---|---|---|
| `quickstart.py` | the pipeline on toy identity models | nothing (pure NumPy) |
| `train_and_calibrate.py` | full pipeline with trained ELSA + Top-k SAE on synthetic data | `calissta[torch]` |
| `genre_calibration_ml25m.py` | genre-calibration demo on MovieLens-25M (mimics the experiment) | `calissta[torch]`, `polars`, ML25M + checkpoints |
| `train_elsa.py` / `train_sae.py` | retrain the backbone / SAE with the paper's config | `calissta[torch]`, `polars`, ML25M |

## Genre-calibration example (ML25M)

This *mimics* the paper's genre-calibration experiment on a user subset — it is
**not** an exact reproduction (see [OSF](https://osf.io/8en5u)). The numbers below are
illustrative and shift with the sample/seed.

```bash
pip install "calissta[torch]" polars

# 1. Data
./download_ml25m.sh                       # -> data/ML-25M/{ratings.csv,movies.csv}

# 2. Models — EITHER download the checkpoints from OSF (https://osf.io/8en5u)
#    into ./checkpoints, OR retrain them (matches the OSF checkpoints' config):
python train_elsa.py --data-dir data/ML-25M --out checkpoints/elsa.ckpt
python train_sae.py  --data-dir data/ML-25M --elsa checkpoints/elsa.ckpt --out checkpoints/sae.ckpt

# 3. Run the example
python genre_calibration_ml25m.py --data-dir data/ML-25M \
    --elsa checkpoints/ELSA-1024-10977915.ckpt --sae checkpoints/TopKSAE-8192-a680418b.ckpt \
    --scenario editorial
```

Illustrative result (editorial scenario, 300-user sample, seed 42) — Genre Exposure
Error falls as calibration strength rises, at a relevance cost. Your run will differ,
and these are **not** the paper's figures (use OSF for those):

| alpha | GEE ↓ | nDCG@10 |
|---|---|---|
| 0.0 | 0.27 | 0.34 |
| 0.3 | 0.21 | 0.31 |
| 0.6 | 0.19 | 0.28 |
| 0.9 | 0.17 | 0.26 |

Notes:
- **Config = the OSF checkpoints.** `train_elsa.py` matches `ELSA-1024-*` (latent_dim
  1024, lr 3e-4, 25 epochs); `train_sae.py` matches `TopKSAE-8192-*` (code_dim 8192,
  k 64, l1_coef 3e-4, L2, lr 1e-4, 475 epochs). Config keys use this package's naming;
  the checkpoints load via `calissta.models.load_elsa` / `load_sae`.
- Full training is compute-heavy (all ML25M users); pass `--epochs` / `--max-users`
  to smoke-test. For exact paper numbers, use the OSF checkpoints.
- The `history` scenario (target = the user's own genre mix) shows a smaller effect —
  ELSA already recommends near the user's genres; `editorial` (arbitrary target genres)
  makes the calibration clearest.
