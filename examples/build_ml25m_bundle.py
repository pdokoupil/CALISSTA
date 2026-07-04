"""Build a `from_pretrained` bundle for MovieLens-25M.

Fits the genre matrix + UB contrastive steering vectors from the trained models and
writes ``concepts.npz``. Put that next to the ELSA + SAE checkpoints in a directory
(or a Hugging Face model repo), and anyone can then do::

    from calissta import CalisstaCalibrator
    cal = CalisstaCalibrator.from_pretrained("path/to/bundle")   # or a HF repo id

Usage:
    python examples/build_ml25m_bundle.py --data-dir data/ML-25M \
        --elsa checkpoints/ELSA-1024-10977915.ckpt --sae checkpoints/TopKSAE-8192-a680418b.ckpt \
        --out bundle/
"""

import argparse
import os

from _ml25m import genre_matrix, load_ml25m

from calissta import Concepts
from calissta.models import item_sparse_embeddings_ub, load_elsa, load_sae
from calissta.steering import fit_steering_vectors


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/ML-25M")
    p.add_argument("--elsa", default="checkpoints/ELSA-1024-10977915.ckpt")
    p.add_argument("--sae", default="checkpoints/TopKSAE-8192-a680418b.ckpt")
    p.add_argument("--out", default="bundle")
    args = p.parse_args()

    elsa, _ = load_elsa(args.elsa)
    sae, _ = load_sae(args.sae)
    _, movie_ids = load_ml25m(args.data_dir)
    names, M = genre_matrix(args.data_dir, movie_ids)
    s_g = fit_steering_vectors(item_sparse_embeddings_ub(elsa, sae), M)

    os.makedirs(args.out, exist_ok=True)
    Concepts(names, M, s_g).save(os.path.join(args.out, "concepts.npz"))
    print(f"wrote {args.out}/concepts.npz  ({len(names)} concepts, {M.shape[1]} items)")
    print(f"Now place the ELSA + SAE .ckpt files in {args.out}/ (or a HF repo) and use "
          f"CalisstaCalibrator.from_pretrained('{args.out}').")


if __name__ == "__main__":
    main()
