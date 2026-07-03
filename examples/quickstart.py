"""CALISSTA quickstart — calibrated recommendations on a toy setup. Pure NumPy, <1s.

Real use plugs in a trained backbone (e.g. ELSA) + SAE. Here we use trivial
identity models and hand-built steering vectors so you can *see* the calibration:
the recommended list's concept mix tracks the target distribution you ask for.
"""

import numpy as np

from calissta import CalisstaCalibrator, Concepts


# --- toy models: dense == sparse == item-space scores (identity everywhere) ---
class IdentityBackbone:
    def __init__(self, n_items):
        self.base = np.full(n_items, 0.5)          # a flat base preference

    def encode(self, history):
        return self.base.copy()                    # dense user embedding

    def decode(self, dense):
        return np.atleast_2d(dense)                # scores over items (per concept row)


class IdentitySAE:
    def encode(self, dense):
        return dense, None                         # sparse == dense

    def decode(self, sparse, context):
        return np.asarray(sparse)                  # (n_concepts, dim)


def main() -> None:
    n_items, n_per = 60, 20
    names = ["action", "comedy", "drama"]
    # item_matrix M: items 0-19 action, 20-39 comedy, 40-59 drama
    M = np.zeros((3, n_items))
    for c in range(3):
        M[c, c * n_per:(c + 1) * n_per] = 1.0
    steering_vectors = M.copy()                    # steering toward a concept boosts its items
    concepts = Concepts(names, M, steering_vectors)

    cal = CalisstaCalibrator(IdentityBackbone(n_items), IdentitySAE(), concepts)
    history = list(range(0, 5))                    # a few "action" items seen

    print("target D_u        ->  achieved concept mix over the top-10")
    for D in ([1, 0, 0], [0.6, 0.3, 0.1], [0.34, 0.33, 0.33]):
        rec = cal.recommend(history, target_distribution=D, alpha=0.9, k=10,
                            alpha_mapping="fixed")
        mix = M[:, rec].sum(axis=1) / len(rec)
        print(f"  {D}  ->  {np.round(mix, 2)}   items={rec.tolist()}")


if __name__ == "__main__":
    main()
