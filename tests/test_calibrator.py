import numpy as np
import pytest

from calissta import CalisstaCalibrator, Concepts


class IdentityBackbone:
    def __init__(self, n_items):
        self.base = np.full(n_items, 0.5)

    def encode(self, history):
        return self.base.copy()

    def decode(self, dense):
        return np.atleast_2d(dense)


class IdentitySAE:
    def encode(self, dense):
        return dense, None

    def decode(self, sparse, context):
        return np.asarray(sparse)


def _concepts(n_items=60, n_per=20):
    M = np.zeros((3, n_items))
    for c in range(3):
        M[c, c * n_per:(c + 1) * n_per] = 1.0
    return Concepts(["a", "b", "c"], M, M.copy())


def _cal():
    return CalisstaCalibrator(IdentityBackbone(60), IdentitySAE(), _concepts())


def test_composition_tracks_target():
    cal = _cal()
    M = cal.concepts.item_matrix
    rec = cal.recommend(range(5), [0.6, 0.3, 0.1], alpha=0.9, k=10, alpha_mapping="fixed")
    mix = M[:, rec].sum(axis=1) / len(rec)
    assert mix == pytest.approx([0.6, 0.3, 0.1])


def test_single_concept_target():
    cal = _cal()
    rec = cal.recommend([], [1, 0, 0], alpha=0.9, k=10, alpha_mapping="fixed")
    assert all(i < 20 for i in rec)                 # all concept-a items


def test_excludes_seen():
    cal = _cal()
    seen = list(range(5))
    rec = cal.recommend(seen, [1, 0, 0], alpha=0.9, k=10, alpha_mapping="fixed")
    assert set(seen).isdisjoint(rec.tolist())


def test_bad_target_length():
    with pytest.raises(ValueError):
        _cal().recommend([1, 2], [0.5, 0.5], k=5)   # 2 != 3 concepts
