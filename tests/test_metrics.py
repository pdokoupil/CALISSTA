import numpy as np
import pytest

from calissta.metrics import genre_exposure_error, ndcg_at_k


def _M(n_items=60, n_per=20):
    M = np.zeros((3, n_items), dtype=bool)
    for c in range(3):
        M[c, c * n_per:(c + 1) * n_per] = True
    return M


def test_gee_zero_when_exposure_matches_target():
    M = _M()
    # 6 action, 3 comedy, 1 drama -> exposure 0.6/0.3/0.1
    topk = list(range(0, 6)) + list(range(20, 23)) + [40]
    assert genre_exposure_error(topk, [0.6, 0.3, 0.1], M) == pytest.approx(0.0)


def test_gee_only_over_targeted_concepts():
    M = _M()
    topk = list(range(0, 10))                     # all action
    # target only cares about action (1.0); achieved action exposure = 1.0 -> 0 error
    assert genre_exposure_error(topk, [1.0, 0.0, 0.0], M) == pytest.approx(0.0)


def test_gee_matches_reference_formula():
    rng = np.random.default_rng(0)
    M = _M()
    topk = rng.choice(60, 10, replace=False)
    target = np.array([0.6, 0.3, 0.1])
    present = M[:, topk].astype(float)
    achieved = present.mean(axis=1)
    goi = target > 0
    ref = np.mean(np.abs(target[goi] - achieved[goi]))
    assert genre_exposure_error(topk, target, M) == pytest.approx(ref)


def test_gee_ndcg_weighted_differs():
    M = _M()
    topk = [0, 20, 40, 1, 21, 41, 2, 22, 42, 3]   # interleaved
    flat = genre_exposure_error(topk, [0.6, 0.3, 0.1], M, ndcg_weighted=False)
    weighted = genre_exposure_error(topk, [0.6, 0.3, 0.1], M, ndcg_weighted=True)
    assert flat != weighted


def test_ndcg_perfect_and_partial():
    target = np.zeros(50)
    target[[3, 7, 9]] = 1.0
    assert ndcg_at_k([3, 7, 9, 0, 1], target, k=5) == pytest.approx(1.0)   # all relevant on top
    assert ndcg_at_k([0, 1, 3, 7, 9], target, k=5) < 1.0                   # relevant lower down


def test_ndcg_matches_manual():
    target = np.zeros(10)
    target[[1, 4]] = 1.0
    topk = [0, 1, 2, 4]                            # relevant at ranks 2 and 4
    disc = 1.0 / np.log2(np.arange(2, 6))
    dcg = disc[1] + disc[3]
    idcg = disc[0] + disc[1]
    assert ndcg_at_k(topk, target, k=4) == pytest.approx(dcg / idcg)


def test_ndcg_batch():
    target = np.zeros((2, 10))
    target[0, [1, 2]] = 1.0
    target[1, [5, 6]] = 1.0
    out = ndcg_at_k(np.array([[1, 2, 0, 3], [0, 1, 5, 6]]), target, k=4)
    assert out.shape == (2,) and out[0] > out[1]
