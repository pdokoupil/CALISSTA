import numpy as np
import pytest

from calissta import steering


def _M(n_items=60, n_per=20):
    M = np.zeros((3, n_items))
    for c in range(3):
        M[c, c * n_per:(c + 1) * n_per] = 1.0
    return M


def test_history_proportions():
    M = _M()
    # history: 3 action items + 1 comedy item
    p = steering.history_proportions([0, 1, 2, 20], M)
    assert p == pytest.approx([0.75, 0.25, 0.0])


def test_history_proportions_empty_is_uniform():
    p = steering.history_proportions([], _M())
    assert p == pytest.approx([1 / 3, 1 / 3, 1 / 3])


def test_alpha_fixed_and_proportional():
    assert steering.alpha_per_concept(0.5, [1, 1, 1], [0.3, 0.3, 0.4], "fixed").tolist() == [0.5, 0.5, 0.5]
    prop = steering.alpha_per_concept(0.6, [6, 3, 1], None, "proportional")
    assert prop == pytest.approx([0.36, 0.18, 0.06])


def test_alpha_discounted_boosts_rare_concepts():
    # concept 0 dominant in history, concept 2 rare -> discounted steers 2 more than 0
    props = np.array([0.7, 0.2, 0.1])
    a = steering.alpha_per_concept(0.5, [1, 1, 1], props, "discounted", beta=0.5)
    assert a[2] > a[0]


def test_steer_convex_shapes_and_endpoints():
    e = np.array([1.0, 0.0, 0.0, 0.0])
    S = np.eye(3, 4)
    out = steering.steer(e, [0.0, 1.0, 0.5], S, mode="convex")
    assert out.shape == (3, 4)
    assert np.allclose(out[0], e)          # alpha 0 -> unchanged
    assert np.allclose(out[1], S[1])       # alpha 1 -> the steering vector


def test_fit_steering_vectors_is_contrastive_unit():
    rng = np.random.default_rng(0)
    A = rng.random((60, 16))
    M = _M()
    V = steering.fit_steering_vectors(A, M, orthogonalize=False)
    assert V.shape == (3, 16)
    # concept-0 direction = normalize(mean(items 0..19) - mean(items 20..59))
    v = A[:20].mean(axis=0) - A[20:].mean(axis=0)
    assert np.allclose(V[0], v / np.linalg.norm(v))
    assert np.allclose(np.linalg.norm(V, axis=1), 1.0)      # unit rows


def test_orthogonalize_matches_notebook_deflation():
    # reference: for each g, subtract projection onto every *other original* vector
    rng = np.random.default_rng(1)
    V = steering.fit_steering_vectors(rng.random((60, 16)), _M(), orthogonalize=False)
    O = steering.orthogonalize_vectors(V)
    ref = np.empty_like(V)
    for g in range(len(V)):
        v = V[g].copy()
        for b in range(len(V)):
            if b != g:
                v = v - np.dot(v, V[b]) * V[b]
        ref[g] = v / np.linalg.norm(v)
    assert np.allclose(O, ref)
    assert np.allclose(np.linalg.norm(O, axis=1), 1.0)      # unit rows


def test_unknown_modes_raise():
    with pytest.raises(ValueError):
        steering.alpha_per_concept(0.5, [1], [1], "nope")
    with pytest.raises(ValueError):
        steering.steer([1.0], [0.5], np.ones((1, 1)), mode="nope")
