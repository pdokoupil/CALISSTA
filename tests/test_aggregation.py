import numpy as np
import pytest

from calissta.aggregation import dhondt, dhondt_batch


def _lists(n_concepts=3, n_cand=20):
    # concept c owns items [c*100 .. c*100+n_cand)
    return np.array([[c * 100 + j for j in range(n_cand)] for c in range(n_concepts)])


def test_proportional_composition():
    C = _lists()
    rec = dhondt(C, weights=[0.6, 0.3, 0.1], k=10)
    concept_of = {i: i // 100 for i in rec}
    counts = np.bincount([concept_of[i] for i in rec], minlength=3)
    assert counts.tolist() == [6, 3, 1]          # exact D'Hondt split for 10 seats


def test_single_concept():
    C = _lists()
    rec = dhondt(C, weights=[1, 0, 0], k=5)
    assert all(0 <= i < 100 for i in rec)         # all from concept 0
    assert len(set(rec.tolist())) == 5


def test_distinct_items_even_with_shared_candidates():
    # both concepts rank the same items -> must still be de-duplicated
    C = np.array([[1, 2, 3, 4], [1, 2, 3, 4]])
    rec = dhondt(C, weights=[0.5, 0.5], k=4)
    assert len(set(rec.tolist())) == len(rec)


def test_exhaustion_falls_through():
    # concept 0 has the weight but only 1 candidate; the rest must come from concept 1
    C = np.array([[7, 7, 7], [10, 11, 12]])
    rec = dhondt(C, weights=[0.9, 0.1], k=3)
    assert set(rec.tolist()) == {7, 10, 11}
    assert len(set(rec.tolist())) == 3


def test_batch():
    C = np.stack([_lists(), _lists()])
    out = dhondt_batch(C, np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]), k=4)
    assert len(out) == 2 and out[0].size == 4


def test_bad_shape():
    with pytest.raises(ValueError):
        dhondt(np.arange(10), [1.0], k=3)
