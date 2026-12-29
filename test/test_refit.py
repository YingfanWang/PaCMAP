"""Refitting an estimator must not depend on what it was fitted on before."""
import numpy as np
import pytest
from sklearn.base import clone

import pacmap

ESTIMATORS = [pacmap.PaCMAP, pacmap.LocalMAP]


def data(n, seed):
    return np.random.RandomState(seed).normal(size=(n, 5)).astype(np.float32)


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("n_second", [50, 200, 400])
@pytest.mark.parametrize("cloned", [False, True])
def test_refit_matches_fresh_fit(estimator, n_second, cloned):
    X = data(n_second, 1)
    fresh = estimator(random_state=0).fit(X)
    refit = estimator(random_state=0).fit(data(200, 0))
    if cloned:
        refit = clone(refit)
    refit.fit(X)
    np.testing.assert_array_equal(refit.pair_neighbors_, fresh.pair_neighbors_)
    np.testing.assert_array_equal(refit.pair_MN_, fresh.pair_MN_)
    assert np.all(np.isfinite(refit.embedding_))


def test_constructor_params_survive_fit():
    pm = pacmap.PaCMAP(n_neighbors=10).fit(data(12, 0))
    assert pm.n_neighbors == 10 and pm.n_neighbors_ < 10
    assert pm.pair_neighbors is None
    assert pm.fit(data(200, 0)).n_neighbors_ == 10


def test_changed_n_neighbors_takes_effect():
    X = data(200, 0)
    pm = pacmap.PaCMAP(n_neighbors=10).fit(X)
    pm.set_params(n_neighbors=20).fit(X)
    assert pm.pair_neighbors_.shape == (200 * 20, 2)


def test_refit_replaces_tree():
    pm = pacmap.PaCMAP(save_tree=True).fit(data(200, 0))
    old = pm.tree
    assert pm.fit(data(200, 1)).tree is not old


def test_explicit_pair_reuse():
    X = data(200, 0)
    first = pacmap.PaCMAP().fit(X)
    pairs = dict(pair_neighbors=first.pair_neighbors_, pair_MN=first.pair_MN_, pair_FP=first.pair_FP_)
    second = pacmap.PaCMAP(lr=0.5, **pairs).fit(X)
    np.testing.assert_array_equal(second.pair_FP_, first.pair_FP_)
    with pytest.raises(ValueError, match="outside"):
        pacmap.PaCMAP(**pairs).fit(data(50, 0))
