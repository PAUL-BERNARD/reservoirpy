# Licence: MIT License
# Copyright: Xavier Hinaut (2018) <xavier.hinaut@inria.fr>

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse
from numpy.testing import assert_allclose, assert_array_equal

from reservoirpy.jax.mat_gen import cluster, normal, small_world
from reservoirpy.jax.nodes import Reservoir
from reservoirpy.jax.sparse import ELL

rng = np.random.default_rng(0)


def random_matrix(rows, columns, density):
    return rng.normal(size=(rows, columns)) * (rng.uniform(size=(rows, columns)) < density)


ONE_FULL_ROW = np.zeros((6, 5))
ONE_FULL_ROW[2] = 1.0

MATRICES = {
    "random": random_matrix(20, 30, 0.2),
    "full": random_matrix(20, 30, 1.0),
    "one_full_row": ONE_FULL_ROW,
    "empty": np.zeros((6, 5)),
    "no_columns": np.zeros((6, 0)),
}


@pytest.fixture(params=MATRICES)
def dense(request):
    return MATRICES[request.param]


def ell(dense):
    return ELL.from_scipy_sparse(scipy.sparse.csr_array(dense))


def test_conversion(dense):
    W = ell(dense)
    assert W.shape == dense.shape
    assert W.width == (dense != 0).sum(axis=1).max()
    assert_allclose(W.todense(), dense, rtol=1e-6)
    assert_allclose(np.asarray(W), dense, rtol=1e-6)


@pytest.mark.parametrize("format", ["csr", "csc", "coo", "lil"])
def test_from_all_scipy_formats(format):
    dense = MATRICES["random"]
    assert_allclose(ELL.from_scipy_sparse(scipy.sparse.csr_array(dense).asformat(format)).todense(), dense, rtol=1e-6)


def test_duplicates_are_summed():
    coo = scipy.sparse.coo_array(([1.0, 2.0], ([0, 0], [1, 1])), shape=(2, 2))
    assert_array_equal(ELL.from_scipy_sparse(coo).todense(), [[0, 3], [0, 0]])


@pytest.mark.parametrize("asarray", [np.asarray, jnp.asarray])
def test_matmul(dense, asarray):
    W = ell(dense)
    rows, columns = dense.shape
    for shape in [(columns,), (columns, 4)]:
        x = rng.normal(size=shape)
        assert_allclose(W @ asarray(x), dense @ x, atol=1e-5)
    for shape in [(rows,), (4, rows)]:
        x = rng.normal(size=shape)
        assert_allclose(asarray(x) @ W, x @ dense, atol=1e-5)


def test_mul(dense):
    W = ell(dense)
    rows, columns = dense.shape
    for other in [2.0, rng.normal(size=(columns,)), rng.normal(size=(1, columns)), rng.normal(size=(rows, 1))]:
        assert_allclose((W * other).todense(), dense * other, atol=1e-5)
        assert_allclose((other * W).todense(), dense * other, atol=1e-5)
    other = rng.normal(size=(rows, columns))
    assert_allclose((W * jnp.asarray(other)).todense(), dense * other, atol=1e-5)


def test_wrong_shapes():
    W = ell(MATRICES["random"])  # (20, 30)
    with pytest.raises(ValueError):
        W @ jnp.ones((20,))
    with pytest.raises(ValueError):
        jnp.ones((30,)) @ W
    with pytest.raises(ValueError):
        W * jnp.ones((20,))


def test_padding_is_never_a_connection():
    # not even with non-finite values, or after an update of all the values
    W = ell(np.array([[0.0, 1.0], [1.0, 1.0]]))
    assert_array_equal(W @ jnp.array([jnp.nan, 1.0]), [1.0, jnp.nan])

    gradient = jax.grad(lambda W: jnp.sum(W @ jnp.array([2.0, 3.0])), allow_int=True)(W)
    assert_array_equal(gradient.values, [[3, 0], [2, 3]])


def test_transformations():
    dense = MATRICES["random"]
    W = ell(dense)
    x = rng.normal(size=(8, 30))
    assert_allclose(jax.jit(lambda W, x: W @ x)(W, x[0]), dense @ x[0], atol=1e-5)
    assert_allclose(jax.vmap(lambda x: W @ x)(jnp.asarray(x)), x @ dense.T, atol=1e-5)


@pytest.mark.parametrize("generator", [normal, small_world, cluster])
def test_mat_gen(generator):
    params = {normal: dict(connectivity=0.1), small_world: dict(), cluster: dict(cluster=4)}[generator]
    W = generator(40, 40, seed=0, **params)
    dense = np.asarray(W)
    assert W.shape == dense.shape == (40, 40)

    x = rng.normal(size=(20, 3))
    sparse_reservoir = Reservoir(W=W, seed=0)
    dense_reservoir = Reservoir(W=jnp.asarray(dense), seed=0)
    assert_allclose(sparse_reservoir.run(x), dense_reservoir.run(x), atol=1e-4)
