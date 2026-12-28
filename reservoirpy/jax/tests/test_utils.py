import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import reservoirpy as rpy
import reservoirpy.jax as rjx
from reservoirpy.jax.nodes import ridge as ridge_module
from reservoirpy.jax.utils import join_data, scan
from reservoirpy.utils.data_validation import filter_nan_targets


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
@pytest.mark.parametrize("timesteps", [1, 3, 4, 10])
def test_scan(monkeypatch, backend, timesteps):
    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    x = jnp.arange(timesteps, dtype=float)
    final, out = scan(lambda s, x: (s + x, s * x), 1.0, x)
    expected_final, expected_out = jax.lax.scan(lambda s, x: (s + x, s * x), 1.0, x)
    assert final == expected_final
    assert_array_equal(out, expected_out)


def test_filter_nan_targets_no_copy():
    x, y = jnp.ones((5, 2)), np.ones((5, 1))
    assert filter_nan_targets(x, y)[0] is x
    y[2] = np.nan
    x_filtered, y_filtered = filter_nan_targets(x, y)
    assert x_filtered.shape == (4, 2) and y_filtered.shape == (4, 1)


@pytest.mark.parametrize("fit_bias", [True, False])
@pytest.mark.parametrize("ridge", [0.0, 1e-2, 10])
def test_ridge_same_as_numpy(fit_bias, ridge):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 10)) + 1.0
    y = x @ rng.normal(size=(10, 2)) + 3.0
    expected = rpy.nodes.Ridge(ridge, fit_bias=fit_bias).fit(x, y)
    node = rjx.nodes.Ridge(ridge, fit_bias=fit_bias).fit(x, y)
    assert isinstance(node.Wout, jax.Array) and isinstance(node.bias, jax.Array)
    assert node.Wout.dtype == node.bias.dtype == jnp.ones(1).dtype
    assert_allclose(node.Wout, expected.Wout, atol=1e-3)
    assert_allclose(node.bias, expected.bias, atol=1e-3)


@pytest.mark.parametrize("fit_bias", [True, False])
def test_ridge_integers(fit_bias):
    x = np.random.default_rng(1).integers(0, 10, size=(100, 3))
    y = x @ np.array([[1], [2], [3]])
    for convert in (np.asarray, jnp.asarray):
        node = rjx.nodes.Ridge(1e-5, fit_bias=fit_bias).fit(convert(x), convert(y))
        assert_allclose(node.Wout, [[1], [2], [3]], atol=1e-2)


def test_ridge_worker_numpy():
    XXT, YXT, *_ = rjx.nodes.Ridge(input_dim=3).worker(np.ones((10, 3), dtype=np.float32), np.ones((10, 1)))
    assert isinstance(XXT, np.ndarray) and isinstance(YXT, np.ndarray)
    assert XXT.dtype == YXT.dtype == np.float32


def test_join_data():
    a, b = jnp.ones((5, 2)), np.zeros((5, 3))
    assert join_data(a) is a
    joined = join_data(a, b)
    assert isinstance(joined, jax.Array)
    assert_array_equal(joined, np.concatenate((a, b), axis=-1))
    assert [j.shape for j in join_data([a, a[:2]], [b, b[:2]])] == [(5, 5), (2, 5)]


@pytest.mark.parametrize("timesteps", [0, 1, 511, 512, 513, 2000])
def test_ridge_sums_on_gpu(timesteps):
    # also runs on CPU, where the GPU options are ignored
    rng = np.random.default_rng(1)
    x = rng.normal(size=(timesteps, 5)).astype(np.float32) + 1
    y = rng.normal(size=(timesteps, 2)).astype(np.float32)
    results = ridge_module._sums_by_blocks(x, y)
    for result, expected in zip(results, (x.T @ x, x.T @ y, x.sum(axis=0), y.sum(axis=0))):
        assert_allclose(result, expected, rtol=1e-4, atol=1e-2)


def test_ridge_gpu_fallback(monkeypatch):
    def out_of_memory(x, y):
        raise RuntimeError("RESOURCE_EXHAUSTED")

    x, y = np.random.default_rng(1).normal(size=(100, 3)), np.ones((100, 1))
    expected = rjx.nodes.Ridge(1e-2).fit(jnp.asarray(x), y)
    monkeypatch.setattr(ridge_module, "_is_float32_on_gpu", lambda x: True)
    monkeypatch.setattr(ridge_module, "_sums_on_gpu", out_of_memory)
    with pytest.warns(UserWarning, match="using the CPU"):
        node = rjx.nodes.Ridge(1e-2).fit(jnp.asarray(x), y)
    assert_allclose(node.Wout, expected.Wout, atol=1e-4)


@pytest.mark.parametrize("warmup", [0, 7])
@pytest.mark.parametrize("nan", [False, True])
def test_ridge_3d_same_as_list(warmup, nan):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, 50, 3))
    y = x @ rng.normal(size=(3, 2)) + rng.normal(size=(4, 50, 2))
    if nan:
        y[1, 3] = np.nan
    expected = rjx.nodes.Ridge(1e-2).fit(list(x), list(y), warmup=warmup)
    node = rjx.nodes.Ridge(1e-2).fit(jnp.asarray(x), jnp.asarray(y), warmup=warmup)
    assert_allclose(node.Wout, expected.Wout, atol=1e-4)
    assert_allclose(node.bias, expected.bias, atol=1e-4)
