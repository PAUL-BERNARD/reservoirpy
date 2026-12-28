import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

import reservoirpy.jax.model as model_module
from reservoirpy.jax import ESN
from reservoirpy.jax.model import Model
from reservoirpy.jax.nodes import Reservoir, Ridge

rng = np.random.default_rng(1)
X = rng.normal(size=(103, 2))
Y = np.cumsum(X, axis=0) @ rng.normal(size=(2, 1)) / 10


def simple():
    return Reservoir(20, seed=1) >> Ridge(1e-1)


def input_to_readout():
    return ESN(units=20, ridge=1e-1, seed=1, input_to_readout=True)


def feedback():
    return ESN(units=20, ridge=1e-1, seed=1, feedback=True)


def delays():
    reservoir1, reservoir2, readout = Reservoir(20, seed=1), Reservoir(20, seed=2), Ridge(1e-1)
    return (reservoir1 >> reservoir2 >> readout) & (reservoir1 >> readout) & (reservoir1 << readout)


def two_readouts():
    readout1, readout2 = Ridge(1e-1), Ridge(1.0)
    readout1.name, readout2.name = "first", "second"
    return Reservoir(20, seed=1) >> readout1 >> Reservoir(10, seed=2) >> readout2


def spy(monkeypatch):
    calls = []
    original = Model._fit_by_chunks

    def _fit_by_chunks(self, *args):
        calls.append(args[-1])
        return original(self, *args)

    monkeypatch.setattr(Model, "_fit_by_chunks", _fit_by_chunks)
    return calls


@pytest.fixture
def x64():
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def trained(model):
    return [array for node in model.trainable_nodes for array in (node.Wout, node.bias)]


@pytest.mark.parametrize("create", [simple, input_to_readout, feedback, delays, two_readouts])
@pytest.mark.parametrize("warmup", [0, 5, 60])
@pytest.mark.parametrize("chunk_length", [1, 25, 102])
def test_same_as_fit(monkeypatch, x64, create, warmup, chunk_length):
    if chunk_length == 1 and warmup:
        pytest.skip("slow")
    expected = create().fit(X, Y, warmup=warmup)

    calls = spy(monkeypatch)
    monkeypatch.setattr(Model, "_fit_chunk_length", lambda self, x, y: chunk_length)
    model = create().fit(X, Y, warmup=warmup)
    assert calls == [chunk_length]

    for array, expected_array in zip(trained(model), trained(expected)):
        assert_allclose(array, expected_array, rtol=1e-6, atol=1e-9)
    # same final states: running the models afterwards gives the same results
    assert_allclose(model.run(X), expected.run(X), rtol=1e-6, atol=1e-9)


def test_nan_targets(monkeypatch):
    y = Y.copy()
    y[[3, 30, 31, 90]] = np.nan
    expected = simple().fit(X, y, warmup=5)
    monkeypatch.setattr(model_module, "MAX_FIT_MEMORY", 20 * 25 * 8)
    calls = spy(monkeypatch)
    model = simple().fit(X, y, warmup=5)
    assert len(calls) == 1
    assert not np.isnan(model.nodes[-1].Wout).any()
    for array, expected_array in zip(trained(model), trained(expected)):
        assert_allclose(array, expected_array, atol=1e-3)


def test_refit(monkeypatch):
    monkeypatch.setattr(model_module, "MAX_FIT_MEMORY", 20 * 25 * 8)
    model = simple().fit(X, Y)
    model.reset()
    first = trained(model)
    model.fit(X, 2 * Y)
    for array, expected_array in zip(trained(model), first):
        assert_allclose(array, 2 * expected_array, atol=1e-3)


def test_when_chunks_are_used(monkeypatch):
    calls = spy(monkeypatch)
    simple().fit(X, Y)
    assert not calls  # small enough

    monkeypatch.setattr(model_module, "MAX_FIT_MEMORY", 20 * 25 * jnp.ones(()).dtype.itemsize)
    simple().fit(X, Y)
    assert calls == [25]

    # not supported: processed as usual
    calls.clear()
    simple().fit([X, X], [Y, Y])
    (Reservoir(20) >> Ridge(1e-1, solver="qr")).fit(X, Y)
    with pytest.raises(Exception):
        simple().fit(X, np.concatenate((Y, Y)))
    assert not calls
