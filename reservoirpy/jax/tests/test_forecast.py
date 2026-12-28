# Licence: MIT License
# Copyright: Xavier Hinaut (2018) <xavier.hinaut@inria.fr>

import numpy as np
import pytest
from numpy.testing import assert_allclose

from reservoirpy.jax import ESN
from reservoirpy.jax.nodes import NVAR, Ridge

from .test_compile import TracedNode, n_compilations

t = np.arange(301)[:, None]
SERIES = np.hstack([np.sin(0.2 * t), np.cos(0.31 * t)])
X, Y = SERIES[:-1], SERIES[1:]


MODELS = {
    "esn": lambda: ESN(units=50, ridge=1e-3, sr=0.9, seed=0),
    "feedback": lambda: ESN(units=50, ridge=1e-1, sr=0.5, feedback=True, seed=0),
    "input_to_readout": lambda: ESN(units=50, ridge=1e-3, sr=0.9, input_to_readout=True, seed=0),
    "nvar": lambda: NVAR(delay=2, order=2) >> Ridge(ridge=1e-3),
}


@pytest.mark.parametrize("name", MODELS)
def test_same_as_loop(name):
    model, expected_model = MODELS[name]().fit(X, Y), MODELS[name]().fit(X, Y)

    x, expected = Y[-1], []
    for _ in range(30):
        x = expected_model(x)
        expected.append(x)

    result = model.forecast(Y[-1], iters=30)
    assert result.shape == (30, 2)
    assert_allclose(result, expected, atol=1e-2)

    # the states are updated: forecasting can be continued
    for node, expected_node in zip(model.nodes, expected_model.nodes):
        assert_allclose(node.state["out"], expected_node.state["out"], atol=1e-2)
    assert_allclose(model.forecast(result[-1], iters=1)[0], expected_model(x), atol=1e-2)


def test_forecast_is_accurate():
    model = MODELS["esn"]().fit(X, Y, warmup=50)
    t = np.arange(301, 351)[:, None]
    expected = np.hstack([np.sin(0.2 * t), np.cos(0.31 * t)])
    assert_allclose(model.forecast(Y[-1], iters=50), expected, atol=0.1)


def test_errors():
    with pytest.raises(RuntimeError):
        MODELS["esn"]().forecast(X[0], iters=10)
    # output_dim != input_dim
    with pytest.raises(ValueError):
        MODELS["esn"]().fit(X, Y[:, :1]).forecast(X[0], iters=10)
    # x of the wrong dimension
    with pytest.raises(ValueError):
        MODELS["esn"]().fit(X, Y).forecast(X[0, :1], iters=10)
    with pytest.raises(ValueError):
        ESN(units=50, return_reservoir_activity=True, input_to_readout=True).fit(X, Y).forecast(X[0], iters=10)


def test_compiled_once():
    model = (TracedNode() >> Ridge(ridge=1e-3)).fit(X, Y)
    model.forecast(X[0], iters=10)
    assert n_compilations(lambda: model.fit(X, X).forecast(X[0], iters=10)) == 0
