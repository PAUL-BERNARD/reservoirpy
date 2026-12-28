# Licence: MIT License
# Copyright: Xavier Hinaut (2018) <xavier.hinaut@inria.fr>
"""
Running several timeseries at once must give the same results as running them one by one, from the same state.
"""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from reservoirpy.jax import ESN
from reservoirpy.jax.nodes import NVAR, Input, Reservoir, Ridge

from .test_compile import TracedNode, n_compilations

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(4, 30, 3)), rng.normal(size=(4, 30, 2))

SERIES = {
    "array": X,
    "single": X[:1],
    "list": list(X),
    "different_lengths": [X[0], X[1][:10], X[2][:20]],
}


NODES = {
    "reservoir": lambda: Reservoir(20, seed=0),
    "nvar": lambda: NVAR(delay=2, order=2),
    "esn": lambda: ESN(units=20, ridge=1e-2, seed=0).fit(X, Y),
    "esn_feedback": lambda: ESN(units=20, ridge=1e-2, sr=0.5, feedback=True, seed=0).fit(X[0], Y[0]),
}


@pytest.mark.parametrize("name", NODES)
@pytest.mark.parametrize("series", SERIES)
def test_same_as_one_by_one(name, series):
    x = SERIES[series]
    node = NODES[name]()

    result = node.run(x)

    assert isinstance(result, list) == isinstance(x, list)
    assert len(result) == len(x)
    for x_ts, result_ts in zip(x, result):
        expected_node = NODES[name]()
        assert_allclose(result_ts, expected_node.run(x_ts), atol=1e-4)

    # the state kept is the one of the last timeseries
    for n, expected in zip(getattr(node, "nodes", [node]), getattr(expected_node, "nodes", [expected_node])):
        for key in expected.state:
            assert_allclose(n.state[key], expected.state[key], atol=1e-4)
    if hasattr(node, "nodes"):
        for buffer, expected in zip(node.feedback_buffers.values(), expected_node.feedback_buffers.values()):
            assert_allclose(buffer, expected, atol=1e-4)


def test_multiple_inputs_and_outputs():
    source1, source2 = Input(name="s1"), Input(name="s2")
    res1, res2 = Reservoir(10, name="res1", seed=1), Reservoir(15, name="res2", seed=2)
    model = [source1, source2] >> res1 & [source1, source2] >> res2

    results = model.run({"s1": X, "s2": Y})
    assert results["res1"].shape == (4, 30, 10)
    assert results["res2"].shape == (4, 30, 15)

    model.reset()
    result = model.run({"s1": X[0], "s2": Y[0]})
    assert_allclose(results["res1"][0], result["res1"], atol=1e-5)
    assert_allclose(results["res2"][0], result["res2"], atol=1e-5)


def test_inconsistent_number_of_series():
    model = [Input(name="s1"), Input(name="s2")] >> Reservoir(10)
    with pytest.raises(ValueError):
        model.run({"s1": X, "s2": Y[:2]})


def test_compiled_once():
    model = TracedNode() >> Ridge(ridge=1e-3)
    model.fit(X, Y)
    single = n_compilations(lambda: model.run(X[0]))
    assert n_compilations(lambda: model.run(X)) <= single
    assert n_compilations(lambda: model.run(list(X))) == 0
