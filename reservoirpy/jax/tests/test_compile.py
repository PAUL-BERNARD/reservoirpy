# Licence: MIT License
# Copyright: Xavier Hinaut (2018) <xavier.hinaut@inria.fr>
"""
Compiled methods must follow the changes made on the nodes, without compiling again more than necessary.
"""
import gc
import weakref

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

import reservoirpy as rpy
import reservoirpy.jax as rjx
from reservoirpy.jax.nodes import LMS, RLS, Reservoir, Ridge

from .dummy_nodes import PlusNode

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(200, 3)), rng.normal(size=(200, 2))
Y_OTHER = 5 * rng.normal(size=(200, 2)) + 3


class TracedNode(PlusNode):
    """Counts how many times it is compiled: Python side effects only happen at that time."""

    n_compilations = 0

    def _step(self, state, x):
        TracedNode.n_compilations += 1
        return super()._step(state, x)


def n_compilations(func):
    before = TracedNode.n_compilations
    func()
    return TracedNode.n_compilations - before


@pytest.mark.parametrize("feedback", [False, True])
@pytest.mark.parametrize("input_to_readout", [False, True])
def test_esn_refit(feedback, input_to_readout):
    params = dict(units=50, ridge=1e-2, sr=0.5, feedback=feedback, input_to_readout=input_to_readout, seed=0)
    numpy_esn, jax_esn = rpy.ESN(**params), rjx.ESN(**params)

    for y in (Y, Y_OTHER):
        for esn in (numpy_esn, jax_esn):
            if esn.initialized:
                esn.reset()
            esn.fit(X, y)
            esn.reset()
        # one timestep then a whole timeseries: they are compiled separately
        # (high tolerance: Jax uses float32 by default, and feedback amplifies the errors)
        assert_allclose(jax_esn.step(X[0]), numpy_esn.step(X[0]), atol=5e-2)
        assert_allclose(jax_esn.run(X[:20]), numpy_esn.run(X[:20]), atol=5e-2)


@pytest.mark.parametrize("cls", [Ridge, LMS, RLS])
def test_node_step_after_refit(cls):
    node = cls()
    for y in (Y, Y_OTHER):
        node.fit(X, y)
        assert_allclose(node.step(X[0]), X[0] @ node.Wout + node.bias, rtol=1e-5)


def test_changing_a_parameter():
    reservoir = Reservoir(50, lr=0.9, seed=0)
    reservoir.run(X)

    reservoir.lr = 0.1
    reservoir.reset()
    expected = Reservoir(50, lr=0.1, seed=0)
    assert_allclose(reservoir.run(X), expected.run(X), atol=1e-6)


def test_changing_a_parameter_in_a_model():
    plus1, plus2 = PlusNode(h=1), PlusNode(h=2)
    model = plus1 >> plus2
    assert_allclose(model.run(X), X + 3, atol=1e-6)
    plus1.h = 10
    assert_allclose(model.run(X), X + 12, atol=1e-6)
    assert_allclose(model.step(X[0]), X[0] + 12, atol=1e-6)


def test_unhashable_parameter():
    node = PlusNode(h=[1.0, 2.0, 3.0])
    node._step = lambda state, x: {"out": x + jnp.array(node.h)}
    assert_allclose(node.run(X), X + np.array([1.0, 2.0, 3.0]), atol=1e-6)


@pytest.mark.parametrize("make", [TracedNode, lambda: TracedNode() >> PlusNode()], ids=["node", "model"])
@pytest.mark.parametrize("data", [X[0], X, np.stack([X, X]), [X, X]], ids=["step", "run", "array", "list"])
def test_no_recompilation(make, data):
    node = make()
    call = node.step if getattr(data, "ndim", 3) == 1 else node.run

    call(data)
    assert n_compilations(lambda: call(data)) == 0

    node.reset()
    assert n_compilations(lambda: call(data)) == 0


def test_no_recompilation_after_fit():
    model = TracedNode() >> Ridge(ridge=1e-3)
    model.fit(X, Y)
    model.run(X)
    assert n_compilations(lambda: model.fit(X, Y_OTHER).run(X)) == 0


def test_nodes_are_not_kept_in_memory():
    model = rjx.ESN(units=10, ridge=1e-3)
    model.fit(X, Y).run(X)
    model.step(X[0])
    W = weakref.ref(model.reservoir)
    del model
    gc.collect()
    assert W() is None


def test_node_already_jitted():
    # custom nodes written with their own jax.jit still work, even after being modified
    from functools import partial

    import jax

    class Custom(PlusNode):
        @partial(jax.jit, static_argnums=(0,))
        def _step(self, state, x):
            return {"out": x + self.h}

    node = Custom(h=1)
    assert_allclose(node.run(X), X + 1, atol=1e-6)
    node.h = 2
    assert_allclose(node.run(X), X + 2, atol=1e-6)
