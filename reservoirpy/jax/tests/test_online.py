# Licence: MIT License
# Copyright: Xavier Hinaut (2018) <xavier.hinaut@inria.fr>
"""
Online training is compiled when possible. It must give the same results as a loop over the timesteps.
"""
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

import reservoirpy as rpy
import reservoirpy.jax as rjx
from reservoirpy.jax._compile import NotCompilable, scan_learning
from reservoirpy.jax.node import OnlineNode

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(60, 3)), rng.normal(size=(60, 2))


class Mean(OnlineNode):
    """Learns the mean of its inputs. How the number of timesteps is counted makes it compilable or not."""

    n_compilations = 0

    def __init__(self, count):
        self.count = count
        self.mean = 0.0
        self.name = None
        self.state = {}

    def initialize(self, x, y=None):
        self._set_input_dim(x)
        self.output_dim = self.input_dim
        self.mean = jnp.zeros((self.input_dim,))
        self.state = {"out": jnp.zeros((self.output_dim,))}
        self.initialized = True

    def _step(self, state, x):
        return {"out": self.mean}

    def _learning_step(self, x, y=None):
        Mean.n_compilations += 1
        self.count += 1
        self.mean = self.mean + (x - self.mean) / self.count
        return self.mean


class NumpyMean(Mean):
    """Uses an operation that is not supported by Jax."""

    def _learning_step(self, x, y=None):
        return super()._learning_step(np.array(x))


@pytest.mark.parametrize("in_model", [False, True])
@pytest.mark.parametrize(
    "make, compiled",
    [
        (lambda: Mean(jnp.zeros(())), True),
        (lambda: Mean(0), False),  # Python number
        (lambda: NumpyMean(jnp.zeros(())), False),
    ],
    ids=["compilable", "python_attribute", "numpy"],
)
def test_custom_node(make, compiled, in_model):
    node = make()
    trained = rjx.nodes.Input() >> node if in_model else node

    result = trained.partial_fit(X, None)

    expected = np.cumsum(X, axis=0) / np.arange(1, 61)[:, None]
    assert_allclose(result, expected, atol=1e-5)
    assert_allclose(node.mean, expected[-1], atol=1e-5)
    assert node.count == 60

    Mean.n_compilations = 0
    trained.partial_fit(X, None)
    assert (Mean.n_compilations == 0) == compiled


def test_unchanged_if_not_compilable():
    node = Mean(0)
    node.initialize(X)
    with pytest.raises(NotCompilable):
        scan_learning(node, "_scan_learning_step", None, (X, None))
    assert node.count == 0
    assert_allclose(node.mean, 0.0)


@pytest.mark.parametrize("readout", ["RLS", "LMS"])
def test_model_same_as_numpy(readout):
    models = []
    for package in (rpy, rjx):
        reservoir = package.nodes.Reservoir(20, sr=0.5, seed=0)
        params = dict(alpha=1e-1) if readout == "RLS" else dict(learning_rate=1e-2)
        models.append(reservoir >> getattr(package.nodes, readout)(**params))
    numpy_model, jax_model = models

    for _ in range(2):  # training can be continued
        assert_allclose(jax_model.partial_fit(X, Y), numpy_model.partial_fit(X, Y), atol=1e-3)
    assert_allclose(jax_model.nodes[1].Wout, numpy_model.nodes[1].Wout, atol=1e-3)
    assert_allclose(jax_model.nodes[0].state["out"], numpy_model.nodes[0].state["out"], atol=1e-4)
    assert_allclose(jax_model.run(X), numpy_model.run(X), atol=1e-3)


def test_feedback():
    source = rjx.nodes.Input()
    reservoir, readout = rjx.nodes.Reservoir(20, sr=0.5, seed=0), rjx.nodes.LMS(learning_rate=0.0)
    model = source >> reservoir >> readout & (readout >> 1 >> reservoir)

    model.partial_fit(X[:1], Y[:1])
    # no learning: training then gives the same outputs as running
    readout.Wout = jnp.array(rng.normal(size=(20, 2)))
    model.reset()
    trained_output = model.partial_fit(X, Y)
    model.reset()
    assert_allclose(trained_output, model.run(X), atol=1e-5)


def test_feedback_not_compilable():
    results = []
    for count in (0, jnp.zeros(())):
        mean = Mean(count)
        mean.output_dim = 3  # needed by the reservoir before the initialization of this node
        model = rjx.nodes.Reservoir(3, sr=0.5, seed=0) >> mean
        model = model & (mean >> 1 >> model.nodes[0])
        model.initialize(X)
        model.reset()
        results.append(model.partial_fit(X))
    assert_allclose(results[0], results[1], atol=1e-5)


def test_training_errors_are_raised():
    with pytest.raises((TypeError, ValueError)):
        rjx.nodes.RLS(input_dim=3, output_dim=5).partial_fit(X, Y)
