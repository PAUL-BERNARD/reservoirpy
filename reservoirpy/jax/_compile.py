# Licence: MIT License
# Copyright: Xavier Hinaut (2018) <xavier.hinaut@inria.fr>
"""
Compilation of the methods of Nodes and Models.

``jax.jit`` needs to know what, in ``self``, may change between two calls. The attributes of a node are sorted
automatically, by type:

- arrays (``W``, ``Wout``, ``bias``, ...) are inputs of the compiled function. New values (after a ``fit`` for example)
  are taken into account without compiling again;
- everything else (``lr``, ``activation``, ``input_dim``, ...) is part of the compiled function, and of its hash:
  changing one of them compiles the function again.

There is nothing to declare when writing a new node: ``_step(self, state, x)`` can read any attribute of ``self``.
"""
from collections import defaultdict
from functools import lru_cache, partial
from typing import Any

import jax
import numpy as np

from ..node import Node as NumpyNode


class _NodeRef:
    """Stands for the i-th node of a model, so that compiled functions don't hold references to actual nodes.

    Always created with :py:func:`_node_ref`: there is only one reference for each index.
    """

    def __init__(self, index: int):
        self.index = index

    def __lt__(self, other):  # needed for the keys of a PyTree
        return self.index < other.index


_node_ref = lru_cache(maxsize=None)(_NodeRef)


@lru_cache(maxsize=1024)
def _is_node_type(cls: type) -> bool:
    return issubclass(cls, (NumpyNode, _NodeRef))


class _Identity:
    """Makes an unhashable object hashable, compared by identity."""

    def __init__(self, obj):
        self.obj = obj

    def __hash__(self):
        return id(self.obj)

    def __eq__(self, other):
        return isinstance(other, _Identity) and self.obj is other.obj


# Placeholder for the arrays in Blueprint.leaves
_ARRAY = object()


def _is_array(leaf: Any) -> bool:
    return isinstance(leaf, jax.Array) or (isinstance(leaf, np.ndarray) and leaf.dtype.kind in "biufc")


def _hashable(leaf: Any):
    try:
        hash(leaf)
    except TypeError:
        return _Identity(leaf)
    # the type is included because 1 == 1.0 == True
    return type(leaf), leaf


def _swap_nodes(obj: Any, mapping: dict) -> Any:
    """Replace nodes by references (or the opposite) in nested dicts (keys and values), lists and tuples."""
    cls = type(obj)
    if cls is list or cls is tuple:
        return cls([_swap_nodes(el, mapping) for el in obj])
    if cls is dict or cls is defaultdict:
        swapped = {_swap_nodes(k, mapping): _swap_nodes(v, mapping) for k, v in obj.items()}
        return defaultdict(obj.default_factory, swapped) if cls is defaultdict else swapped
    if _is_node_type(cls):
        return mapping.get(obj, obj)
    return obj


class Blueprint:
    """All that defines a Node or a Model, except the values of its arrays. Hashable."""

    def __init__(self, cls: type, treedef, leaves: tuple, nodes: tuple["Blueprint", ...]):
        self.cls = cls
        self.treedef = treedef
        self.leaves = leaves
        self.nodes = nodes
        self._key = (cls, treedef, tuple(_hashable(leaf) for leaf in leaves), nodes)
        self._hash = hash(self._key)

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        return isinstance(other, Blueprint) and self._hash == other._hash and self._key == other._key

    def build(self, arrays: tuple):
        """Create a Node or a Model from this blueprint and the values of its arrays."""
        own_arrays, nodes_arrays = arrays
        nodes = [blueprint.build(node_arrays) for blueprint, node_arrays in zip(self.nodes, nodes_arrays)]

        remaining = iter(own_arrays)
        leaves = [next(remaining) if leaf is _ARRAY else leaf for leaf in self.leaves]
        attributes = jax.tree_util.tree_unflatten(self.treedef, leaves)

        obj = object.__new__(self.cls)
        vars(obj).update(_swap_nodes(attributes, {_node_ref(i): node for i, node in enumerate(nodes)}))
        return obj


def split(obj) -> tuple[Blueprint, tuple]:
    """Separate a Node or a Model into a Blueprint and the values of its arrays."""
    nodes = getattr(obj, "nodes", ())
    attributes = {name: value for name, value in vars(obj).items() if name not in obj._runtime_attributes}
    if nodes:
        attributes = _swap_nodes(attributes, {node: _node_ref(i) for i, node in enumerate(nodes)})

    leaves, treedef = jax.tree_util.tree_flatten(attributes)
    own_arrays = [leaf for leaf in leaves if _is_array(leaf)]
    leaves = tuple(_ARRAY if _is_array(leaf) else leaf for leaf in leaves)

    splitted = [split(node) for node in nodes]
    blueprint = Blueprint(type(obj), treedef, leaves, tuple(blueprint for blueprint, _ in splitted))
    return blueprint, (own_arrays, [arrays for _, arrays in splitted])


@partial(jax.jit, static_argnums=(0, 1))
def _call(blueprint: Blueprint, method: str, arrays: tuple, args: tuple):
    obj = blueprint.build(arrays)
    nodes = getattr(obj, "nodes", ())
    result = getattr(obj, method)(*_swap_nodes(args, {_node_ref(i): node for i, node in enumerate(nodes)}))
    return _swap_nodes(result, {node: _node_ref(i) for i, node in enumerate(nodes)})


def call_compiled(obj, method: str, *args):
    """Same as ``getattr(obj, method)(*args)``, compiled.

    The method must be purely functional: it can read the attributes of ``obj``, but not modify them.
    """
    blueprint, arrays = split(obj)
    nodes = getattr(obj, "nodes", ())
    result = _call(blueprint, method, arrays, _swap_nodes(args, {node: _node_ref(i) for i, node in enumerate(nodes)}))
    return _swap_nodes(result, {_node_ref(i): node for i, node in enumerate(nodes)})
