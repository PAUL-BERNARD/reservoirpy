# Licence: MIT License
# Copyright: Xavier Hinaut (2018) <xavier.hinaut@inria.fr>

from typing import Callable, Optional, Sequence, Union

import jax
import jax.numpy as jnp
import numpy as np

from reservoirpy.type import NodeInput

from ..utils.random import rand_generator


def rng_key(seed: Optional[Union[int, np.random.Generator]] = None) -> "jax.random.PRNGKey":
    if seed is None or isinstance(seed, np.random.Generator):
        return rand_generator(seed).integers(1 << 64 - 1)
    return jax.random.key(seed)


def scan(f: Callable, init, xs):
    """Same as :py:func:`jax.lax.scan`, with settings that suit the short steps of the nodes."""
    # On GPU, starting the operations of a step can take longer than the operations themselves: grouping the steps by 4
    # reduces this cost. Larger groups can take several seconds to compile. On CPU, it makes no difference.
    unroll = 4 if jax.default_backend() == "gpu" else 1
    return jax.lax.scan(f, init, xs, unroll=unroll)


def join_data(*xs: NodeInput) -> NodeInput:
    """Concatenate the inputs of a node along their features, without moving Jax arrays out of the GPU."""
    if len(xs) == 1:
        return xs[0]
    if isinstance(xs[0], Sequence):
        return [jnp.concatenate(elements, axis=-1) for elements in zip(*xs)]
    return jnp.concatenate(xs, axis=-1)
