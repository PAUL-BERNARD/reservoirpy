# Licence: MIT License
# Copyright: Xavier Hinaut (2018) <xavier.hinaut@inria.fr>

from typing import Callable, Optional, Union

import jax
import numpy as np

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
