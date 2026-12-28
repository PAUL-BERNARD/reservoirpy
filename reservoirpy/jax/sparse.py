"""
===================================================
Jax sparse matrices (:mod:`reservoirpy.jax.sparse`)
===================================================

Sparse matrices for the Jax backend, returned by :py:mod:`reservoirpy.jax.mat_gen`.

:py:mod:`jax.experimental.sparse` is `not recommended for performance-critical applications
<https://docs.jax.dev/en/latest/jax.experimental.sparse.html>`_ by its own documentation, and is no longer actively
developed. The :py:class:`ELL` format only relies on regular Jax arrays and operations.

.. currentmodule:: reservoirpy.jax.sparse

.. autosummary::
   :toctree: generated/
   :template: autosummary/class.rst

    ELL
"""

# Licence: MIT License
# Copyright: Xavier Hinaut (2018) <xavier.hinaut@inria.fr>

from typing import Union

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse


@jax.tree_util.register_pytree_node_class
class ELL:
    """Sparse matrix in the ELLPACK format.

    All the rows store the same number of values, the ``width`` of the matrix: the number of non-zero values of its
    fullest row. The other rows are padded. For example:

    .. code-block:: text

        [[0, 5, 0, 0],          values         columns
         [1, 0, 0, 2],   ->    [[5, 0],       [[1, 4],     (4, the number of columns: padding)
         [0, 0, 3, 0]]          [1, 2],        [0, 3],
                                [3, 0]]        [2, 4]]

    ``W @ x`` is then ``sum(values * x[columns], axis=1)``: it reads memory and sums values, both with a constant number
    of operations per row, which suits GPUs.

    Memory usage depends on the fullest row: this format fits random matrices, where all the neurons have a similar number
    of connections. In the worst case (one full row), it takes twice the memory of a dense matrix.

    Parameters
    ----------
    values : array of shape (rows, width)
        Values of the matrix, row by row.
    columns : array of integers of shape (rows, width)
        Column of each value. Values whose column is the number of columns of the matrix are ignored.
    shape : tuple of two int
        Shape of the matrix.

    Example
    -------
    >>> import scipy.sparse
    >>> from reservoirpy.jax.sparse import ELL
    >>> W = ELL.from_scipy_sparse(scipy.sparse.random_array((100, 100), density=0.1))
    >>> W @ jnp.ones((100,))
    """

    # numpy arrays let ELL handle `array @ ELL` and `array * ELL`
    __array_ufunc__ = None

    ndim = 2

    def __init__(self, values: jax.Array, columns: jax.Array, shape: tuple[int, int]):
        self.values = values
        self.columns = columns
        self.shape = shape

    @classmethod
    def from_scipy_sparse(cls, matrix) -> "ELL":
        """Convert a scipy sparse array or matrix, of any format."""
        csr = scipy.sparse.csr_array(matrix)
        csr.sum_duplicates()
        n_rows, n_columns = csr.shape
        row_lengths = np.diff(csr.indptr)
        width = int(row_lengths.max(initial=0))

        is_value = np.arange(width) < row_lengths[:, None]
        values = np.zeros((n_rows, width), dtype=csr.dtype)
        columns = np.full((n_rows, width), n_columns, dtype=np.int32)
        # csr values are sorted by row, as is_value
        values[is_value] = csr.data
        columns[is_value] = csr.indices

        return cls(jnp.array(values), jnp.array(columns), (n_rows, n_columns))

    @property
    def dtype(self):
        return self.values.dtype

    @property
    def width(self) -> int:
        """Number of values stored for each row."""
        return self.columns.shape[1]

    def _take(self, x: jax.Array) -> jax.Array:
        """x[columns], with 0 for the padding"""
        return jnp.take(x, self.columns, axis=0, mode="fill", fill_value=0)

    def __matmul__(self, x: Union[jax.Array, np.ndarray]) -> jax.Array:
        """ELL @ array, for an array of shape (columns,) or (columns, n)"""
        if not isinstance(x, (jax.Array, np.ndarray)) or x.ndim not in (1, 2):
            return NotImplemented
        if x.shape[0] != self.shape[1]:
            raise ValueError(f"Incompatible shapes for matrix multiplication: {self.shape} and {x.shape}.")
        if x.ndim == 1:
            return jnp.sum(self.values * self._take(x), axis=1)
        return jnp.sum(self.values[:, :, None] * self._take(x), axis=1)

    def __rmatmul__(self, x: Union[jax.Array, np.ndarray]) -> jax.Array:
        """array @ ELL, for an array of shape (rows,) or (n, rows)"""
        if not isinstance(x, (jax.Array, np.ndarray)) or x.ndim not in (1, 2):
            return NotImplemented
        if x.shape[-1] != self.shape[0]:
            raise ValueError(f"Incompatible shapes for matrix multiplication: {x.shape} and {self.shape}.")
        x = jnp.asarray(x)
        products = x[..., None] * self.values
        result = jnp.zeros((*x.shape[:-1], self.shape[1]), dtype=products.dtype)
        return result.at[..., self.columns].add(products, mode="drop")

    def __mul__(self, other: Union[float, jax.Array, np.ndarray]) -> "ELL":
        """Element-wise product with a scalar or an array that can be broadcast to the shape of the matrix."""
        if not np.isscalar(other) and not isinstance(other, (jax.Array, np.ndarray)):
            return NotImplemented
        other = jnp.asarray(other)
        n_rows, n_columns = jnp.broadcast_shapes(other.shape, self.shape)
        if (n_rows, n_columns) != self.shape:
            raise ValueError(f"Incompatible shapes for multiplication: {self.shape} and {other.shape}.")
        other = other.reshape((1,) * (2 - other.ndim) + other.shape)
        # select the elements of other that are multiplied by a stored value
        rows = jnp.arange(n_rows)[:, None] if other.shape[0] != 1 else 0
        columns = self.columns if other.shape[1] != 1 else 0
        factors = other.at[rows, columns].get(mode="fill", fill_value=0)
        return ELL(self.values * factors, self.columns, self.shape)

    __rmul__ = __mul__

    def todense(self) -> jax.Array:
        """Convert to a regular Jax array."""
        rows = jnp.arange(self.shape[0])[:, None]
        return jnp.zeros(self.shape, dtype=self.dtype).at[rows, self.columns].add(self.values, mode="drop")

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        return np.asarray(self.todense(), dtype=dtype)

    def __repr__(self):
        return f"ELL(shape={self.shape}, width={self.width}, dtype={self.dtype})"

    # PyTree: ELL matrices can be used in functions transformed by Jax (jit, vmap, grad, ...)
    def tree_flatten(self):
        return (self.values, self.columns), self.shape

    @classmethod
    def tree_unflatten(cls, shape, arrays):
        return cls(*arrays, shape)
