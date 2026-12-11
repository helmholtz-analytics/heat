"""
Functions relating to indices of items within DNDarrays, i.e. `where()`
"""

import torch

from .communication import MPI
from .dndarray import DNDarray
from . import factories
from .sanitation import sanitize_in
from . import types
from . import manipulations
from . import _operations

__all__ = ["nonzero", "where"]


def nonzero(x: DNDarray, as_tuple: bool = True) -> tuple[DNDarray, ...] | DNDarray:
    """
    Return a tuple of :class:`~heat.core.dndarray.DNDarray`s, one for each dimension of ``x``,
    containing the indices of the non-zero elements in that dimension. If ``x`` is split then
    the result is split in the first dimension. However, this :class:`~heat.core.dndarray.DNDarray`
    can be UNBALANCED as it contains the indices of the non-zero elements on each node.
    The values in ``x`` are always tested and returned in row-major, C-style order.
    The corresponding non-zero values can be obtained with: ``x[nonzero(x)]``.

    Parameters
    ----------
    x: DNDarray
        Input array
    as_tuple: bool, optional
        Default is True for numpy-style nonzero output. If False, the output is a torch-style single 2D ``DNDarray`` of shape `(num_nonzero, ndim)` containing the indices of the non-zero elements.

    Examples
    --------
    >>> import heat as ht
    >>> x = ht.array([[3, 0, 0], [0, 4, 1], [0, 6, 0]], split=0)
    >>> ht.nonzero(x)
    (DNDarray([0, 1, 1, 2], dtype=ht.int64, device=cpu:0, split=None),
        DNDarray([0, 1, 2, 1], dtype=ht.int64, device=cpu:0, split=None))
    >>> y = ht.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], split=0)
    >>> y > 3
    DNDarray([[False, False, False],
              [ True,  True,  True],
              [ True,  True,  True]], dtype=ht.bool, device=cpu:0, split=0)
    >>> ht.nonzero(y > 3)
    DNDarray([[1, 0],
              [1, 1],
              [1, 2],
              [2, 0],
              [2, 1],
              [2, 2]], dtype=ht.int64, device=cpu:0, split=0)
    (DNDarray([1, 1, 1, 2, 2, 2], dtype=ht.int64, device=cpu:0, split=None),
        DNDarray([0, 1, 2, 0, 1, 2], dtype=ht.int64, device=cpu:0, split=None))
    >>> y[ht.nonzero(y > 3)]
    DNDarray([4, 5, 6, 7, 8, 9], dtype=ht.int64, device=cpu:0, split=0)
    """
    sanitize_in(x)

    if not x.is_distributed():
        # nonzero indices as tuple
        nonzero = torch.nonzero(input=x.larray, as_tuple=as_tuple)
        # bookkeeping for final DNDarray construct
        if as_tuple:
            nonzero = list(nonzero)
            for i, nz_tensor in enumerate(nonzero):
                nonzero[i] = factories.array(nz_tensor, device=x.device, comm=x.comm)
            return tuple(nonzero)
        else:
            # nonzero indices as single 2D DNDarray
            return factories.array(nonzero, device=x.device, comm=x.comm)

    # distributed case
    lcl_nonzero = torch.nonzero(input=x.larray, as_tuple=False)
    nonzero_size = torch.tensor(lcl_nonzero.shape[0], dtype=torch.int64, device="cpu")
    nonzero_dtype = types.canonical_heat_type(lcl_nonzero.dtype)

    # global nonzero_size
    x.comm.Allreduce(MPI.IN_PLACE, nonzero_size, MPI.SUM)
    # correct indices along split axis
    _, displs = x.counts_displs()
    lcl_nonzero[:, x.split] += displs[x.comm.rank]

    if x.split == 0:
        # for split=0, the local nonzero indices are already globally ordered along the split axis
        if as_tuple:  # return indices as tuple of 1D DNDarrays
            lcl_nonzero = lcl_nonzero.unbind(dim=1)
            return tuple(
                DNDarray(
                    nz_tensor,
                    gshape=(nonzero_size.item(),),
                    dtype=nonzero_dtype,
                    split=0,
                    device=x.device,
                    comm=x.comm,
                    balanced=False,
                )
                for nz_tensor in lcl_nonzero
            )
        else:  # return indices as single 2D DNDarray
            return DNDarray(
                lcl_nonzero,
                gshape=(nonzero_size.item(), x.ndim),
                dtype=nonzero_dtype,
                split=0,
                device=x.device,
                comm=x.comm,
                balanced=False,
            )
    else:
        # construct global 2D DNDarray of nz indices:
        shape_2d = (nonzero_size.item(), x.ndim)
        global_nonzero = DNDarray(
            lcl_nonzero,
            gshape=shape_2d,
            dtype=nonzero_dtype,
            split=0,
            device=x.device,
            comm=x.comm,
            balanced=False,
        )
        # vectorized sorting of nz indices along axis 0
        global_nonzero.balance_()
        global_nonzero = manipulations.vectorized_sort(global_nonzero, axis=0)
        if as_tuple:  # return indices as tuple of 1D DNDarrays
            lcl_nonzero = global_nonzero.larray.unbind(dim=1)
            return tuple(
                DNDarray(
                    nz_tensor,
                    gshape=(nonzero_size.item(),),
                    dtype=nonzero_dtype,
                    split=0,
                    device=x.device,
                    comm=x.comm,
                    balanced=True,
                )
                for nz_tensor in lcl_nonzero
            )
        else:  # return indices as single 2D DNDarray
            return global_nonzero


DNDarray.nonzero = lambda self: nonzero(self, as_tuple=True)
DNDarray.nonzero.__doc__ = nonzero.__doc__


def where(
    cond: DNDarray,
    x: None | int | float | DNDarray = None,
    y: None | int | float | DNDarray = None,
) -> DNDarray:
    """
    Return a :class:`~heat.core.dndarray.DNDarray` containing elements chosen from ``x`` or ``y`` depending on condition.
    Result is a :class:`~heat.core.dndarray.DNDarray` with elements from ``x`` where ``cond`` is True, and from ``y`` elsewhere.

    If only ``cond`` is provided, this function acts as a shorthand for :func:`nonzero`.

    Parameters
    ----------
    cond : DNDarray
        Condition of interest, where true yield ``x`` otherwise yield ``y``
    x : DNDarray or int or float, optional
        Values from which to choose. ``x``, ``y`` and condition need to be broadcastable to some shape.
    y : DNDarray or int or float, optional
        Values from which to choose. ``x``, ``y`` and condition need to be broadcastable to some shape.

    Raises
    ------
    NotImplementedError
        if splits of the two input :class:`~heat.core.dndarray.DNDarray` differ
    TypeError
        if only x or y is given or both are not DNDarrays or numerical scalars

    Notes
    -----
    When only condition is provided, this function is a shorthand for :func:`nonzero` and the function returns a tuple
    of :class:`~heat.core.dndarray.DNDarray`, analogously to ``numpy.where``.

    Examples
    --------
    >>> import heat as ht
    >>> x = ht.arange(10, split=0)
    >>> ht.where(x < 5, x, 10 * x)
    DNDarray(MPI-rank: 0, Shape: (10,), Split: 0, Local Shape: (10,), Device: cpu:0, Dtype: int32, Data:
         [ 0,  1,  2,  3,  4, 50, 60, 70, 80, 90])
    >>> y = ht.array([[0, 1, 2], [0, 2, 4], [0, 3, 6]])
    >>> ht.where(y < 4, y, -1)
    DNDarray(MPI-rank: 0, Shape: (3, 3), Split: None, Local Shape: (3, 3), Device: cpu:0, Dtype: int64, Data:
         [[ 0,  1,  2],
          [ 0,  2, -1],
          [ 0,  3, -1]])
    """
    # binary where(cond, x, y) branch
    if cond.split is not None and isinstance(y, DNDarray) and len(y.shape) >= 1 and y.shape[0] > 1:
        if (isinstance(x, DNDarray) and cond.split != x.split) or cond.split != y.split:
            raise NotImplementedError("binary op not implemented for different split axes")

    if isinstance(x, (DNDarray, int, float)) and isinstance(y, (DNDarray, int, float)):
        # Elementwise selection: cond != 0 -> take x, cond == 0 -> take y.
        # Each branch is selected with torch.where, not multiplied by the condition:
        # 0 * nan and 0 * inf are nan, so a nan or inf in the branch that is not
        # selected would otherwise leak into the result.
        # The result dtype is the one of the former cond * x + (cond == 0) * y. The truth
        # value of cond is taken once, and cond and both branches are cast to the result
        # dtype first, so that no per-branch promotion can turn a non-zero cond into zero.
        dtype = _where_result_type(cond, x, y)
        mask = (cond != 0).astype(dtype)
        # the branch that is not selected is filled with -0, so that adding the two parts
        # returns the selected value exactly, including the sign of a selected zero.
        # Each branch is converted inside its own selection, so that a converted copy is
        # freed before the next one is made, and the mask is freed before the addition:
        # this keeps the peak memory below that of the former expression.
        x_part = _operations.__binary_op(_select_where_true, mask, _as_dtype(x, dtype, cond))
        y_part = _operations.__binary_op(_select_where_false, mask, _as_dtype(y, dtype, cond))
        del mask
        # y term first, as in the former (cond == 0) * y + cond * x: the first operand takes
        # precedence for the distribution of the result
        return y_part + x_part

    # where(cond) "indices only" branch
    elif x is None and y is None:  # delegate to nonzero(cond)
        return nonzero(cond)  # tuple of DNDarrays, one per dimension

    else:
        raise TypeError(
            "either both or neither x and y must be given and both must be "
            f"DNDarrays or numerical scalars (got {type(x)}, {type(y)})"
        )


def _where_result_type(
    cond: DNDarray, x: int | float | DNDarray, y: int | float | DNDarray
) -> type[types.datatype]:
    """Return the result dtype of ``where(cond, x, y)``, i.e. the one of ``cond * x + (cond == 0) * y``."""

    def _part(values: int | float | DNDarray) -> torch.Tensor:
        # empty placeholder with the dtype and the dimensionality of cond * values; always on CPU,
        # so that the inference does not depend on torch's default device (MPS has no float64)
        ndim = max(cond.ndim, values.ndim if isinstance(values, DNDarray) else 0)
        dtype = types.result_type(cond, values).torch_type()
        return torch.empty((0,) * min(ndim, 1), dtype=dtype, device="cpu")

    return types.result_type(_part(x), _part(y))


def _as_dtype(
    values: int | float | DNDarray, dtype: type[types.datatype], cond: DNDarray
) -> DNDarray:
    """
    Return ``values`` as a DNDarray of type ``dtype`` (float32/complex64 on MPS for 64-bit types).
    ``values`` itself is returned, not a copy, if it already has that type.
    """
    if not isinstance(values, DNDarray):
        # build the scalar with its own dtype first, then cast the tensor: constructing it directly
        # as ``dtype`` rejects out-of-range values and bypasses the MPS fallback of ``astype``
        values = factories.array(values, device=cond.device, comm=cond.comm)
    if values.larray.is_mps:
        # MPS has no 64-bit floating point types, ``astype`` falls back to their 32-bit counterparts
        dtype = {types.float64: types.float32, types.complex128: types.complex64}.get(dtype, dtype)
    if values.dtype == dtype:
        # no conversion needed: do not copy a possibly large branch
        return values
    return values.astype(dtype)


def _fill_value(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Return -0 for floating point and complex dtypes, 0 otherwise, as a 0-d tensor."""
    zero = torch.zeros((), dtype=dtype, device=device)
    return -zero if (dtype.is_floating_point or dtype.is_complex) else zero


def _select_where_true(cond: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Return ``values`` where ``cond`` is non-zero and -0 elsewhere, without arithmetic on ``values``."""
    return torch.where(cond != 0, values, _fill_value(values.dtype, values.device))


def _select_where_false(cond: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Return ``values`` where ``cond`` is zero and -0 elsewhere, without arithmetic on ``values``."""
    return torch.where(cond == 0, values, _fill_value(values.dtype, values.device))
