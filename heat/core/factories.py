"""Provides high-level DNDarray initialization functions"""

import numpy as np
import torch
import warnings
from packaging.version import Version

from typing import Callable, Iterable, Optional, Sequence, Tuple, Type, Union, List

from .communication import MPI, sanitize_comm, Communication
from .devices import Device
from .dndarray import DNDarray
from .memory import sanitize_memory_layout, copy as memory_copy
from .sanitation import sanitize_in, sanitize_sequence
from .stride_tricks import sanitize_axis, sanitize_shape
from .types import datatype

from . import devices
from . import types

__all__ = [
    "arange",
    "array",
    "asarray",
    "empty",
    "empty_like",
    "eye",
    "from_dlpack",
    "from_partitioned",
    "from_partition_dict",
    "full",
    "full_like",
    "linspace",
    "logspace",
    "meshgrid",
    "ones",
    "ones_like",
    "zeros",
    "zeros_like",
]


def arange(
    start: int | float,
    /,
    stop: int | float | None = None,
    step: int | float = 1,
    *,
    dtype: datatype | None = None,
    split: int | None = None,
    device: str | Device | None = None,
    comm: Communication | None = None,
) -> DNDarray:
    """
    Return evenly spaced values within a given interval.

    Values are generated within the half-open interval ``[start, stop)`` (in other words, the interval including `start`
    but excluding `stop`). For integer arguments the function is equivalent to the Python built-in `range
    <https://docs.python.org/3/library/functions.html#func-range>`_ function, but returns a array rather than a list.
    When using a non-integer step, such as 0.1, the results may be inconsistent due to being subject to numerical
    rounding. In the cases the usage of :func:`linspace` is recommended.
    For floating point arguments, the length of the result is :math:`\\lceil(stop-start)/step\\rceil`.
    Again, due to floating point rounding, this rule may result in the last element of `out` being greater than `stop`
    by machine epsilon.

    Parameters
    ----------
    start : int or float
        if ``stop`` is specified, the start of the interval (inclusive); otherwise, the end of the interval (exclusive).
        If ``stop`` is not specified, the default starting value is ``0``.
    stop : int or float, optional
        the end of the interval. Default: None.
    step : int or float, optional
        the distance between two adjacent elements (``out[i+1] - out[i]``). Default: ``1``.
    dtype : datatype, optional
        The type of the output array.  If `dtype` is not given, it is automatically inferred from the other input
        arguments.
    split: int or None, optional
        The axis along which the array is split and distributed; ``None`` means no distribution.
    device : str, optional
        Specifies the device the array shall be allocated on, defaults to globally set default device.
    comm : Communication, optional
        Handle to the nodes holding distributed parts or copies of this array.

    See Also
    --------
    :func:`linspace` : Evenly spaced numbers with careful handling of endpoints.

    Examples
    --------
    >>> ht.arange(3)
    DNDarray([0, 1, 2], dtype=ht.int32, device=cpu:0, split=None)
    >>> ht.arange(3.0)
    DNDarray([0., 1., 2.], dtype=ht.float32, device=cpu:0, split=None)
    >>> ht.arange(3, 7)
    DNDarray([3, 4, 5, 6], dtype=ht.int32, device=cpu:0, split=None)
    >>> ht.arange(3, 7, 2)
    DNDarray([3, 5], dtype=ht.int32, device=cpu:0, split=None)
    """
    if not isinstance(start, (int, float)):
        raise TypeError(f"'start' must be int or float. Got {type(start)}")

    # set start and stop if no stop is specified
    if stop is None:
        start, stop = 0, start

    if not isinstance(stop, (int, float)):
        raise TypeError(f"'stop' must be int or float. Got {type(stop)}")

    if not isinstance(step, (int, float)):
        raise TypeError(f"'step' must be int or float. Got {type(step)}")

    if step == 0:
        raise ValueError("'step' cannot be 0.")

    # sanitize device and comm
    device = devices.sanitize_device(device)
    comm = sanitize_comm(comm)

    if dtype is None:
        dtype = types.float32 if float in (type(start), type(stop), type(step)) else types.int64

    dtype = types.canonical_heat_type(dtype)

    num = int(np.ceil((stop - start) / step))
    if np.sign(num) < 1:
        return DNDarray(
            torch.tensor([], dtype=dtype.torch_type(), device=device.torch_device),
            gshape=(0,),
            dtype=dtype,
            split=split,
            device=device,
            comm=comm,
            balanced=True,
        )

    gshape = (num,)
    split = sanitize_axis(gshape, split)
    offset, lshape, _ = comm.chunk(gshape, split)
    balanced = True

    # compose the local tensor
    start += offset * step
    stop = start + lshape[0] * step

    if types.issubdtype(dtype, types.floating):
        data = torch.arange(start, stop, step, dtype=dtype.torch_type(), device=device.torch_device)
    else:
        data = torch.arange(start, stop, step, device=device.torch_device)
        data = data.type(dtype.torch_type())

    return DNDarray(
        data, gshape=gshape, dtype=dtype, split=split, device=device, comm=comm, balanced=balanced
    )


def array(
    obj: Iterable,
    dtype: Optional[Type[datatype]] = None,
    copy: Optional[bool] = None,
    ndmin: int = 0,
    order: str = "C",
    split: Optional[int] = None,
    is_split: Optional[int] = None,
    device: Optional[Device] = None,
    comm: Optional[Communication] = None,
) -> DNDarray:
    """
    Create a :class:`~heat.core.dndarray.DNDarray`.

    Parameters
    ----------
    obj : array_like
        A tensor or array, any object exposing the array interface, an object whose ``__array__`` method returns an
        array, or any (nested) sequence.
    dtype : datatype, optional
        The desired data-type for the array. If not given, then the type will be determined as the minimum type required
        to hold the objects in the sequence. This argument can only be used to ‘upcast’ the array. For downcasting, use
        the :func:`~heat.core.dndarray.astype` method.
    copy : bool, optional
        If ``True``, the input object is copied.
        If ``False``, input which supports the buffer protocol is never copied.
        If ``None`` (default), the function reuses the existing memory buffer if possible, and copies otherwise.
    ndmin : int, optional
        Specifies the minimum number of dimensions that the resulting array should have. Ones will, if needed, be
        attached to the shape if ``ndim > 0`` and prefaced in case of ``ndim < 0`` to meet the requirement.
    order: str, optional
        Options: ``'C'`` or ``'F'``. Specifies the memory layout of the newly created array. Default is ``order='C'``,
        meaning the array will be stored in row-major order (C-like). If ``order=‘F’``, the array will be stored in
        column-major order (Fortran-like).
    split : int or None, optional
        The axis along which the passed array content ``obj`` is split and distributed in memory. Mutually exclusive
        with ``is_split``.
    is_split : int or None, optional
        Specifies the axis along which the local data portions, passed in obj, are split across all machines. Useful for
        interfacing with other distributed-memory code. The shape of the global array is automatically inferred.
        Mutually exclusive with ``split``.
    device : str or Device, optional
        Specifies the :class:`~heat.core.devices.Device` the array shall be allocated on (i.e. globally set default
        device).
    comm : Communication, optional
        Handle to the nodes holding distributed array chunks.

    Raises
    ------
    NotImplementedError
        If order is one of the NumPy options ``'K'`` or ``'A'``.
    ValueError
        If ``copy`` is False but a copy is necessary to satisfy other requirements (e.g. different dtype, device, etc.).
    TypeError
        If the input object cannot be converted to a torch.Tensor, hence it cannot be converted to a :class:`~heat.core.dndarray.DNDarray`.

    Examples
    --------
    >>> ht.array([1, 2, 3])
    DNDarray([1, 2, 3], dtype=ht.int64, device=cpu:0, split=None)
    >>> ht.array([1, 2, 3.0])
    DNDarray([1., 2., 3.], dtype=ht.float32, device=cpu:0, split=None)
    >>> ht.array([[1, 2], [3, 4]])
    DNDarray([[1, 2],
              [3, 4]], dtype=ht.int64, device=cpu:0, split=None)
    >>> ht.array([1, 2, 3], ndmin=2)
    DNDarray([[1],
              [2],
              [3]], dtype=ht.int64, device=cpu:0, split=None)
    >>> ht.array([1, 2, 3], dtype=float)
    DNDarray([1., 2., 3.], dtype=ht.float32, device=cpu:0, split=None)
    >>> ht.array([1, 2, 3, 4], split=0)
    DNDarray([1, 2, 3, 4], dtype=ht.int64, device=cpu:0, split=0)
    >>> if ht.MPI_WORLD.rank == 0
    >>>     a = ht.array([1, 2], is_split=0)
    >>> else:
    >>>     a = ht.array([3, 4], is_split=0)
    >>> a
    DNDarray([1, 2, 3, 4], dtype=ht.int64, device=cpu:0, split=0)
    >>> a = np.arange(2 * 3).reshape(2, 3)
    >>> a
    array([[ 0,  1,  2],
           [ 3,  4,  5]])
    >>> a.strides
    (24, 8)
    >>> b = ht.array(a)
    >>> b
    DNDarray([[0, 1, 2],
              [3, 4, 5]], dtype=ht.int64, device=cpu:0, split=None)
    >>> b.strides
    (24, 8)
    >>> b.larray.untyped_storage()
     0
     1
     2
     3
     4
     5
    [torch.LongStorage of size 6]
    >>> c = ht.array(a, order="F")
    >>> c
    DNDarray([[0, 1, 2],
              [3, 4, 5]], dtype=ht.int64, device=cpu:0, split=None)
    >>> c.strides
    (8, 16)
    >>> c.larray.untyped_storage()
     0
     3
     1
     4
     2
     5
    [torch.LongStorage of size 6]
    >>> a = np.arange(4 * 3).reshape(4, 3)
    >>> a.strides
    (24, 8)
    >>> b = ht.array(a, order="F", split=0)
    >>> b
    DNDarray([[ 0,  1,  2],
              [ 3,  4,  5],
              [ 6,  7,  8],
              [ 9, 10, 11]], dtype=ht.int64, device=cpu:0, split=0)
    >>> b.strides
    [0/2] (8, 16)
    [1/2] (8, 16)
    >>> b.larray.untyped_storage()
    [0/2] 0
          3
          1
          4
          2
          5
         [torch.LongStorage of size 6]
    [1/2] 6
          9
          7
          10
          8
          11
         [torch.LongStorage of size 6]
    """
    # sanitize the data type
    if dtype is None:
        torch_dtype = None
    else:
        dtype = types.canonical_heat_type(dtype)
        torch_dtype = dtype.torch_type()

    # use device of obj if obj is a torch tensor
    if device is None and isinstance(obj, torch.Tensor):
        device = obj.device.type

    # sanitize device
    if device is not None:
        device = devices.sanitize_device(device)

    if split is not None and is_split is not None:
        raise ValueError("split and is_split are mutually exclusive parameters")

    # array already exists; no copy
    if isinstance(obj, DNDarray):
        if (
            (dtype is None or dtype == obj.dtype)
            and (split is None or split == obj.split)
            and (is_split is None or is_split == obj.split)
            and (device is None or device == obj.device)
        ):
            if copy is True:
                return memory_copy(obj)
            else:
                return obj
        elif split is not None and obj.split is not None and split != obj.split:
            raise ValueError(
                f"'split' argument does not match existing 'split' dimention ({split} != {obj.split}).\nIf you are trying to create a new DNDarray with a new split from an existing DNDarray, use the function `ht.resplit()` instead."
            )
        elif is_split is not None and obj.split is not None and is_split != obj.split:
            raise ValueError(
                f"'is_split' and the split axis of the object do not match ({is_split} != {obj.split}).\nIf you are trying to resplit an existing DNDarray in-place, use the method `DNDarray.resplit_()` instead."
            )
        elif device is not None and device != obj.device and copy is False:
            raise ValueError(
                "argument `copy` is set to False, but copy of input object is necessary as the array is being copied across devices.\nUse the method `DNDarray.cpu()` or  `DNDarray.gpu()` to move the array to the desired device."
            )

        # extract the internal tensor
        obj = obj.larray

    # initialize the array
    if bool(copy):
        if isinstance(obj, torch.Tensor):
            # TODO: watch out. At the moment clone() implies losing the underlying memory layout.
            # pytorch fix in progress
            obj = obj.clone().detach()
        else:
            try:
                obj = torch.tensor(
                    obj,
                    dtype=torch_dtype,
                    device=(
                        device.torch_device
                        if device is not None
                        else devices.get_device().torch_device
                    ),
                )
            except RuntimeError:
                raise TypeError(f"invalid data of type {type(obj)}")
    else:
        if copy is False and not np.isscalar(obj) and not isinstance(obj, (Tuple, List)):
            # Python array-API compliance, cf. https://data-apis.org/array-api/2022.12/API_specification/generated/array_api.asarray.html
            if not (
                (dtype is None or dtype == types.canonical_heat_type(obj.dtype))
                and (
                    device is None
                    or device.torch_device.split(":")[0]
                    == str(getattr(obj, "device", devices.get_device().torch_device)).split(":")[0]
                )
            ):
                raise ValueError(
                    "argument `copy` is set to False, but copy of input object is necessary. \n Set copy=None to reuse the memory buffer whenever possible and allow for copies otherwise."
                )
        try:
            obj = torch.as_tensor(
                obj,
                dtype=torch_dtype,
                device=(
                    device.torch_device if device is not None else devices.get_device().torch_device
                ),
            )
        except RuntimeError:
            raise TypeError(f"invalid data of type {type(obj)}")

    # infer dtype from obj if not explicitly given
    if dtype is None:
        dtype = types.canonical_heat_type(obj.dtype)
    else:
        if obj.dtype != torch_dtype:
            obj = obj.type(torch_dtype)

    # infer device from obj if not explicitly given
    if device is None and hasattr(obj, "device"):
        device = devices.sanitize_device(obj.device.type)

    if str(obj.device) != device.torch_device:
        warnings.warn(
            f"Array 'obj' is not on device '{device}'. It will be moved to it.",
            UserWarning,
        )
        obj = obj.to(device.torch_device)

    # sanitize minimum number of dimensions
    if not isinstance(ndmin, int):
        raise TypeError(f"expected ndmin to be int, but was {type(ndmin)}")

    # reshape the object to encompass additional dimensions
    ndmin_abs = abs(ndmin) - len(obj.shape)
    if ndmin_abs > 0 and ndmin > 0:
        obj = obj.reshape(obj.shape + ndmin_abs * (1,))
    if ndmin_abs > 0 > ndmin:
        obj = obj.reshape(ndmin_abs * (1,) + obj.shape)

    # sanitize the split axes, ensure mutual exclusiveness
    split = sanitize_axis(obj.shape, split)
    is_split = sanitize_axis(obj.shape, is_split)

    # sanitize comm object
    comm = sanitize_comm(comm)

    # determine the local and the global shape. If split is None, they are identical
    gshape = list(obj.shape)
    lshape = gshape.copy()
    balanced = True

    # content shall be split, chunk the passed data object up
    if comm.size == 1 or split is None and is_split is None:
        obj = sanitize_memory_layout(obj, order=order)
        split = is_split if is_split is not None else split

    elif split is not None:
        # only keep local slice
        _, _, slices = comm.chunk(gshape, split)
        _ = obj[slices].contiguous()
        del obj

        obj = sanitize_memory_layout(_, order=order)

    # check with the neighboring rank whether the local shape would fit into a global shape
    elif is_split is not None:
        obj = sanitize_memory_layout(obj, order=order)

        # Check whether the shape of distributed data
        # matches in all dimensions except the split axis
        neighbour_shape = np.array(gshape)
        lshape = np.array(lshape)

        if comm.rank < comm.size - 1:
            comm.Isend(lshape, dest=comm.rank + 1)
        if comm.rank != 0:
            # look into the message of the neighbor to see whether the shape length fits
            status = MPI.Status()
            comm.Probe(source=comm.rank - 1, status=status)
            length = status.Get_count() // lshape.dtype.itemsize
            del status
            # the number of shape elements does not match with the 'left' rank
            if length != len(lshape):
                discard_buffer = np.empty(length)
                comm.Recv(discard_buffer, source=comm.rank - 1)
                lshape[is_split] = np.iinfo(lshape.dtype).min
            else:
                # check whether the individual shape elements match
                comm.Recv(neighbour_shape, source=comm.rank - 1)
                for i in range(length):
                    if i != is_split:
                        if lshape[i] != neighbour_shape[i]:
                            lshape[is_split] = np.iinfo(lshape.dtype).min
            del neighbour_shape

        # sum up the elements along the split dimension
        reduction_buffer = np.array(lshape[is_split])
        comm.Allreduce(MPI.IN_PLACE, reduction_buffer, MPI.MIN)
        if reduction_buffer < 0:
            raise ValueError(
                "Unable to construct DNDarray. Local data slices have inconsistent shapes or dimensions."
            )

        # the local slices may have different dtypes (e.g. float32 on one rank, float64 on
        # another); promote them to a common dtype, as for concatenation, so that the global
        # array has the same dtype on every rank
        # (every rank gathers the same list, so all ranks take the same decisions below);
        # the local extents along the split axis are gathered in the same call for gshape
        local_info = comm.allgather((dtype.torch_type(), obj.is_mps, int(lshape[is_split])))
        common_dtype = dtype
        for local_dtype, _, _ in local_info:
            common_dtype = types.promote_types(common_dtype, local_dtype)
        if common_dtype == types.float64 and any(local_is_mps for _, local_is_mps, _ in local_info):
            warnings.warn("MPS does not support float64, using float32 instead")
            common_dtype = types.float32
        if copy is False and any(
            local_dtype != common_dtype.torch_type() for local_dtype, _, _ in local_info
        ):
            raise ValueError(
                "argument `copy` is set to False, but a copy is necessary to promote the local "
                "slices to a common dtype. Set copy=None to allow copies."
            )
        if common_dtype != dtype:
            dtype = common_dtype
            obj = obj.type(dtype.torch_type())

        gshape[is_split] = sum(local_split for _, _, local_split in local_info)
        split = is_split
        # compare to calculated balanced lshape (cf. dndarray.is_balanced())
        _, test_lshape, _ = comm.chunk(gshape, split)
        match = (test_lshape == lshape).all().astype(int)
        gmatch = comm.allreduce(match, MPI.SUM)
        if gmatch != comm.size:
            balanced = False

    return DNDarray(
        obj,
        gshape=tuple(gshape),
        dtype=dtype,
        split=split,
        device=device,
        comm=comm,
        balanced=balanced,
    )


def asarray(
    obj: Iterable,
    dtype: Optional[Type[datatype]] = None,
    copy: Optional[bool] = None,
    order: str = "C",
    is_split: Optional[bool] = None,
    device: Optional[Union[str, Device]] = None,
) -> DNDarray:
    """
    Convert ``obj`` to a DNDarray. If ``obj`` is a `DNDarray` or `Tensor` with the same `dtype` and `device` or if the
    data is an `ndarray` of the corresponding ``dtype`` and the ``device`` is the CPU, no copy will be performed.

    Parameters
    ----------
    obj : iterable
        Input data, in any form that can be converted to an array. This includes e.g. lists, lists of tuples, tuples,
        tuples of tuples, tuples of lists and ndarrays.
    dtype : dtype, optional
        By default, the data-type is inferred from the input data.
    copy : bool, optional
        If ``True``, then the object is copied.  If ``False``, the object is not copied and a ``ValueError`` is
        raised in the case a copy would be necessary. If ``None``, a copy will only be made if `obj` is a nested
        sequence or if a copy is needed to satisfy any of the other requirements, e.g. ``dtype``.
    order: str, optional
        Whether to use row-major (C-style) or column-major (Fortran-style) memory representation. Defaults to ‘C’.
    is_split : None or int, optional
        Specifies the axis along which the local data portions, passed in obj, are split across all MPI processes. Useful for
        interfacing with other HPC code. The shape of the global tensor is automatically inferred.
    device : str, ht.Device or None, optional
        Specifies the device the tensor shall be allocated on. By default, it is inferred from the input data.

    Examples
    --------
    >>> a = [1, 2]
    >>> ht.asarray(a)
    DNDarray([1, 2], dtype=ht.int64, device=cpu:0, split=None)
    >>> a = np.array([1, 2, 3])
    >>> n = ht.asarray(a)
    >>> n
    DNDarray([1, 2, 3], dtype=ht.int64, device=cpu:0, split=None)
    >>> n[0] = 0
    >>> a
    DNDarray([0, 2, 3], dtype=ht.int64, device=cpu:0, split=None)
    >>> a = torch.tensor([1, 2, 3])
    >>> t = ht.asarray(a)
    >>> t
    DNDarray([1, 2, 3], dtype=ht.int64, device=cpu:0, split=None)
    >>> t[0] = 0
    >>> a
    DNDarray([0, 2, 3], dtype=ht.int64, device=cpu:0, split=None)
    >>> a = ht.array([1, 2, 3, 4], dtype=ht.float32)
    >>> ht.asarray(a, dtype=ht.float32) is a
    True
    >>> ht.asarray(a, dtype=ht.float64) is a
    False
    """
    return array(obj, dtype=dtype, copy=copy, order=order, is_split=is_split, device=device)


def empty(
    shape: Union[int, Sequence[int]],
    dtype: Type[datatype] = types.float32,
    split: Optional[int] = None,
    device: Optional[Device] = None,
    comm: Optional[Communication] = None,
    order: str = "C",
) -> DNDarray:
    """
    Returns a new uninitialized :class:`~heat.core.dndarray.DNDarray` of given shape and data type. May be allocated
    split up across multiple nodes along the specified axis.

    Parameters
    ----------
    shape : int or Sequence[int,...]
        Desired shape of the output array, e.g. 1 or (1, 2, 3,).
    dtype : datatype
        The desired HeAT data type for the array.
    split: int, optional
        The axis along which the array is split and distributed; ``None`` means no distribution.
    device : str or Device, optional
        Specifies the :class:`~heat.core.devices.Device`. the array shall be allocated on, defaults to globally set
        default device.
    comm: Communication, optional
        Handle to the nodes holding distributed parts or copies of this array.
    order: str, optional
        Options: ``'C'`` or ``'F'``. Specifies the memory layout of the newly created array. Default is ``order='C'``,
        meaning the array will be stored in row-major order (C-like). If ``order=‘F’``, the array will be stored in
        column-major order (Fortran-like).

    Raises
    ------
    NotImplementedError
        If order is one of the NumPy options ``'K'`` or ``'A'``.

    Examples
    --------
    >>> ht.empty(3)
    DNDarray([0., 0., 0.], dtype=ht.float32, device=cpu:0, split=None)
    >>> ht.empty(3, dtype=ht.int)
    DNDarray([59140784,        0, 59136816], dtype=ht.int32, device=cpu:0, split=None)
    >>> ht.empty(
    ...     (
    ...         2,
    ...         3,
    ...     )
    ... )
    DNDarray([[-1.7206e-10,  4.5905e-41, -1.7206e-10],
              [ 4.5905e-41,  4.4842e-44,  0.0000e+00]], dtype=ht.float32, device=cpu:0, split=None)
    """
    # TODO: implement 'K' option when torch.clone() fix to preserve memory layout is released.
    return __factory(shape, dtype, split, torch.empty, device, comm, order)


def empty_like(
    a: DNDarray,
    dtype: Optional[Type[datatype]] = None,
    split: Optional[int] = None,
    device: Optional[Device] = None,
    comm: Optional[Communication] = None,
    order: str = "C",
) -> DNDarray:
    """
    Returns a new uninitialized :class:`~heat.core.dndarray.DNDarray` with the same type, shape and data distribution
    of given object. Data type, data distribution axis, and device can be explicitly overridden.

    Parameters
    ----------
    a : DNDarray
        The shape, data-type, split axis and device of ``a`` define these same attributes of the returned array. Uninitialized array with
        the same shape, type, split axis and device as ``a`` unless overriden.
    dtype : datatype, optional
        Overrides the data type of the result.
    split: int or None, optional
        The axis along which the array is split and distributed; ``None`` means no distribution.
    device : str or Device, optional
        Specifies the :class:`~heat.core.devices.Device` the array shall be allocated on, defaults to globally set
        default device.
    comm: Communication, optional
        Handle to the nodes holding distributed parts or copies of this array.
    order: str, optional
        Options: ``'C'`` or ``'F'``. Specifies the memory layout of the newly created array. Default is ``order='C'``,
        meaning the array will be stored in row-major order (C-like). If ``order=‘F’``, the array will be stored in
        column-major order (Fortran-like).

    Raises
    ------
    NotImplementedError
        If order is one of the NumPy options ``'K'`` or ``'A'``.

    Examples
    --------
    >>> x = ht.ones(
    ...     (
    ...         2,
    ...         3,
    ...     )
    ... )
    >>> x
    DNDarray([[1., 1., 1.],
              [1., 1., 1.]], dtype=ht.float32, device=cpu:0, split=None)
    >>> ht.empty_like(x)
    DNDarray([[-1.7205e-10,  4.5905e-41,  7.9442e-37],
              [ 0.0000e+00,  4.4842e-44,  0.0000e+00]], dtype=ht.float32, device=cpu:0, split=None)
    """
    return __factory_like(a, dtype, split, empty, device, comm, order=order)


def eye(
    shape: Union[int, Sequence[int]],
    dtype: Type[datatype] = types.float32,
    split: Optional[int] = None,
    device: Optional[Device] = None,
    comm: Optional[Communication] = None,
    order: str = "C",
) -> DNDarray:
    """
    Returns a new 2-D :class:`~heat.core.dndarray.DNDarray` with ones on the diagonal and zeroes elsewhere, i.e. an
    identity matrix.

    Parameters
    ----------
    shape : int or Sequence[int,...]
        The shape of the data-type. If only one number is provided, returning array will be square with that size. In
        other cases, the first value represents the number rows, the second the number of columns.
    dtype : datatype, optional
        Overrides the data type of the result.
    split : int or None, optional
        The axis along which the array is split and distributed; ``None`` means no distribution.
    device : str or Device, optional
        Specifies the :class:`~heat.core.devices.Device` the array shall be allocated on, defaults to globally set
        default device.
    comm : Communication, optional
        Handle to the nodes holding distributed parts or copies of this array.
    order: str, optional
        Options: ``'C'`` or ``'F'``. Specifies the memory layout of the newly created array. Default is ``order='C'``,
        meaning the array will be stored in row-major order (C-like). If ``order=‘F’``, the array will be stored in
        column-major order (Fortran-like).

    Raises
    ------
    NotImplementedError
        If order is one of the NumPy options ``'K'`` or ``'A'``.

    Examples
    --------
    >>> ht.eye(2)
    DNDarray([[1., 0.],
              [0., 1.]], dtype=ht.float32, device=cpu:0, split=None)
    >>> ht.eye((2, 3), dtype=ht.int32)
    DNDarray([[1, 0, 0],
              [0, 1, 0]], dtype=ht.int32, device=cpu:0, split=None)
    """
    # TODO: implement 'K' option when torch.clone() fix to preserve memory layout is released.
    # Determine the actual size of the resulting data
    gshape = shape
    if isinstance(gshape, int):
        gshape = (gshape, gshape)
    if len(gshape) == 1:
        gshape = gshape * 2

    split = sanitize_axis(gshape, split)
    device = devices.sanitize_device(device)
    comm = sanitize_comm(comm)
    offset, lshape, _ = comm.chunk(gshape, split)
    balanced = True

    # start by creating tensor filled with zeroes
    data = torch.zeros(
        lshape, dtype=types.canonical_heat_type(dtype).torch_type(), device=device.torch_device
    )

    # insert ones at the correct positions
    for i in range(min(lshape)):
        pos_x = i if split == 0 else i + offset
        pos_y = i if split == 1 else i + offset
        if pos_x >= lshape[0] or pos_y >= lshape[1]:
            break
        data[pos_x][pos_y] = 1

    data = sanitize_memory_layout(data, order=order)

    return DNDarray(
        data,
        gshape=gshape,
        dtype=types.canonical_heat_type(data.dtype),
        split=split,
        device=device,
        comm=comm,
        balanced=balanced,
    )


def __factory(
    shape: Union[int, Sequence[int]],
    dtype: Type[datatype],
    split: Optional[int],
    local_factory: Callable,
    device: Device,
    comm: Communication,
    order: str,
) -> DNDarray:
    """
    Abstracted factory function for HeAT :class:`~heat.core.dndarray.DNDarray` initialization.

    Parameters
    ----------
    shape : int or Sequence[ints,...]
        Desired shape of the output array, e.g. 1 or (1, 2, 3,).
    dtype : datatype
        The desired Heat data type for the array, defaults to ht.float32.
    split : int or None
        The axis along which the array is split and distributed.
    local_factory : callable
        Function that creates the local PyTorch tensor for the DNDarray.
    device : Device
        Specifies the :class:`~heat.core.devices.Device` the array shall be allocated on, defaults to globally set
        default device.
    comm : Communication
        Handle to the nodes holding distributed parts or copies of this array.
    order: str, optional
        Options: ``'C'`` or ``'F'``. Specifies the memory layout of the newly created array. Default is ``order='C'``,
        meaning the array will be stored in row-major order (C-like). If ``order=‘F’``, the array will be stored in
        column-major order (Fortran-like).

    Raises
    ------
    NotImplementedError
        If order is one of the NumPy options ``'K'`` or ``'A'``.
    """
    # clean the user input
    shape = sanitize_shape(shape)
    dtype = types.canonical_heat_type(dtype)
    split = sanitize_axis(shape, split)
    device = devices.sanitize_device(device)
    comm = sanitize_comm(comm)

    # chunk the shape if necessary
    _, local_shape, _ = comm.chunk(shape, split)

    # create the torch data using the factory function
    data = local_factory(local_shape, dtype=dtype.torch_type(), device=device.torch_device)
    data = sanitize_memory_layout(data, order=order)

    return DNDarray(
        data, gshape=shape, dtype=dtype, split=split, device=device, comm=comm, balanced=True
    )


def __factory_like(
    a: DNDarray,
    dtype: Type[datatype],
    split: Optional[int],
    factory: Callable,
    device: Device,
    comm: Communication,
    order: str = "C",
    **kwargs,
) -> DNDarray:
    """
    Abstracted '...-like' factory function for HeAT :class:`~heat.core.dndarray.DNDarray` initialization

    Parameters
    ----------
    a : DNDarray
        The shape and data-type of ``a`` define these same attributes of the returned array.
    dtype : datatype
        The desired HeAT data type for the array.
    split: int or None, optional
        The axis along which the array is split and distributed, defaults to no distribution).
    factory : function
        Function that creates a DNDarray.
    device : str
        Specifies the :class:`~heat.core.devices.Device` the array shall be allocated on, defaults to the same device as ``a``.
    comm: Communication
        Handle to the nodes holding distributed parts or copies of this array.
    order: str, optional
        Options: ``'C'`` or ``'F'``. Specifies the memory layout of the newly created array. Default is ``order='C'``,
        meaning the array will be stored in row-major order (C-like). If ``order=‘F’``, the array will be stored in
        column-major order (Fortran-like).
    **kwargs
        Keyword arguments for the factory method.

    Raises
    ------
    NotImplementedError
        If order is one of the NumPy options ``'K'`` or ``'A'``.
    """
    # TODO: implement 'K' option when torch.clone() fix to preserve memory layout is released.
    # determine the global shape of the object to create
    # attempt in this order: shape property, length of object or default shape (1,)
    try:
        shape = a.shape
    except AttributeError:
        try:
            shape = (len(a),)
        except TypeError:
            shape = (1,)

    # infer the data type, otherwise default to float32
    if dtype is None:
        try:
            dtype = types.heat_type_of(a)
        except TypeError:
            dtype = types.float32

    # infer split axis
    if split is None:
        try:
            split = None if isinstance(a, str) else a.split
        except AttributeError:
            # do not split at all
            pass

    # infer the device, otherwise default to a.device
    if device is None:
        try:
            device = a.device
        except AttributeError:
            device = devices.get_device()

    # use the default communicator, if not set
    comm = sanitize_comm(comm)

    return factory(shape, dtype=dtype, split=split, device=device, comm=comm, order=order, **kwargs)


def from_dlpack(
    x: object, /, *, device: Device | None = None, copy: bool | None = None
) -> DNDarray:
    """
    Returns a new array containing the data from another (array) object with a
    ``__dlpack__`` method.

    Parameters
    ----------
    x : object
        Input (array) object.
    device: Device, optional
        device on which to place the created array. Default: None.
    copy: bool, optional
        boolean indicating whether or not to copy the input. Default: None.
    """
    # TODO: Remove below if block when minimum torch version is newer than 2.8
    if Version(torch.__version__) < Version("2.9"):
        if device is not None:
            warnings.warn(
                f"Argument {device=} is ignored in `heat.from_dlpack` with {torch.__version__=}. Upgrade your torch version past 2.8 to use it."
            )
        if copy is not None:
            warnings.warn(
                f"Argument {copy=} is ignored in `heat.from_dlpack` with {torch.__version__=}. Upgrade your torch version past 2.8 to use it."
            )
        return array(torch.from_dlpack(x))

    if device is not None:
        device = torch.device(device.torch_device)

    return array(torch.from_dlpack(x, device=device, copy=copy))


def from_partitioned(x, comm: Optional[Communication] = None) -> DNDarray:
    """
    Return a newly created DNDarray constructed from the '__partitioned__' attributed of the input object.
    Memory of local partitions will be shared (zero-copy) as long as supported by data objects.
    Currently supports numpy ndarrays and torch tensors as data objects.
    Current limitations:
      * Partitions must be ordered in the partition-grid by rank
      * Only one split-axis
      * Only one partition per rank
      * Only SPMD-style __partitioned__

    Parameters
    ----------
    x : object
        Requires x.__partitioned__
    comm: Communication, optional
        Handle to the nodes holding distributed parts or copies of this array.

    See Also
    --------
    :func:`ht.core.DNDarray.create_partition_interface <ht.core.DNDarray.create_partition_interface>`.

    Raises
    ------
    AttributeError
        If not hasattr(x, "__partitioned__") or if underlying data has no dtype.
    TypeError
        If it finds an unsupported array types
    RuntimeError
        If other unsupported content is found.

    Examples
    --------
    >>> import heat as ht
    >>> a = ht.ones((44, 55), split=0)
    >>> b = ht.from_partitioned(a)
    >>> assert (a == b).all()
    >>> a[40] = 4711
    >>> assert (a == b).all()
    """
    comm = sanitize_comm(comm)
    parted = x.__partitioned__
    return __from_partition_dict_helper(parted, comm)


def from_partition_dict(parted: dict, comm: Optional[Communication] = None) -> DNDarray:
    """
    Return a newly created DNDarray constructed from the '__partitioned__' attributed of the input object.
    Memory of local partitions will be shared (zero-copy) as long as supported by data objects.
    Currently supports numpy ndarrays and torch tensors as data objects.
    Current limitations:
      * Partitions must be ordered in the partition-grid by rank
      * Only one split-axis
      * Only one partition per rank
      * Only SPMD-style __partitioned__

    Parameters
    ----------
    parted : dict
        A partition dictionary used to create the new DNDarray
    comm: Communication, optional
        Handle to the nodes holding distributed parts or copies of this array.

    See Also
    --------
    :func:`ht.core.DNDarray.create_partition_interface <ht.core.DNDarray.create_partition_interface>`.

    Raises
    ------
    AttributeError
        If not hasattr(x, "__partitioned__") or if underlying data has no dtype.
    TypeError
        If it finds an unsupported array types
    RuntimeError
        If other unsupported content is found.

    Examples
    --------
    >>> import heat as ht
    >>> a = ht.ones((44, 55), split=0)
    >>> b = ht.from_partition_dict(a.__partitioned__)
    >>> assert (a == b).all()
    >>> a[40] = 4711
    >>> assert (a == b).all()
    """
    comm = sanitize_comm(comm)
    return __from_partition_dict_helper(parted, comm)


def __from_partition_dict_helper(parted: dict, comm: Communication):
    # helper to create a DNDarray from a partition table (dictionary)
    # the dictionary must be in the same form as the DNDarray.__partitioned__ property creates
    if "locals" not in parted:
        raise RuntimeError("Non-SPMD __partitioned__ not supported")
    try:
        gshape = parted["shape"]
    except KeyError:
        raise RuntimeError(
            "partition dictionary must have a 'shape' entry, see DNDarray.create_partition_interface for more details"
        )
    try:
        lparts = parted["locals"]
    except KeyError:
        raise RuntimeError(
            "partition dictionary must have a 'local' entry, see DNDarray.create_partition_interface for more details"
        )
    if len(lparts) != 1:
        raise RuntimeError("Only exactly one partition per rank supported (yet)")
    parts = parted["partitions"]
    lpart = parted["get"](parts[lparts[0]]["data"])
    if isinstance(lpart, np.ndarray):
        data = torch.from_numpy(lpart)
    elif isinstance(lpart, torch.Tensor):
        data = lpart
    else:
        raise TypeError(f"Only numpy arrays and torch tensors supported (not {type(lpart)}")
    htype = types.canonical_heat_type(data.dtype)

    # get split axis
    gshape_list = list(gshape)
    lshape_list = list(data.shape)
    shape_diff = torch.tensor(
        [g_shape - l_shape for g_shape, l_shape in zip(gshape_list, lshape_list)]
    )  # dont care about device
    nz = torch.nonzero(shape_diff)

    if nz.numel() > 1:
        raise RuntimeError("only one split axis allowed, check the ")
    elif nz.numel() == 1:
        split = nz[0].item()
    else:
        split = None

    expected = {
        int(x["location"][0]): (
            comm.chunk(gshape, split, x["location"][0])[1:],
            (x["shape"], x["start"]),
        )
        for x in parts.values()
    }
    balanced = all(x[0][0] == x[1][0] for x in expected.values())

    ret = DNDarray(
        data,
        gshape=gshape,
        dtype=htype,
        split=split,
        device=devices.sanitize_device(None),
        comm=sanitize_comm(comm),
        balanced=balanced,
    )
    ret.__partitions_dict__ = parted

    return ret


def full(
    shape: Union[int, Sequence[int]],
    fill_value: Union[int, float],
    dtype: Type[datatype] = types.float32,
    split: Optional[int] = None,
    device: Optional[Device] = None,
    comm: Optional[Communication] = None,
    order: str = "C",
) -> DNDarray:
    """
    Return a new :class:`~heat.core.dndarray.DNDarray` of given shape and type, filled with ``fill_value``.

    Parameters
    ----------
    shape : int or Sequence[int,...]
        Shape of the new array, e.g., (2, 3) or 2.
    fill_value : scalar
        Fill value.
    dtype : datatype, optional
        The desired data-type for the array
    split: int or None, optional
        The axis along which the array is split and distributed; ``None`` means no distribution.
    device : str or Device, optional
        Specifies the :class:`~heat.core.devices.Device` the array shall be allocated on, defaults to globally set
        default device.
    comm: Communication, optional
        Handle to the nodes holding distributed parts or copies of this array.
    order: str, optional
        Options: ``'C'`` or ``'F'``. Specifies the memory layout of the newly created array. Default is ``order='C'``,
        meaning the array will be stored in row-major order (C-like). If ``order=‘F’``, the array will be stored in
        column-major order (Fortran-like).

    Raises
    ------
    NotImplementedError
        If order is one of the NumPy options ``'K'`` or ``'A'``.

    Examples
    --------
    >>> ht.full((2, 2), ht.inf)
    DNDarray([[inf, inf],
              [inf, inf]], dtype=ht.float32, device=cpu:0, split=None)
    >>> ht.full((2, 2), 10)
    DNDarray([[10., 10.],
              [10., 10.]], dtype=ht.float32, device=cpu:0, split=None)
    """

    def local_factory(*args, **kwargs):
        return torch.full(*args, fill_value=fill_value, **kwargs)

    # Will be redundant with PyTorch 1.7
    if isinstance(fill_value, complex):
        dtype = types.complex64

    return __factory(shape, dtype, split, local_factory, device, comm, order=order)


def full_like(
    a: DNDarray,
    fill_value: Union[int, float],
    dtype: Type[datatype] = types.float32,
    split: Optional[int] = None,
    device: Optional[Device] = None,
    comm: Optional[Communication] = None,
    order: str = "C",
) -> DNDarray:
    """
    Return a full :class:`~heat.core.dndarray.DNDarray` with the same shape and type as a given array. Data type, data distribution axis, and device can be explicitly overridden.

    Parameters
    ----------
    a : DNDarray
        The shape, data-type, split axis and device of ``a`` define these same attributes of the returned array.
    fill_value : scalar
        Fill value.
    dtype : datatype, optional
        The data type of the result, defaults to `a.dtype`.
    split: int or None, optional
        The axis along which the array is split and distributed; defaults to `a.split`.
    device : str or Device, optional
        Specifies the :class:`~heat.core.devices.Device` the array shall be allocated on, defaults to `a.device`.
    comm: Communication, optional
        Handle to the nodes holding distributed parts or copies of this array.
    order: str, optional
        Options: ``'C'`` or ``'F'``. Specifies the memory layout of the newly created array. Default is ``order='C'``,
        meaning the array will be stored in row-major order (C-like). If ``order=‘F’``, the array will be stored in
        column-major order (Fortran-like).

    Raises
    ------
    NotImplementedError
        If order is one of the NumPy options ``'K'`` or ``'A'``.

    Examples
    --------
    >>> x = ht.zeros(
    ...     (
    ...         2,
    ...         3,
    ...     )
    ... )
    >>> x
    DNDarray([[0., 0., 0.],
              [0., 0., 0.]], dtype=ht.float32, device=cpu:0, split=None)
    >>> ht.full_like(x, 1.0)
    DNDarray([[1., 1., 1.],
              [1., 1., 1.]], dtype=ht.float32, device=cpu:0, split=None)
    """
    return __factory_like(a, dtype, split, full, device, comm, fill_value=fill_value, order=order)


def linspace(
    start: Union[int, float],
    stop: Union[int, float],
    num: int = 50,
    endpoint: bool = True,
    retstep: bool = False,
    dtype: Optional[Type[datatype]] = None,
    split: Optional[int] = None,
    device: Optional[Device] = None,
    comm: Optional[Communication] = None,
) -> Tuple[DNDarray, float]:
    """
    Returns num evenly spaced samples, calculated over the interval ``[start, stop]``. The endpoint of the interval can
    optionally be excluded. There are num equally spaced samples in the closed interval ``[start, stop]`` or the
    half-open interval ``[start, stop)`` (depending on whether endpoint is ``True`` or ``False``).

    Parameters
    ----------
    start: scalar or scalar-convertible
        The starting value of the sample interval, maybe a sequence if convertible to scalar
    stop: scalar or scalar-convertible
        The end value of the sample interval, unless is set to False. In that case, the sequence consists of all but the
        last of ``num+1`` evenly spaced samples, so that stop is excluded. Note that the step size changes when endpoint
        is ``False``.
    num: int, optional
        Number of samples to generate, defaults to 50. Must be non-negative.
    endpoint: bool, optional
        If ``True``, stop is the last sample, otherwise, it is not included.
    retstep: bool, optional
        If ``True``, return (samples, step), where step is the spacing between samples.
    dtype: dtype, optional
        The type of the output array.
    split: int or None, optional
        The axis along which the array is split and distributed; ``None`` means no distribution.
    device : str or Device, optional
        Specifies the :class:`~heat.core.devices.Device` the array shall be allocated on, defaults to globally set
        default device.
    comm : Communication, optional
        Handle to the nodes holding distributed parts or copies of this array.

    Examples
    --------
    >>> ht.linspace(2.0, 3.0, num=5)
    DNDarray([2.0000, 2.2500, 2.5000, 2.7500, 3.0000], dtype=ht.float32, device=cpu:0, split=None)
    >>> ht.linspace(2.0, 3.0, num=5, endpoint=False)
    DNDarray([2.0000, 2.2000, 2.4000, 2.6000, 2.8000], dtype=ht.float32, device=cpu:0, split=None)
    >>> ht.linspace(2.0, 3.0, num=5, retstep=True)
    (DNDarray([2.0000, 2.2500, 2.5000, 2.7500, 3.0000], dtype=ht.float32, device=cpu:0, split=None), 0.25)
    """
    # sanitize input parameters
    start = float(start)
    stop = float(stop)
    num = int(num)
    if num < 0:
        raise ValueError(f"number of samples 'num' must be non-negative integer, but was {num}")
    step = (stop - start) / max(1, num - 1 if endpoint else num)

    # sanitize device and comm
    device = devices.sanitize_device(device)
    comm = sanitize_comm(comm)

    # infer local and global shapes
    gshape = (num,)
    split = sanitize_axis(gshape, split)
    offset, lshape, _ = comm.chunk(gshape, split)
    balanced = True

    # compose the local tensor
    start += offset * step
    stop = start + lshape[0] * step - step
    if dtype is not None and types.issubdtype(dtype, types.floating):
        data = torch.linspace(
            start,
            stop,
            lshape[0],
            dtype=types.canonical_heat_type(dtype).torch_type(),
            device=device.torch_device,
        )
    else:
        data = torch.linspace(start, stop, lshape[0], device=device.torch_device)
        if dtype is not None:
            data = data.type(types.canonical_heat_type(dtype).torch_type())

    # construct the resulting global tensor
    ht_tensor = DNDarray(
        data,
        gshape=gshape,
        dtype=types.canonical_heat_type(data.dtype),
        split=split,
        device=device,
        comm=comm,
        balanced=balanced,
    )

    if retstep:
        return ht_tensor, step
    return ht_tensor


def logspace(
    start: Union[int, float],
    stop: Union[int, float],
    num: int = 50,
    endpoint: bool = True,
    base: float = 10.0,
    dtype: Optional[Type[datatype]] = None,
    split: Optional[int] = None,
    device: Optional[Device] = None,
    comm: Optional[Communication] = None,
) -> DNDarray:
    """
    Return numbers spaced evenly on a log scale. In linear space, the sequence starts at ``base**start`` (``base`` to
    the power of ``start``) and ends with ``base**stop`` (see ``endpoint`` below).

    Parameters
    ----------
    start : scalar or scalar-convertible
        ``base**start`` is the starting value of the sequence.
    stop : scalar or scalar-convertible
        ``base**stop`` is the final value of the sequence, unless `endpoint` is ``False``.  In that case, ``num+1``
        values are spaced over the interval in log-space, of which all but the last (a sequence of length ``num``) are
        returned.
    num : int, optional
        Number of samples to generate.
    endpoint : bool, optional
        If ``True``, `stop` is the last sample. Otherwise, it is not included.
    base : float, optional
        The base of the log space. The step size between the elements in :math:`ln(samples) / ln(base)` (or
        :math:`base(samples)`) is uniform.
    dtype : datatype, optional
        The type of the output array.  If ``dtype`` is not given, infer the data type from the other input arguments.
    split: int or None, optional
        The axis along which the array is split and distributed; ``None`` means no distribution.
    device : str or Device, optional
        Specifies the :class:`~heat.core.devices.Device` the array shall be allocated on, defaults to globally set
        default device.
    comm: Communication, optional
        Handle to the nodes holding distributed parts or copies of this array.

    See Also
    --------
    :func:`arange` : Similar to :func:`linspace`, with the step size specified instead of the
        number of samples. Note that, when used with a float endpoint, the endpoint may or may not be included.

    :func:`linspace` : Similar to ``logspace``, but with the samples uniformly distributed in linear space, instead of
        log space.

    Examples
    --------
    >>> ht.logspace(2.0, 3.0, num=4)
    DNDarray([ 100.0000,  215.4434,  464.1590, 1000.0000], dtype=ht.float32, device=cpu:0, split=None)
    >>> ht.logspace(2.0, 3.0, num=4, endpoint=False)
    DNDarray([100.0000, 177.8279, 316.2278, 562.3413], dtype=ht.float32, device=cpu:0, split=None)
    >>> ht.logspace(2.0, 3.0, num=4, base=2.0)
    DNDarray([4.0000, 5.0397, 6.3496, 8.0000], dtype=ht.float32, device=cpu:0, split=None)
    """
    y = linspace(start, stop, num=num, endpoint=endpoint, split=split, device=device, comm=comm)
    if dtype is None:
        return pow(base, y)
    return pow(base, y).astype(dtype, copy=False)


def meshgrid(*arrays: Sequence[DNDarray], indexing: str = "xy") -> List[DNDarray]:
    """
    Returns coordinate matrices from coordinate vectors.

    Parameters
    ----------
    arrays : Sequence[ DNDarray ]
        one-dimensional arrays representing grid coordinates. If exactly one vector is distributed, the returned matrices will
        reflect this distribution.
    indexing : str, optional
        Cartesian ‘xy’ or matrix ‘ij’ indexing of output. It is ignored if zero or one one-dimensional arrays are provided. Default: 'xy' .

    Raises
    ------
    ValueError
        If `indexing` is not 'xy' or 'ij'.
    ValueError
        If more than one input vector is distributed.

    Examples
    --------
    >>> x = ht.arange(4)
    >>> y = ht.arange(3)
    >>> xx, yy = ht.meshgrid(x, y)
    >>> xx
    DNDarray(MPI-rank: 0, Shape: [3, 4], Split: None, Local Shape: (3, 4), Device: cpu:0, Dtype: int32, Data:
         [[0, 1, 2, 3],
          [0, 1, 2, 3],
          [0, 1, 2, 3]])
    >>> yy
    DNDarray(MPI-rank: 0, Shape: [3, 4], Split: None, Local Shape: (3, 4), Device: cpu:0, Dtype: int32, Data:
         [[0, 0, 0, 0],
          [1, 1, 1, 1],
          [2, 2, 2, 2]])

    >>> x = ht.arange(4, split=0)
    >>> xx, yy = ht.meshgrid(x, y)
    >>> xx
    DNDarray(MPI-rank: 0, Shape: [3, 4], Split: 1, Local Shape: (3, 4), Device: cpu:0, Dtype: int32, Data:
         [[0, 1, 2, 3],
          [0, 1, 2, 3],
          [0, 1, 2, 3]])

    >>> xx, yy = ht.meshgrid(x, y, indexing="ij")
    >>> xx
    DNDarray(MPI-rank: 0, Shape: (4, 3), Split: 0, Local Shape: (4, 3), Device: cpu:0, Dtype: int32, Data:
         [[0, 0, 0],
          [1, 1, 1],
          [2, 2, 2],
          [3, 3, 3]])
    """
    split = None

    if indexing not in ["xy", "ij"]:
        raise ValueError("Valid values for `indexing` are 'xy' and 'ij'.")

    if len(arrays) == 0:
        return []

    arrays = sanitize_sequence(arrays)

    for idx, array in enumerate(arrays):
        sanitize_in(array)
        if array.split is not None:
            if split is not None:
                raise ValueError("Only one input array can be distributed!")
            split = idx

    grids = torch.meshgrid(*(array.larray for array in arrays), indexing=indexing)

    shape = tuple(array.size for array in arrays)
    if indexing == "xy" and len(shape) > 1:
        shape = list(shape)
        shape[0], shape[1] = shape[1], shape[0]
        if split == 0:
            split = 1
        elif split == 1:
            split = 0

    return [
        DNDarray(
            array=grid,
            gshape=shape,
            dtype=types.heat_type_of(grid),
            split=split,
            device=devices.sanitize_device(grid.device.type),
            comm=sanitize_comm(None),
            balanced=True,
        )
        for grid in grids
    ]


def ones(
    shape: Union[int, Sequence[int]],
    dtype: Type[datatype] = types.float32,
    split: Optional[int] = None,
    device: Optional[Device] = None,
    comm: Optional[Communication] = None,
    order: str = "C",
) -> DNDarray:
    """
    Returns a new :class:`~heat.core.dndarray.DNDarray` of given shape and data type filled with one. May be allocated
    split up across multiple nodes along the specified axis.

    Parameters
    ----------
    shape : int or Sequence[int,...]
        Desired shape of the output array, e.g. 1 or (1, 2, 3,).
    dtype : datatype, optional
        The desired HeAT data type for the array.
    split : int or None, optional
        The axis along which the array is split and distributed; ``None`` means no distribution.
    device : str or Device, optional
        Specifies the :class:`~heat.core.devices.Device` the array shall be allocated on, defaults to globally set
        default device.
    comm : Communication, optional
        Handle to the nodes holding distributed parts or copies of this array.
    order: str, optional
        Options: ``'C'`` or ``'F'``. Specifies the memory layout of the newly created array. Default is ``order='C'``,
        meaning the array will be stored in row-major order (C-like). If ``order=‘F’``, the array will be stored in
        column-major order (Fortran-like).

    Raises
    ------
    NotImplementedError
        If order is one of the NumPy options ``'K'`` or ``'A'``.

    Examples
    --------
    >>> ht.ones(3)
    DNDarray([1., 1., 1.], dtype=ht.float32, device=cpu:0, split=None)
    >>> ht.ones(3, dtype=ht.int)
    DNDarray([1, 1, 1], dtype=ht.int32, device=cpu:0, split=None)
    >>> ht.ones(
    ...     (
    ...         2,
    ...         3,
    ...     )
    ... )
    DNDarray([[1., 1., 1.],
          [1., 1., 1.]], dtype=ht.float32, device=cpu:0, split=None)
    """
    # TODO: implement 'K' option when torch.clone() fix to preserve memory layout is released.
    return __factory(shape, dtype, split, torch.ones, device, comm, order)


def ones_like(
    a: DNDarray,
    dtype: Optional[Type[datatype]] = None,
    split: Optional[int] = None,
    device: Optional[Device] = None,
    comm: Optional[Communication] = None,
    order: str = "C",
) -> DNDarray:
    """
    Returns a new :class:`~heat.core.dndarray.DNDarray` filled with ones with the same type,
    shape, data distribution and device of the input object. Data type, data distribution axis, and device can be explicitly overridden.

    Parameters
    ----------
    a : DNDarray
        The shape, data-type, split axis and device of ``a`` define these same attributes of the returned array.
    dtype : datatype, optional
        Overrides the data type of the result.
    split: int or None, optional
        The axis along which the array is split and distributed; defaults to `a.split`.
    device : str or Device, optional
        Specifies the :class:`~heat.core.devices.Device` the array shall be allocated on, defaults to `a.device`.
    comm: Communication, optional
        Handle to the nodes holding distributed parts or copies of this array.
    order: str, optional
        Options: ``'C'`` or ``'F'``. Specifies the memory layout of the newly created array. Default is ``order='C'``,
        meaning the array will be stored in row-major order (C-like). If ``order=‘F’``, the array will be stored in
        column-major order (Fortran-like).

    Raises
    ------
    NotImplementedError
        If order is one of the NumPy options ``'K'`` or ``'A'``.

    Examples
    --------
    >>> x = ht.zeros(
    ...     (
    ...         2,
    ...         3,
    ...     )
    ... )
    >>> x
    DNDarray([[0., 0., 0.],
              [0., 0., 0.]], dtype=ht.float32, device=cpu:0, split=None)
    >>> ht.ones_like(x)
    DNDarray([[1., 1., 1.],
              [1., 1., 1.]], dtype=ht.float32, device=cpu:0, split=None)
    """
    return __factory_like(a, dtype, split, ones, device, comm, order=order)


def zeros(
    shape: Union[int, Sequence[int]],
    dtype: Type[datatype] = types.float32,
    split: Optional[int] = None,
    device: Optional[Device] = None,
    comm: Optional[Communication] = None,
    order: str = "C",
) -> DNDarray:
    """
    Returns a new :class:`~heat.core.dndarray.DNDarray` of given shape and data type filled with zero values.
    May be allocated split up across multiple nodes along the specified axis.

    Parameters
    ----------
    shape : int or Sequence[int,...]
        Desired shape of the output array, e.g. 1 or (1, 2, 3,).
    dtype : datatype
        The desired HeAT data type for the array.
    split: int or None, optional
        The axis along which the array is split and distributed; ``None`` means no distribution.
    device : str or Device, optional
        Specifies the :class:`~heat.core.devices.Device` the array shall be allocated on, defaults to globally set
        default device.
    comm: Communication, optional
        Handle to the nodes holding distributed parts or copies of this array.
    order: str, optional
        Options: ``'C'`` or ``'F'``. Specifies the memory layout of the newly created array. Default is ``order='C'``,
        meaning the array will be stored in row-major order (C-like). If ``order=‘F’``, the array will be stored in
        column-major order (Fortran-like).

    Raises
    ------
    NotImplementedError
        If order is one of the NumPy options ``'K'`` or ``'A'``.

    Examples
    --------
    >>> ht.zeros(3)
    DNDarray([0., 0., 0.], dtype=ht.float32, device=cpu:0, split=None)
    >>> ht.zeros(3, dtype=ht.int)
    DNDarray([0, 0, 0], dtype=ht.int32, device=cpu:0, split=None)
    >>> ht.zeros(
    ...     (
    ...         2,
    ...         3,
    ...     )
    ... )
    DNDarray([[0., 0., 0.],
              [0., 0., 0.]], dtype=ht.float32, device=cpu:0, split=None)
    """
    # TODO: implement 'K' option when torch.clone() fix to preserve memory layout is released.
    return __factory(shape, dtype, split, torch.zeros, device, comm, order=order)


def zeros_like(
    a: DNDarray,
    dtype: Optional[Type[datatype]] = None,
    split: Optional[int] = None,
    device: Optional[Device] = None,
    comm: Optional[Communication] = None,
    order: str = "C",
) -> DNDarray:
    """
    Returns a new :class:`~heat.core.dndarray.DNDarray` filled with zeros with the same type, shape, data
    distribution, and device of the input object. Data type, data distribution axis, and device can be explicitly overridden.

    Parameters
    ----------
    a : DNDarray
        The shape, data-type, split axis, and device  of ``a`` define these same attributes of the returned array.
    dtype : datatype, optional
        Overrides the data type of the result.
    split: int or None, optional
        The axis along which the array is split and distributed; defaults to `a.split`.
    device : str or Device, optional
        Specifies the :class:`~heat.core.devices.Device` the array shall be allocated on, defaults to `a.device`.
    comm: Communication, optional
        Handle to the nodes holding distributed parts or copies of this array.
    order: str, optional
        Options: ``'C'`` or ``'F'``. Specifies the memory layout of the newly created array. Default is ``order='C'``,
        meaning the array will be stored in row-major order (C-like). If ``order=‘F’``, the array will be stored in
        column-major order (Fortran-like).

    Raises
    ------
    NotImplementedError
        If order is one of the NumPy options ``'K'`` or ``'A'``.

    Examples
    --------
    >>> x = ht.ones(
    ...     (
    ...         2,
    ...         3,
    ...     )
    ... )
    >>> x
    DNDarray([[1., 1., 1.],
              [1., 1., 1.]], dtype=ht.float32, device=cpu:0, split=None)
    >>> ht.zeros_like(x)
    DNDarray([[0., 0., 0.],
              [0., 0., 0.]], dtype=ht.float32, device=cpu:0, split=None)
    """
    # TODO: implement 'K' option when torch.clone() fix to preserve memory layout is released.
    return __factory_like(a, dtype, split, zeros, device, comm, order=order)
