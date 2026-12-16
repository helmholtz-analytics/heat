"""Reading and writing Heat arrays in the HDF5 format."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Type, Union

import numpy as np
import torch

from .. import devices
from .. import factories
from .. import types
from .._config import hdf5_has_mpi, is_installed, require_dependency
from ..communication import Communication, sanitize_comm
from ..devices import Device
from ..dndarray import DNDarray
from ..stride_tricks import sanitize_axis
from ..types import datatype
from ._registry import register_format, supports
from .utils import (
    collective_errors,
    compose_slices,
    sanitize_load_args,
    sanitize_save_args,
    serialized_writes,
    warn_serial_io,
    write_slices,
)

__all__ = ["supports_hdf5"]
if is_installed("h5py"):
    __all__.extend(["load_hdf5", "save_hdf5", "load_multiple_hdf5"])

#: File extensions handled by this module.
EXTENSIONS = frozenset([".h5", ".hdf5"])


def supports_hdf5() -> bool:
    """
    Returns ``True`` if Heat supports reading from and writing to HDF5 files, ``False`` otherwise.

    .. deprecated:: 1.10.0
        Use :func:`heat.io.supports` instead, e.g. ``ht.io.supports("hdf5")``.

    Returns
    -------
    bool
        Whether h5py can be imported.
    """
    warnings.warn(
        "supports_hdf5() is deprecated and will be removed in a future release; "
        "use ht.io.supports('hdf5') instead",
        DeprecationWarning,
        stacklevel=2,
    )
    return supports("hdf5")


def load_hdf5(
    path: str,
    dataset: str,
    dtype: Optional[Type[datatype]] = None,
    slices: Optional[Sequence[Optional[slice]]] = None,
    split: Optional[int] = None,
    device: Optional[Union[str, Device]] = None,
    comm: Optional[Communication] = None,
) -> DNDarray:
    """
    Loads data from an HDF5 file.

    The data may be distributed among multiple processing nodes via the ``split`` flag.

    Parameters
    ----------
    path : str
        Path to the HDF5 file to be read.
    dataset : str
        Name of the dataset to be read.
    dtype : datatype, optional
        Data type of the resulting array, defaults to the loaded datasets type.
    slices : Sequence[slice or None], optional
        Load only the specified slices of the dataset, one per leading axis. ``None``
        selects a whole axis. Only slices with a step of 1 are supported.
    split : int or None, optional
        The axis along which the data is distributed among the processing cores.
    device : str or Device, optional
        The device id on which to place the data, defaults to globally set default device.
    comm : Communication, optional
        The communicator used for distribution and error propagation. Every rank in it
        must call the loader. Defaults to the global communicator.

    Returns
    -------
    DNDarray
        The data read from the dataset.

    Raises
    ------
    TypeError
        If any of the input parameters are not of correct type.
    ValueError
        If ``slices`` has more entries than the dataset has dimensions, or a slice has a
        step other than 1.
    OSError
        If the file cannot be read, on every process.
    KeyError
        If the dataset does not exist, on every process.

    See Also
    --------
    :func:`save_hdf5` : Saves data to an HDF5 file.
    :func:`load_multiple_hdf5` : Loads multiple HDF5 files into one DNDarray.

    Examples
    --------
    >>> a = ht.load_hdf5("data.h5", dataset="DATA")
    >>> a.shape
    [0/1] (5,)
    [1/1] (5,)
    >>> a.lshape
    [0/1] (5,)
    [1/1] (5,)
    >>> b = ht.load_hdf5("data.h5", dataset="DATA", split=0)
    >>> b.shape
    [0/1] (5,)
    [1/1] (5,)
    >>> b.lshape
    [0/1] (3,)
    [1/1] (2,)

    For a rank-local read, use a single-rank communicator:

    >>> local = ht.load_hdf5("data.h5", dataset="DATA", comm=ht.MPI_SELF)

    Using the slicing argument:

    >>> not_sliced = ht.load_hdf5("other_data.h5", dataset="DATA", split=0)
    >>> not_sliced.shape
    [0/1] (10, 2)
    [1/1] (10, 2)
    >>> not_sliced.lshape
    [0/1] (5, 2)
    [1/1] (5, 2)
    >>> not_sliced.larray
    [0/1] tensor([[0, 1],
    [0/1]         [2, 3],
    [0/1]         [4, 5],
    [0/1]         [6, 7],
    [0/1]         [8, 9]])
    [1/1] tensor([[10, 11],
    [1/1]         [12, 13],
    [1/1]         [14, 15],
    [1/1]         [16, 17],
    [1/1]         [18, 19]])

    >>> sliced = ht.load_hdf5("other_data.h5", dataset="DATA", split=0, slices=[slice(8)])
    >>> sliced.shape
    [0/1] (8, 2)
    [1/1] (8, 2)
    >>> sliced.lshape
    [0/1] (4, 2)
    [1/1] (4, 2)
    >>> sliced.larray
    [0/1] tensor([[0, 1],
    [0/1]         [2, 3],
    [0/1]         [4, 5],
    [0/1]         [6, 7]])
    [1/1] tensor([[ 8,  9],
    [1/1]         [10, 11],
    [1/1]         [12, 13],
    [1/1]         [14, 15]])

    >>> sliced = ht.load_hdf5(
    ...     "other_data.h5", dataset="DATA", split=0, slices=[slice(2, 8), slice(0, 1)]
    ... )
    >>> sliced.shape
    [0/1] (6, 1)
    [1/1] (6, 1)
    >>> sliced.lshape
    [0/1] (3, 1)
    [1/1] (3, 1)
    >>> sliced.larray
    [0/1] tensor([[4],
    [0/1]         [6],
    [0/1]         [8]])
    [1/1] tensor([[10],
    [1/1]         [12],
    [1/1]         [14]])
    """
    h5py = require_dependency("h5py")
    device, comm = sanitize_load_args(path, split, device, comm)
    if not isinstance(dataset, str):
        raise TypeError(f"dataset must be str, not {type(dataset)}")

    with collective_errors(comm):
        with h5py.File(path, "r") as handle:
            data = handle[dataset]
            dtype = types.canonical_heat_type(data.dtype if dtype is None else dtype)
            requested = [] if slices is None else list(slices)
            if len(requested) > data.ndim:
                raise ValueError(
                    "slices Argument has more arguments than the length of the shape of the "
                    f"dataset. {data.ndim} < {len(requested)}"
                )
            user_slices = [slice(None) if s is None else s for s in requested]
            user_slices.extend(slice(None) for _ in range(data.ndim - len(user_slices)))
            if any(s.step not in (None, 1) for s in user_slices):
                raise ValueError("Slices with step != 1 are not supported")
            gshape = tuple(len(range(*s.indices(n))) for s, n in zip(user_slices, data.shape))
            split = sanitize_axis(gshape, split)
            _, local_shape, local_slices = comm.chunk(gshape, split)
            if 0 in local_shape:
                larray = torch.empty(
                    local_shape, dtype=dtype.torch_type(), device=device.torch_device
                )
            else:
                # read only the local region of the requested slices from disk
                read_slices = tuple(
                    compose_slices(user_slice, local_slice, length)
                    for user_slice, local_slice, length in zip(
                        user_slices, local_slices, data.shape
                    )
                )
                larray = torch.tensor(
                    data[read_slices], dtype=dtype.torch_type(), device=device.torch_device
                )

    return DNDarray(larray, gshape, dtype, split, device, comm, balanced=True)


def save_hdf5(
    data: DNDarray,
    path: str,
    dataset: str,
    mode: str = "w",
    dtype: Optional[Union[str, torch.dtype, Type[datatype]]] = None,
    **kwargs: Any,
) -> None:
    """
    Saves ``data`` to an HDF5 file.

    Uses parallel I/O if h5py was built with MPI support. Otherwise the processes write
    split data one after another, and rank 0 alone writes data that is not split. The
    call is collective: a failure on any process raises on every process.

    Parameters
    ----------
    data : DNDarray
        The data to be saved on disk.
    path : str
        Path to the HDF5 file to be written.
    dataset : str
        Name of the dataset the data is saved to.
    mode : str, optional
        File access mode, one of ``'w'``, ``'a'``, ``'r+'``.
    dtype : datatype or torch.dtype or str, optional
        Data type of the saved data, defaults to the data type of ``data``.
    **kwargs : Any
        Additional arguments passed to :meth:`h5py.Group.create_dataset`.

    Raises
    ------
    TypeError
        If any of the input parameters are not of correct type.
    ValueError
        If the access mode is not understood.
    OSError
        If the file cannot be written, on every process.

    See Also
    --------
    :func:`load_hdf5` : Loads data from an HDF5 file.

    Examples
    --------
    >>> x = ht.arange(100, split=0)
    >>> ht.save_hdf5(x, "data.h5", dataset="DATA")
    """
    h5py = require_dependency("h5py")
    sanitize_save_args(data, path, mode)
    if not isinstance(dataset, str):
        raise TypeError(f"dataset must be str, not {type(dataset)}")

    # this process writes its shard of split data, or its axis-0 chunk of unsplit data
    is_split = data.split is not None
    slices = write_slices(data)

    if dtype is None:
        dtype = data.dtype
    if isinstance(dtype, torch.dtype):
        dtype_name = str(dtype).split(".")[-1]
    elif isinstance(dtype, str):
        dtype_name = dtype
    else:
        dtype_name = dtype.__name__

    # attempt to perform parallel I/O if possible
    if hdf5_has_mpi():
        with collective_errors(data.comm):
            with h5py.File(path, mode, driver="mpio", comm=data.comm.handle) as handle:
                dset = handle.create_dataset(dataset, data.shape, dtype=dtype_name, **kwargs)
                dset[slices] = (data.larray if is_split else data.larray[slices]).cpu().numpy()

    # otherwise the writes have to be serialized: rank 0 creates the file and writes its own
    # chunk, then hands a token around the ring; unsplit data is written by rank 0 alone
    else:
        warn_serial_io("h5py")
        rank = data.comm.rank
        if is_split:
            with serialized_writes(data.comm) as write:
                if write:
                    with h5py.File(path, mode if rank == 0 else "r+") as handle:
                        if rank == 0:
                            handle.create_dataset(dataset, data.shape, dtype=dtype_name, **kwargs)
                        handle[dataset][slices] = data.larray.cpu().numpy()
        else:
            with collective_errors(data.comm):
                if rank == 0:
                    with h5py.File(path, mode) as handle:
                        dset = handle.create_dataset(
                            dataset, data.shape, dtype=dtype_name, **kwargs
                        )
                        dset[...] = data.larray.cpu().numpy()


def load_multiple_hdf5(
    folder: str | Path,
    dataset: str,
    dtype: Optional[Type[datatype]] = None,
    sorting_func: Callable[[list[Path]], list[Path]] | None = None,
    device: Optional[str | Device] = None,
    comm: Optional[Communication] = None,
) -> DNDarray:
    """
    Loads all ``.h5`` and ``.hdf5`` files in a directory into one DNDarray.

    The arrays from the different files are concatenated along axis 0, which is also the
    split axis of the result, so all files must agree on every other axis. The files are
    concatenated in the order given by ``sorting_func``, or in sorted order by default.
    Extensions are matched case-insensitively. Every process reads only the files that
    overlap its own rows; processes beyond the number of rows hold empty shards.

    Parameters
    ----------
    folder : str or Path
        Directory containing the ``.h5`` or ``.hdf5`` files.
    dataset : str
        Name of the dataset to load from each file.
    dtype : datatype, optional
        Data type of the resulting array. By default, the largest data type found across
        all files is used.
    sorting_func : Callable[[list[Path]], list[Path]], optional
        Orders the files before they are concatenated. Defaults to :func:`sorted`.
    device : str or Device, optional
        The device id on which to place the data, defaults to globally set default device.
    comm : Communication, optional
        The communicator used for distribution and error propagation. Every rank in it
        must call the loader. Defaults to the global communicator.

    Returns
    -------
    DNDarray
        The concatenated data, split along axis 0.

    Raises
    ------
    TypeError
        If any of the input parameters are not of correct type.
    ValueError
        If ``folder`` is not a directory or holds no HDF5 files, or if the datasets
        differ in their number of dimensions or in the size of any axis other than 0.
    OSError
        If a file cannot be read, on every process.
    KeyError
        If a file holds no dataset ``dataset``, on every process.

    See Also
    --------
    :func:`load_hdf5` : Loads data from a single HDF5 file.
    :func:`load_npy_from_path` : Loads multiple .npy files into one DNDarray.

    Examples
    --------
    Assuming ``h5_dir`` holds four files, each with a dataset ``"DATA"`` of shape
    ``(3, 2)``:

    >>> a = ht.load_multiple_hdf5("h5_dir", dataset="DATA", dtype=ht.float32)
    >>> a.lshape
    [0/1] (6, 2)
    [1/1] (6, 2)
    >>> a.split
    [0/1] 0
    [1/1] 0

    For a rank-local read, use a single-rank communicator:

    >>> local = ht.load_multiple_hdf5("h5_dir", dataset="DATA", comm=ht.MPI_SELF)
    """
    h5py = require_dependency("h5py")
    if not isinstance(folder, (str, Path)):
        raise TypeError(f"path must be an String or Path, not {type(folder)}")
    if not isinstance(dataset, str):
        raise TypeError(f"dataset must be a string not, {type(dataset)}")
    if not callable(sorting_func) and sorting_func is not None:
        raise TypeError(f"sorting_func must be None or Callable, not {type(sorting_func)}")
    device = devices.sanitize_device(device)
    comm = sanitize_comm(comm)

    shapes: list[tuple[int, ...]] = []
    dtypes: list[np.dtype] = []
    with collective_errors(comm):
        if not Path(folder).is_dir():
            raise ValueError("Path must be a Folder")
        files = [file for file in Path(folder).iterdir() if file.suffix.lower() in EXTENSIONS]
        files = sorted(files) if sorting_func is None else sorting_func(files)
        if len(files) == 0:
            raise ValueError("No files inside the directory.")
        for file in files:
            with h5py.File(file, "r") as handle:
                shapes.append(handle[dataset].shape)
                dtypes.append(handle[dataset].dtype)

    if len(set(len(x) for x in shapes)) != 1:
        raise ValueError("Amount of dimensions of all hdf5 files must be the same")

    if dtype is None:
        warnings.warn("No explicit dtype given, will use biggest dtype across all files")
        dtype = types.canonical_heat_type(dtypes[np.argmax([x.itemsize for x in dtypes])])

    shapes_arr = np.array(shapes, dtype=int)
    gshape_arr = np.zeros(shapes_arr.shape[1], dtype=int)

    for i in range(1, len(gshape_arr)):  # rows can be diffrent
        if len(set(shapes_arr[:, i])) != 1:
            raise ValueError(f"Dimension missmatch on ndim {i + 1}")
        gshape_arr[i] = shapes_arr[0][i]
    gshape_arr[0] = shapes_arr[:, 0].sum()
    gshape = tuple(int(n) for n in gshape_arr)

    # global row range [offsets[i], offsets[i + 1]) of every file, intersected with the
    # local row range; a process without rows reads nothing
    with collective_errors(comm):
        offsets = np.concatenate(([0], np.cumsum(shapes_arr[:, 0])))
        data: DNDarray = factories.empty(gshape, dtype=dtype, split=0, device=device, comm=comm)
        _, _, local_slices = comm.chunk(gshape, split=0)
        start, stop = local_slices[0].start, local_slices[0].stop
        for file, file_start, file_stop in zip(files, offsets[:-1], offsets[1:]):
            begin, end = max(start, file_start), min(stop, file_stop)
            if begin < end:
                with h5py.File(file, "r") as handle:
                    data.larray[begin - start : end - start] = torch.from_numpy(
                        handle[dataset][begin - file_start : end - file_start]
                    )
    return data


register_format(
    "hdf5",
    EXTENSIONS,
    dependency="h5py",
    loader=load_hdf5,
    saver=save_hdf5,
)
