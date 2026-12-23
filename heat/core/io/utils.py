"""Helpers shared by the file-format specific modules of :mod:`heat.core.io`."""

from __future__ import annotations

import contextlib
import fnmatch
import functools
import os
import warnings
from typing import Callable, Iterator, List, Optional, Tuple, Type, Union

import numpy as np
import torch

from .. import devices
from .. import factories
from ..communication import Communication, MPI, MPI_WORLD, MPICommunication, sanitize_comm
from ..devices import Device
from ..dndarray import DNDarray
from ..types import datatype

__all__: List[str] = []

#: File access modes accepted by the writing functions.
VALID_WRITE_MODES = frozenset(["w", "a", "r+"])

# Distinct from the default tag 0, so that no unrelated message can pass for the token of
# :func:`serialized_writes`.
_TOKEN_TAG = 2536


def size_from_slice(size: int, s: slice) -> Tuple[int, int]:
    """
    Determines the size of a slice object.

    Parameters
    ----------
    size : int
        The size of the array the slice object is applied to.
    s : slice
        The slice object to determine the size of.

    Returns
    -------
    int
        The size of the sliced object.
    int
        The start index of the slice object.
    """
    new_range = range(size)[s]
    return len(new_range), new_range.start if len(new_range) > 0 else 0


def compose_slices(outer: slice, inner: slice, length: int) -> slice:
    """
    Returns the single slice equivalent to applying ``inner`` after ``outer``.

    That is, for any sequence ``x`` of length ``length``,
    ``x[compose_slices(outer, inner, length)] == x[outer][inner]``. This lets a
    distributed read fetch only the process-local region from disk, instead of
    materializing the whole user-requested slice on every process first.

    Parameters
    ----------
    outer : slice
        The slice applied first, relative to an axis of length ``length``.
    inner : slice
        The slice applied second, relative to the result of ``outer``.
    length : int
        Length of the axis ``outer`` applies to.

    Returns
    -------
    slice
        The composed slice.
    """
    start, stop, step = outer.indices(length)
    inner_start, inner_stop, inner_step = inner.indices(len(range(start, stop, step)))

    count = len(range(inner_start, inner_stop, inner_step))
    if count == 0:
        return slice(0, 0)

    composed_step = step * inner_step
    composed_start = start + inner_start * step
    composed_stop: Optional[int] = composed_start + count * composed_step
    if composed_stop is not None and composed_stop < 0:
        # a negative stop would wrap around to the end; the walk runs off the front
        composed_stop = None
    return slice(composed_start, composed_stop, composed_step)


def sanitize_load_args(
    path: str,
    split: Optional[int],
    device: Optional[Union[str, Device]],
    comm: Optional[Communication],
) -> Tuple[Device, Communication]:
    """
    Validates the arguments every loader shares, and returns the sanitized device and comm.

    Parameters
    ----------
    path : str
        Path to read from.
    split : int or None
        Axis along which the data is to be distributed.
    device : str or Device, optional
        The device to place the data on, defaults to the globally set default.
    comm : Communication, optional
        The communication to distribute the data with, defaults to the global default.

    Returns
    -------
    Device
        The sanitized device.
    Communication
        The sanitized communication.

    Raises
    ------
    TypeError
        If ``path`` is not a string, or ``split`` is neither None nor an integer.
    """
    if not isinstance(path, str):
        raise TypeError(f"path must be str, not {type(path)}")
    if split is not None and not isinstance(split, int):
        raise TypeError(f"split must be None or int, not {type(split)}")
    return devices.sanitize_device(device), sanitize_comm(comm)


def sanitize_save_args(data: DNDarray, path: str, mode: Optional[str] = None) -> None:
    """
    Validates the arguments every saver shares.

    Parameters
    ----------
    data : DNDarray
        The data to be saved.
    path : str
        Path to write to.
    mode : str, optional
        File access mode, one of ``'w'``, ``'a'``, ``'r+'``. Not checked if None.

    Raises
    ------
    TypeError
        If ``data`` is not a DNDarray, or ``path`` is not a string.
    ValueError
        If the access mode is not understood.
    """
    if not isinstance(data, DNDarray):
        raise TypeError(f"data must be heat tensor, not {type(data)}")
    if not isinstance(path, str):
        raise TypeError(f"path must be str, not {type(path)}")
    if mode is not None and mode not in VALID_WRITE_MODES:
        raise ValueError(f"mode was {mode}, not in possible modes {VALID_WRITE_MODES}")


@functools.lru_cache(maxsize=None)
def warn_serial_io(library: str) -> None:
    """
    Warns once per ``library``, on rank 0, that writes fall back to serial I/O.

    Parameters
    ----------
    library : str
        Name of the library that lacks parallel I/O support, e.g. ``"h5py"``.
    """
    if MPI_WORLD.rank == 0:
        warnings.warn(
            f"{library} does not support parallel I/O, falling back to slower serial I/O",
            ImportWarning,
        )


@contextlib.contextmanager
def collective_errors(comm: MPICommunication) -> Iterator[None]:
    """
    Makes an exception raised in the body on any process raise on every process.

    Every process of ``comm`` must enter the block, and leaves it either normally on all
    of them or with an exception on all of them, see :func:`propagate_failure`.

    Parameters
    ----------
    comm : MPICommunication
        The communicator whose processes participate.

    Raises
    ------
    Exception
        Whatever the body raised, on every process.
    """
    try:
        yield
    except Exception as error:  # noqa: BLE001
        propagate_failure(comm, comm.rank + 1, error)
    else:
        propagate_failure(comm, 0)


@contextlib.contextmanager
def serialized_writes(comm: MPICommunication) -> Iterator[bool]:
    """
    Runs the body one process at a time, in rank order, for backends without parallel I/O.

    A token is passed around the ring of processes: every process but rank 0 waits for it
    from its predecessor before running the body, and hands it on afterwards. Rank 0 runs
    first, so it is the one that has to create the file, the others should open it with
    mode ``"r+"``. The block yields whether this process should write, which is False once
    a predecessor has failed. A failure on any process raises on every process.

    Parameters
    ----------
    comm : MPICommunication
        The communicator whose processes participate.

    Yields
    ------
    bool
        Whether no predecessor has failed, i.e. this process should write.

    Raises
    ------
    Exception
        Whatever the body raised, on every process.
    """
    rank, size = comm.rank, comm.size
    token = comm.recv(source=rank - 1, tag=_TOKEN_TAG) if rank > 0 else 0
    failed, error = 0, None
    try:
        yield token == 0
    except Exception as exc:  # noqa: BLE001
        failed, error = rank + 1, exc
    if size > 1:
        comm.send(token or failed, dest=(rank + 1) % size, tag=_TOKEN_TAG)
        if rank == 0:
            comm.recv(source=size - 1, tag=_TOKEN_TAG)
    propagate_failure(comm, failed, error)


def write_slices(data: DNDarray) -> Tuple[slice, ...]:
    """
    Returns the global region of ``data`` that this process writes to a file.

    For split data that is the local shard, which need not be balanced. Every process holds
    all of replicated data, so each writes its chunk along axis 0.

    Parameters
    ----------
    data : DNDarray
        The data to be written. Must have at least one dimension.

    Returns
    -------
    Tuple[slice, ...]
        One slice per axis of ``data``.
    """
    if data.split is None:
        return tuple(data.comm.chunk(data.gshape, 0)[2])
    counts, displs = data.counts_displs()
    rank = data.comm.rank
    slices = [slice(None)] * data.ndim
    slices[data.split] = slice(displs[rank], displs[rank] + counts[rank])
    return tuple(slices)


def propagate_failure(
    comm: MPICommunication, failed: int, error: Optional[BaseException] = None
) -> None:
    """
    Re-raises ``error`` on every process if any process reported a failure.

    Parameters
    ----------
    comm : MPICommunication
        The communicator whose processes participate.
    failed : int
        ``0`` if this process succeeded, otherwise its rank plus one.
    error : BaseException, optional
        The exception this process caught, if it failed.

    Raises
    ------
    BaseException
        The original exception on the reporting rank. Peers raise a copy of it, with the
        note ``"raised by process rank <root>"`` added, or a ``RuntimeError`` naming the
        rank and the error if it cannot be pickled.
    """
    failed = comm.allreduce(failed, op=MPI.MAX)
    if not failed:
        return
    root = failed - 1
    if comm.rank == root:
        assert error is not None
        if comm.size > 1:
            try:
                diagnostic = f"{type(error).__name__}: {error}"
            except Exception:  # noqa: BLE001
                diagnostic = type(error).__name__
            try:
                payload = MPI.pickle.dumps(error)
            except Exception:  # noqa: BLE001
                payload = None
            comm.bcast((payload, diagnostic), root=root)
        raise error

    payload, diagnostic = comm.bcast(None, root=root)
    if payload is not None:
        try:
            remote_error = MPI.pickle.loads(payload)
        except Exception:  # noqa: BLE001
            pass
        else:
            remote_error.add_note(f"raised by process rank {root}")
            raise remote_error from None
    raise RuntimeError(f"raised by process rank {root}: {diagnostic}") from None


def split_file_indices(n_files: int, rank: int, size: int) -> Tuple[int, int]:
    """
    Distributes ``n_files`` files over ``size`` processes as evenly as possible.

    Returns the index of this process' first file and the number of files it is to read.

    Parameters
    ----------
    n_files : int
        Total number of files to distribute.
    rank : int
        Rank of the calling process.
    size : int
        Number of processes to distribute over.

    Returns
    -------
    int
        Index of this process' first file.
    int
        Number of files this process is to read.
    """
    remainder = n_files % size
    if rank < remainder:
        n_for_procs = n_files // size + 1
        return rank * n_for_procs, n_for_procs
    n_for_procs = n_files // size
    return rank * n_for_procs + remainder, n_for_procs


def load_from_folder(
    path: str,
    pattern: str,
    reader: Callable[[str], np.ndarray],
    format_name: str,
    dtype: Type[datatype],
    split: Optional[int] = 0,
    device: Optional[Union[str, Device]] = None,
    comm: Optional[Communication] = None,
) -> DNDarray:
    """
    Loads every file in ``path`` matching ``pattern`` into a single ``DNDarray``.

    The files are distributed over the processes, read locally, and concatenated along
    ``split``.

    Parameters
    ----------
    path : str
        Path to the directory holding the files.
    pattern : str
        Filename glob selecting the files to read, e.g. ``"*.npy"``.
    reader : Callable[[str], np.ndarray]
        Reads a single file into a numpy array.
    format_name : str
        Human-readable name of the file format, used in error messages.
    dtype : datatype
        Data type of the resulting array.
    split : int or None
        Axis along which to concatenate the loaded arrays. Use ``None`` to flatten
        when running on a single process.
    device : str or Device, optional
        The device id on which to place the data, defaults to the globally set default.
    comm : Communication, optional
        The communication to use for the data distribution, defaults to the global default.

    Returns
    -------
    DNDarray
        The concatenated data, split along ``split``.

    Raises
    ------
    TypeError
        If any of the input parameters are not of correct type.
    ValueError
        If no matching files were found or ``split`` is None on multiple processes.
    RuntimeError
        If there are more processes than files.
    """
    device, array_comm = sanitize_load_args(path, split, device, comm)

    if split is None and array_comm.is_distributed():
        raise ValueError("split=None is only supported on a single process")

    with collective_errors(array_comm):
        # os.listdir does not guarantee the same order on every process
        file_list = sorted(file for file in os.listdir(path) if fnmatch.fnmatch(file, pattern))
        n_files = len(file_list)
        if n_files == 0:
            raise ValueError(f"No {format_name} files were found")
        if n_files < array_comm.size:
            raise RuntimeError("Number of processes can't exceed number of files")

        idx, n_for_procs = split_file_indices(n_files, array_comm.rank, array_comm.size)
        arrays = [reader(os.path.join(path, file)) for file in file_list[idx : idx + n_for_procs]]
        larray = torch.from_numpy(np.concatenate(arrays, split))

    return factories.array(
        larray,
        dtype=dtype,
        device=device,
        is_split=split,
        comm=array_comm,
    )
