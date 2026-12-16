"""Reading and writing Heat arrays as comma-separated values.

The optional ``pandas`` dependency, needed only by :func:`load_csv_from_folder`, is
imported lazily through :func:`heat.core._config.require_dependency` rather than at module
level, so that ``import heat`` does not pay for it.
"""

from __future__ import annotations

import functools
import itertools
import warnings

import os
from typing import Any, Callable, Iterable, List, Optional, Type, Union

import numpy as np
import torch

from .. import factories
from .. import types
from .._config import is_installed, require_dependency
from ..communication import Communication, MPI, MPICommunication
from ..devices import Device
from ..dndarray import DNDarray
from ..statistics import max as smax, min as smin
from ..types import datatype
from ._registry import register_format, supports
from .utils import (
    collective_errors,
    load_from_folder,
    sanitize_load_args,
    sanitize_save_args,
)

__all__ = ["load_csv", "save_csv", "supports_pandas"]
if is_installed("pandas"):
    __all__.append("load_csv_from_folder")

#: File extensions handled by this module.
EXTENSIONS = frozenset([".csv"])

#: Rows parsed or formatted at once. Bounds the memory taken by the Python objects of a
#: row, which is many times that of its values in a tensor.
_BATCH_ROWS = 65536


def load_csv(
    path: str,
    header_lines: int = 0,
    sep: str = ",",
    dtype: Type[datatype] = types.float32,
    encoding: str = "utf-8",
    split: Optional[int] = None,
    device: Optional[Union[str, Device]] = None,
    comm: Optional[Communication] = None,
) -> DNDarray:
    """
    Loads data from a CSV file.

    The data may be distributed among multiple processing nodes via the ``split`` flag.
    With ``split=0`` every process reads only its own portion of the file. With
    ``split=1`` every process reads the file line by line and keeps only its own columns.

    Parameters
    ----------
    path : str
        Path to the CSV file to be read.
    header_lines : int, optional
        The number of lines at the beginning of the file that should not be considered as
        data. Empty lines count too.
    sep : str, optional
        The single ``char`` or ``str`` that separates the values in each row.
    dtype : datatype, optional
        Data type of the resulting array.
    encoding : str, optional
        The type of encoding which will be used to interpret the lines of the csv file as strings.
    split : int or None, optional
        Along which axis the resulting array should be split, one of ``None``, 0 or 1.
        Default is ``None`` which means each node will have the full array.
    device : str or Device, optional
        The device id on which to place the data, defaults to globally set default device.
    comm : Communication, optional
        The communication to use for the data distribution, defaults to global default.

    Returns
    -------
    DNDarray
        The data read from the file.

    Raises
    ------
    TypeError
        If any of the input parameters are not of correct type.
    ValueError
        If ``split`` is not one of ``None``, 0 or 1, ``header_lines`` is negative, a line
        cannot be decoded with ``encoding``, a value cannot be parsed as a number, or the
        lines do not all have the same number of values. A failure on any process raises
        on every process.

    See Also
    --------
    :func:`save_csv` : Saves data to a CSV file.
    :func:`load_csv_from_folder` : Loads multiple .csv files into one DNDarray.

    Notes
    -----
    Lines may end in ``\\n``, ``\\r\\n`` or ``\\r``, also mixed within a file, and empty
    lines are skipped. Every ``split`` reads the same values from a file.

    Examples
    --------
    >>> a = ht.load_csv("heat/datasets/iris.csv", sep=";", split=0)
    >>> a.shape
    [0/3] (150, 4)
    [1/3] (150, 4)
    [2/3] (150, 4)
    [3/3] (150, 4)
    >>> a.lshape
    [0/3] (38, 4)
    [1/3] (38, 4)
    [2/3] (37, 4)
    [3/3] (37, 4)
    >>> b = ht.load_csv("heat/datasets/iris.csv", sep=";", header_lines=10, split=0)
    >>> b.shape
    [0/3] (140, 4)
    [1/3] (140, 4)
    [2/3] (140, 4)
    [3/3] (140, 4)
    >>> b.lshape
    [0/3] (35, 4)
    [1/3] (35, 4)
    [2/3] (35, 4)
    [3/3] (35, 4)
    """
    if not isinstance(sep, str):
        raise TypeError(f"separator must be str, not {type(sep)}")
    if not isinstance(header_lines, int):
        raise TypeError(f"header_lines must int, not {type(header_lines)}")
    if header_lines < 0:
        raise ValueError(f"header_lines must not be negative, but is {header_lines}")
    if split not in [None, 0, 1]:
        raise ValueError(f"split must be in [None, 0, 1], but is {split}")

    device, comm = sanitize_load_args(path, split, device, comm)
    dtype = types.canonical_heat_type(dtype)

    match split:
        case None:
            return _load_csv_split_none(path, header_lines, sep, dtype, encoding, device, comm)
        case 0:
            return _load_csv_split_0(path, header_lines, sep, dtype, encoding, device, comm)
        case _:
            return _load_csv_split_1(path, header_lines, sep, dtype, encoding, device, comm)


def _parse_csv_lines(
    lines: Iterable[str],
    sep: str,
    dtype: Type[datatype],
    device: Device,
    columns: slice = slice(None),
) -> torch.Tensor:
    """
    Parses the non-empty ``lines`` of a CSV file, keeping the values in ``columns``.

    Returns a tensor with one row per non-empty line and one column per kept value.

    Raises
    ------
    ValueError
        If a kept value is not a number, or the lines differ in their number of values.
    """
    batches: List[torch.Tensor] = []
    rows: List[List[float]] = []
    width: Optional[int] = None
    for line in lines:
        # a line may still end in its terminator, whichever it is
        line = line.rstrip("\r\n")
        if not line:
            continue
        values = line.split(sep)
        if width is None:
            width = len(values)
        elif len(values) != width:
            raise ValueError(f"expected {width} values per line, found {len(values)}: {line!r}")
        rows.append([float(val) for val in values[columns]])
        if len(rows) == _BATCH_ROWS:
            batches.append(torch.tensor(rows, dtype=dtype.torch_type()))
            rows = []
    columns_kept = len(range(width or 0)[columns])
    batches.append(torch.tensor(rows, dtype=dtype.torch_type()).reshape((len(rows), columns_kept)))
    return torch.cat(batches).to(device.torch_device)


def _load_csv_split_none(
    path: str,
    header_lines: int,
    sep: str,
    dtype: Type[datatype],
    encoding: str,
    device: Device,
    comm: MPICommunication,
) -> DNDarray:
    """Reads the whole CSV file on every process, see :func:`load_csv`."""
    with collective_errors(comm):
        # universal newlines: lines end in \n, \r\n or \r
        with open(path, encoding=encoding, errors="surrogateescape") as f:
            local = _parse_csv_lines(itertools.islice(f, header_lines, None), sep, dtype, device)
    return factories.array(local, split=None, device=device, comm=comm)


def _load_csv_split_0(
    path: str,
    header_lines: int,
    sep: str,
    dtype: Type[datatype],
    encoding: str,
    device: Device,
    comm: MPICommunication,
) -> DNDarray:
    """
    Reads a CSV file distributed by rows, see :func:`load_csv`.

    The file is cut into one byte range per process, and every process parses the lines
    that start in its range. A line starts at the beginning of the file, after ``\\n``, and
    after a ``\\r`` that is not followed by ``\\n``. Reading the byte before its range too
    lets every process find its line starts on its own. A process whose range holds no line
    start gets an empty shard.
    """
    with collective_errors(comm):
        file_size = os.stat(path).st_size
        counts, displs, _ = comm.counts_displs_shape((file_size, 1), 0)
        begin = displs[comm.rank]
        end = begin + counts[comm.rank]
        with open(path, "rb") as f:
            f.seek(max(begin - 1, 0))
            # a line break in front of the file makes its first byte a line start
            chunk = (b"" if begin else b"\n") + f.read(end - max(begin - 1, 0))
        buffer = np.frombuffer(chunk, dtype=np.uint8)
        # chunk[0] is the byte before `begin`, so chunk[i] is the byte in front of position
        # begin + i; one comparison at a time keeps a single temporary of the chunk's size
        breaks = np.flatnonzero(buffer[:-1] == ord("\n"))
        returns = np.flatnonzero(buffer[:-1] == ord("\r"))
        returns = returns[buffer[returns + 1] != ord("\n")]
        starts = np.union1d(breaks, returns) + begin

    # first line start of every process, -1 if it has none, and its number of line starts
    firsts = comm.allgather((int(starts[0]) if len(starts) else -1, len(starts)))
    skipped = header_lines - sum(count for _, count in firsts[: comm.rank])
    starts = starts[max(skipped, 0) :]
    # the last local line ends where the next process holding a line start begins its first
    stop = next((first for first, _ in firsts[comm.rank + 1 :] if first >= 0), file_size)

    with collective_errors(comm):
        lines: Iterable[str] = ()
        if len(starts):
            with open(path, "rb") as f:
                f.seek(end)
                tail = f.read(stop - end)
            # every line but the last ends inside the chunk; the last one runs into the tail
            bounds = starts - begin + 1
            lines = itertools.chain(
                (
                    chunk[a:b].decode(encoding, "surrogateescape")
                    for a, b in zip(bounds[:-1], bounds[1:])
                ),
                [(chunk[bounds[-1] :] + tail).decode(encoding, "surrogateescape")],
            )
        local = _parse_csv_lines(lines, sep, dtype, device)

    columns = comm.allreduce(local.shape[1], op=MPI.MAX)
    if not len(local):
        local = local.reshape((0, columns))
    data = factories.array(local, is_split=0, device=device, comm=comm)
    data.balance_()
    return data


def _load_csv_split_1(
    path: str,
    header_lines: int,
    sep: str,
    dtype: Type[datatype],
    encoding: str,
    device: Device,
    comm: MPICommunication,
) -> DNDarray:
    """Reads a CSV file distributed by columns, see :func:`load_csv`."""
    with collective_errors(comm):
        # universal newlines: lines end in \n, \r\n or \r
        with open(path, encoding=encoding, errors="surrogateescape") as f:
            lines = itertools.islice(f, header_lines, None)
            # the first non-empty line tells how many columns there are to distribute
            first = next((line for line in lines if line.rstrip("\r\n")), "")
            width = len(first.split(sep)) if first else 0
            counts, displs, _ = comm.counts_displs_shape((1, width), 1)
            columns = slice(displs[comm.rank], displs[comm.rank] + counts[comm.rank])
            rest = itertools.chain([first], lines)
            local = _parse_csv_lines(rest, sep, dtype, device, columns)
    return factories.array(local, is_split=1, device=device, comm=comm)


def save_csv(
    data: DNDarray,
    path: str,
    header_lines: Optional[Iterable[str]] = None,
    sep: str = ",",
    decimals: int = -1,
    encoding: str = "utf-8",
    comm: Optional[Communication] = None,
    truncate: bool = True,
) -> None:
    """
    Saves data to a CSV file.

    Only 1D and 2D data is supported, with any split axis. All processes write their part
    of the data to the file in parallel through MPI-IO.

    Parameters
    ----------
    data : DNDarray
        The DNDarray to be saved to CSV.
    path : str
        Path to the CSV file to be written.
    header_lines : Iterable[str], optional
        Lines to prepend at the beginning of the file. No pound sign or any other comment
        marker will be inserted.
    sep : str, optional
        The separator character used in this CSV.
    decimals : int, optional
        Number of digits after the decimal point. Ignored for integer data. The default,
        -1, writes 7 digits for ``float32`` and 15 digits for ``float64``.
    encoding : str, optional
        The encoding used to write the header lines.
    comm : Communication, optional
        Retained for compatibility. Writes use the communicator of ``data``.
    truncate : bool, optional
        Whether to truncate an existing file before writing, i.e. fully overwrite it.
        The sane default is True. Setting it to False will not shorten files if
        needed and thus may leave garbage at the end of existing files.

    Raises
    ------
    TypeError
        If any of the input parameters are not of correct type.
    ValueError
        If the split axis of ``data`` is not one of ``None``, 0 or 1.

    See Also
    --------
    :func:`load_csv` : Loads data from a CSV file.

    Notes
    -----
    A failure while formatting or writing on any process raises on every process. The file
    may then be partially written.

    Examples
    --------
    >>> x = ht.arange(6, split=0).reshape((3, 2), new_split=0)
    >>> ht.save_csv(x, "data.csv", header_lines=["a,b"])
    >>> print(open("data.csv").read(), end="")
    a,b
    0,1
    2,3
    4,5
    """
    sanitize_save_args(data, path)
    if not isinstance(sep, str):
        raise TypeError(f"separator must be str, not {type(sep)}")
    # check this to allow None
    if not isinstance(header_lines, Iterable) and header_lines is not None:
        raise TypeError(f"header_lines must Iterable[str], not {type(header_lines)}")
    if data.split not in [None, 0, 1]:
        raise ValueError(f"split must be in [None, 0, 1], but is {data.split}")

    header = "".join(
        line if line.endswith("\n") else line + "\n" for line in header_lines or ()
    ).encode(encoding)

    integer = types.issubdtype(data.dtype, types.integer)
    if integer:
        decimals = 0
        if data.size:
            data_min, data_max = smin(data).item(), smax(data).item()
            item_size = int(data_min < 0) + len(str(max(abs(data_min), abs(data_max))))
        else:
            item_size = 1
    else:
        if decimals == -1:
            decimals = 7 if data.dtype is types.float32 else 15
        local_max = 0.0
        has_nonfinite = False
        with collective_errors(data.comm):
            for batch in data.larray.split(_BATCH_ROWS):
                if batch.numel():
                    finite = torch.isfinite(batch)
                    has_nonfinite |= not bool(finite.all())
                    magnitude = torch.where(finite, batch.abs(), 0).max().item()
                    local_max = max(local_max, magnitude)
            # Reserve a sign even when the smallest value is negative zero.
            item_size = 1 + len(f"{local_max:.{decimals}f}")
            if has_nonfinite:
                item_size = max(item_size, len("-inf"), len("nan"))
        item_size = data.comm.allreduce(item_size, op=MPI.MAX)
    fmt = f"%{item_size}" + ("d" if integer else f".{decimals}f")
    # every item is followed by the separator, the last one of a row by a line break instead
    sep_width = len(sep.encode("utf-8"))
    row_width = item_size + 1
    if len(data.shape) > 1:
        row_width = data.shape[1] * (item_size + sep_width) - sep_width + 1

    offset = len(header)  # all splits
    if data.split == 0:
        _, displs = data.counts_displs()
        offset = offset + displs[data.comm.rank] * row_width
    elif data.split == 1:
        _, displs = data.counts_displs()
        offset = offset + displs[data.comm.rank] * (item_size + sep_width)

    if os.path.exists(path) and truncate:
        # avoid truncating and writing at the same time
        with collective_errors(data.comm):
            if data.comm.rank == 0:
                os.truncate(path, 0)

    # MPI.File.Open and Close are collective: a formatting or write error is caught by
    # collective_errors, so every process still reaches Close
    csv_out = MPI.File.Open(data.comm.handle, path, MPI.MODE_WRONLY | MPI.MODE_CREATE)
    try:
        with collective_errors(data.comm):
            if data.comm.rank == 0 and header:
                csv_out.Write_at(0, header)
            if (data.split is not None or data.comm.rank == 0) and data.larray.numel() > 0:
                last = data.split != 1 or displs[data.comm.rank] + data.lshape[1] == data.shape[1]
                for start in range(0, data.lshape[0], _BATCH_ROWS):
                    rows: List[bytes] = []
                    for values in data.larray[start : start + _BATCH_ROWS].tolist():
                        # 1-D data has a single value per row
                        if data.ndim == 1:
                            row = fmt % values
                        else:
                            row = sep.join(fmt % value for value in values)
                        rows.append((row + ("\n" if last else sep)).encode("utf-8"))
                    position = offset + start * row_width
                    if data.split == 1:
                        # every row holds only this process' columns, the rows are not adjacent
                        for i, row_bytes in enumerate(rows):
                            csv_out.Write_at(position + i * row_width, row_bytes)
                    else:
                        # adjacent rows, each exactly row_width bytes long
                        csv_out.Write_at(position, b"".join(rows))
    finally:
        csv_out.Close()
    data.comm.Barrier()


def supports_pandas() -> bool:
    """
    Returns ``True`` if pandas can be imported, ``False`` otherwise.

    .. deprecated:: 1.10.0
        Use :func:`heat.io.supports` instead, e.g. ``ht.io.supports("pandas")``.

    Returns
    -------
    bool
        Whether pandas can be imported.
    """
    warnings.warn(
        "supports_pandas() is deprecated and will be removed in a future release; "
        "use ht.io.supports('pandas') instead",
        DeprecationWarning,
        stacklevel=2,
    )
    return supports("pandas")


def load_csv_from_folder(
    path: str,
    dtype: Type[datatype] = types.int32,
    split: Optional[int] = 0,
    device: Optional[Union[str, Device]] = None,
    comm: Optional[Communication] = None,
    func: Optional[Callable[[Any], Any]] = None,
) -> DNDarray:
    """
    Loads all ``.csv`` files in a directory into one DNDarray.

    The files are sorted by name and distributed over the processes, so every process
    reads only its own files with :func:`pandas.read_csv`. The arrays are then
    concatenated along ``split``, which is also the split axis of the result. Requires
    pandas.

    Parameters
    ----------
    path : str
        Path to the directory in which the ``.csv`` files are located.
    dtype : datatype, optional
        Data type of the resulting array. Default is ``ht.int32``.
    split : int or None, optional
        Axis along which the loaded arrays are concatenated and distributed. Default is 0.
        On a single process, ``None`` flattens the inputs before concatenating.
    device : str or Device, optional
        The device id on which to place the data, defaults to globally set default device.
    comm : Communication, optional
        The communication to use for the data distribution, defaults to global default.
    func : Callable, optional
        Applied to the :class:`pandas.DataFrame` read from each file before it is added
        to the array; must return a ``DataFrame``.

    Returns
    -------
    DNDarray
        The concatenated data, split along ``split``.

    Raises
    ------
    TypeError
        If ``func`` is not callable, ``path`` is not a string or ``split`` is neither
        None nor an integer.
    ValueError
        If ``path`` contains no ``.csv`` files, or ``split`` is None on multiple processes.
    RuntimeError
        If there are more processes than files.

    See Also
    --------
    :func:`load_csv` : Loads data from a single CSV file.
    :func:`load_npy_from_path` : Loads multiple .npy files into one DNDarray.

    Examples
    --------
    Assuming ``csv_dir`` holds four files, each with a header line ``a,b`` and three
    rows of data:

    >>> a = ht.load_csv_from_folder("csv_dir", split=0)
    >>> a.shape
    [0/1] (12, 2)
    [1/1] (12, 2)
    >>> b = ht.load_csv_from_folder("csv_dir", split=0, func=lambda df: df[["b"]])
    >>> b.shape
    [0/1] (12, 1)
    [1/1] (12, 1)
    """
    if (func is not None) and not callable(func):
        raise TypeError("func needs to be a callable function or None")

    require_dependency("pandas")
    return load_from_folder(
        path,
        pattern="*.csv",
        reader=functools.partial(_read_csv_frame, func=func),
        format_name=".csv",
        dtype=dtype,
        split=split,
        device=device,
        comm=comm,
    )


def _read_csv_frame(path: str, func: Optional[Callable[[Any], Any]]) -> np.ndarray:
    """
    Reads one CSV file with :func:`pandas.read_csv`, applying ``func`` to the frame if given.

    Parameters
    ----------
    path : str
        Path to the CSV file.
    func : Callable, optional
        Applied to the :class:`pandas.DataFrame`; must return a ``DataFrame``.
    """
    frame = require_dependency("pandas").read_csv(path)
    return np.asarray(func(frame) if func is not None else frame)


register_format("csv", EXTENSIONS, loader=load_csv, saver=save_csv)
