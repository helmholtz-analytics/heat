"""
Module for (pairwise) distance functions
"""

import warnings
from typing import Callable
import numpy as np
import torch
from mpi4py import MPI
import heat as ht
from ..core import factories, types
from ..core.dndarray import DNDarray

__all__ = ["cdist", "cdist_small", "manhattan", "rbf"]


def _euclidean(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Helper function to calculate Euclidean distance between ``torch.tensors`` ``x`` and ``y``: :math:`\\sqrt(|x-y|^2)`
    Based on ``torch.cdist``. Returns 2D torch.Tensor of size :math:`m \\times n`

    Parameters
    ----------
    x : torch.Tensor
        2D tensor of size :math:`m x f`
    y : torch.Tensor
        2D tensor of size :math:`n x f`
    """
    return torch.cdist(x, y)


def _euclidean_fast(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Helper function to calculate Euclidean distance between ``torch.tensors`` ``x`` and ``y``: :math:`\\sqrt(|x-y|^2)`
    Uses quadratic expansion to calculate :math:`(x-y)^2`. Returns 2D torch.Tensor of size :math:`m \\times n`

    Parameters
    ----------
    x : torch.Tensor
        2D tensor of size :math:`m x f`
    y : torch.Tensor
        2D tensor of size :math:`n x f`
    """
    return torch.sqrt(_quadratic_expand(x, y))


# Backward (misspelling) compatibility aliases
_euclidian = _euclidean
_euclidian_fast = _euclidean_fast


def _quadratic_expand(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Helper function to calculate quadratic expansion :math:`|x-y|^2=|x|^2 + |y|^2 - 2xy`
    Returns 2D torch.Tensor of size :math:`m x n`

    Parameters
    ----------
    x : torch.Tensor
        2D tensor of size :math:`m x f`
    y : torch.Tensor
        2D tensor of size :math:`n x f`
    """
    x_norm = (x**2).sum(1, keepdim=True)
    y_t = torch.transpose(y, 0, 1)
    y_norm = (y**2).sum(1, keepdim=True).t()

    dist = x_norm + y_norm - 2.0 * torch.mm(x, y_t)
    return torch.clamp_min(dist, 0.0)


def _gaussian(x: torch.Tensor, y: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """
    Helper function to calculate Gaussian distance between ``torch.Tensors`` ``x`` and ``y``: :math:`\\exp(-(|x-y|^2 / (2\\sigma^2)))`
    Based on ``torch.cdist``. Returns a 2D tensor of size :math:`m \\times n`

    Parameters
    ----------
    x : torch.Tensor
        2D tensor of size :math:`m x f`
    y : torch.Tensor
        2D tensor of size :math:`n x f`
    sigma: float
        Scaling factor for Gaussian kernel

    """
    d2 = _euclidean(x, y) ** 2
    result = torch.exp(-d2 / (2 * sigma * sigma))
    return result


def _gaussian_fast(x: torch.Tensor, y: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """
    Helper function to calculate Gaussian distance between ``torch.Tensors`` ``x`` and ``y``: :math:`\\exp(-(|x-y|^2 / (2\\sigma^2)))`
    Uses quadratic expansion to calculate :math:`(x-y)^2`. Returns a 2D tensor of size :math:`m \\times n`

    Parameters
    ----------
    x : torch.Tensor
        2D tensor of size :math:`m x f`
    y : torch.Tensor
        2D tensor of size :math:`n x f`
    sigma: float
        Scaling factor for Gaussian kernel
    """
    d2 = _quadratic_expand(x, y)
    result = torch.exp(-d2 / (2 * sigma * sigma))
    return result


def _manhattan(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Helper function to calculate Manhattan distance between ``torch.Tensors`` ``x`` and ``y``: :math:`sum(|x-y|)`
    Based on ``torch.cdist``. Returns a 2D tensor of size :math:`m x n`.

    Parameters
    ----------
    x : torch.Tensor
        2D tensor of size :math:`m x f`
    y : torch.Tensor
        2D tensor of size :math:`n x f`
    """
    return torch.cdist(x, y, p=1)


def _manhattan_fast(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Helper function to calculate manhattan distance between ``torch.Tensors`` ``x`` and ``y``: :math:`sum(|x-y|)`
    Uses dimension expansion. Returns a 2D tensor of size :math:`m x n`.

    Parameters
    ----------
    x : torch.Tensor
        2D tensor of size :math:`m x f`
    y : torch.Tensor
        2D tensor of size :math:`n x f`
    """
    return torch.sum(torch.abs(x.unsqueeze(1) - y.unsqueeze(0)), dim=2)


# Mapping supported metrics (strings) to respective callables
# still supporting "euclidian" for backward compatibility
METRIC_MAP = {
    "euclidean": _euclidean,
    "euclidian": _euclidean,
    "gaussian": _gaussian,
    "manhattan": _manhattan,
}


def cdist(X: DNDarray, Y: DNDarray = None, quadratic_expansion: bool = False) -> DNDarray:
    """
    Calculate Euclidean distance between two DNDarrays:

    .. math:: d(x,y) = \\sqrt{(|x-y|^2)}

    Returns 2D DNDarray of size :math:`m \\times n`

    Parameters
    ----------
    X : DNDarray
        2D array of size :math:`m \\times f`
    Y : DNDarray, optional
        2D array of size :math:`n \\times f`
    quadratic_expansion : bool
        Whether to use quadratic expansion for :math:`\\sqrt{(|x-y|^2)}` (Might yield speed-up)
    """
    if quadratic_expansion:
        return _dist(X, Y, _euclidean_fast)
    else:
        return _dist(X, Y, _euclidean)


def rbf(
    X: DNDarray, Y: DNDarray = None, sigma: float = 1.0, quadratic_expansion: bool = False
) -> DNDarray:
    """
    Calculate Gaussian distance between two DNDarrays:

    .. math:: d(x,y) = \\exp(-(|x-y|^2 / (2\\sigma^2)))

    Returns 2D DNDarray of size :math:`m \\times n`

    Parameters
    ----------
    X : DNDarray
        2D array of size :math:`m \\times f`
    Y : DNDarray, optional
        2D array of size :math:`n \\times f`
    sigma: float
        Scaling factor for gaussian kernel
    quadratic_expansion : bool
        Whether to use quadratic expansion for :math:`\\sqrt{(|x-y|^2)}` (Might yield speed-up)
    """
    if quadratic_expansion:
        return _dist(X, Y, lambda x, y: _gaussian_fast(x, y, sigma))
    else:
        return _dist(X, Y, lambda x, y: _gaussian(x, y, sigma))


def manhattan(X: DNDarray, Y: DNDarray = None, expand: bool = False) -> DNDarray:
    """
    Calculate Manhattan distance between two DNDarrays:

    .. math:: d(x,y) = \\sum{|x_i-y_i|}

    Returns 2D DNDarray of size :math:`m \\times n`

    Parameters
    ----------
    X : DNDarray
        2D array of size :math:`m \\times f`
    Y : DNDarray, optional
        2D array of size :math:`n \\times f`
    expand : bool
        Whether to use dimension expansion (Might yield speed-up)
    """
    if expand:
        return _dist(X, Y, lambda x, y: _manhattan_fast(x, y))
    else:
        return _dist(X, Y, lambda x, y: _manhattan(x, y))


def _chunk_wise_topk(
    x_: torch.Tensor,
    y_: torch.Tensor,
    k: int = 10,
    metric: Callable = _euclidean,
    chunks: int = 1,
    device: torch.device = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Helper function to calculate the topk pairwise distances between two torch.tensors in a chunk-wise fashion,
    i.e., the top k distance matrix are calculated iteratively in chunks and then appended to the final matrix
    in order to reduce memory consumption.

    Parameters
    ----------
    x_ : torch.Tensor
        2D array of size :math:`m \\times f`
    y_ : torch.Tensor
        2D array of size :math:`n \\times f`
    k : int
        Number of top k distances to be calculated
    metric: Callable
        The distance to be calculated between ``x_`` and ``y_``
    chunks: int
        Compute the distance matrix iteratively in chunks to reduce memory consumption.
        For ``chunks``= 2: first compute one half of the distance matrix and then the second half.
    device: torch.device, optional
        The device on which the computation is performed. If None, the device of ``x_`` is used.
    """
    m = x_.shape[0]
    target_device = x_.device if device is None else device

    # Early exit for processes with zero local rows or empty target chunk / k
    if m == 0 or y_.shape[0] == 0 or k == 0:
        return (
            torch.empty((m, k), dtype=x_.dtype, device=target_device),
            torch.empty((m, k), dtype=torch.int64, device=target_device),
        )

    # input sanitation
    if chunks > m:
        chunks = m
        warnings.warn(
            f"The parameter chunks should not be larger than the number of elements of x_ in each process. "
            f"The value of chunks has been set to {chunks}."
        )
    chunks = max(1, chunks)

    # Fast path for single chunk: compute directly without extra pre-allocations
    if chunks == 1:
        d = metric(x_, y_)
        return torch.topk(d, k, largest=False, sorted=True)

    # Pre-allocate output buffers once to avoid repeated torch.cat reallocations
    dist = torch.empty((m, k), dtype=x_.dtype, device=target_device)
    idx = torch.empty((m, k), dtype=torch.int64, device=target_device)

    block_size = (m + chunks - 1) // chunks

    for start in range(0, m, block_size):
        end = min(start + block_size, m)
        batched_dist = metric(x_[start:end], y_)
        b_dist, b_idx = torch.topk(batched_dist, k, largest=False, sorted=True)

        dist[start:end] = b_dist
        idx[start:end] = b_idx

    return dist, idx


def _stable_lexsort(dist: torch.Tensor, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Sort 2D distance and index tensors lexicographically along axis 1
    (primary key: distance ascending, secondary key: index ascending)
    using stable sorting.
    """
    idx_sorted, perm_idx = torch.sort(idx, dim=1, stable=True)
    dist_reordered = torch.gather(dist, 1, perm_idx)
    dist_sorted, perm_dist = torch.sort(dist_reordered, dim=1, stable=True)
    idx_sorted = torch.gather(idx_sorted, 1, perm_dist)
    return dist_sorted, idx_sorted


def _sanitize_cdist_small_input(X: DNDarray, Y: DNDarray) -> type[types.datatype]:
    """
    Check the data arrays of :func:`cdist_small` and return the floating point type of the result.

    Parameters
    ----------
    X : DNDarray
        2D array of size :math:`m \\times f`
    Y : DNDarray
        2D array of size :math:`n \\times f`

    Returns
    -------
    promoted_type : type[datatype]
        ``float32`` or ``float64``, the promotion of ``X.dtype``, ``Y.dtype`` and ``float32``.

    Raises
    ------
    ValueError
        If ``X`` or ``Y`` is not a DNDarray, not 2-dimensional, or they differ in ``shape[1]``.
    NotImplementedError
        If the splits are not both ``None`` or both ``0``, or the promoted type is not real.
    """
    if not isinstance(X, DNDarray) or not isinstance(Y, DNDarray):
        raise ValueError(f"Inputs must be DNDarrays, but got X = {type(X)} and Y = {type(Y)}")

    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError(
            f"Inputs must be 2-dimensional, but have X.ndim={X.ndim} and Y.ndim={Y.ndim}"
        )

    if X.shape[1] != Y.shape[1]:
        raise ValueError(
            f"Inputs must have same shape[1], but have X.shape[1]={X.shape[1]} and Y.shape[1]={Y.shape[1]}"
        )

    if (X.split, Y.split) not in ((None, None), (0, 0)):
        raise NotImplementedError(
            "Currently, only distribution along axis 0 is supported, "
            f"but got X.split = {X.split} and Y.split = {Y.split}"
        )

    promoted_type = types.promote_types(types.promote_types(X.dtype, Y.dtype), types.float32)
    if promoted_type not in (types.float32, types.float64):
        raise NotImplementedError(f"Datatype {promoted_type} currently not supported as input")
    return promoted_type


def cdist_small(
    X: DNDarray,
    Y: DNDarray,
    n_smallest: int = 10,
    metric: Callable = _euclidean,
    chunks: int = 1,
) -> tuple[DNDarray, DNDarray]:
    """
    Calculate the pairwise distances between two DNDarrays (values sorted from smallest to largest), which has
    an optimized memory consumption if only the ``n_smallest`` smallest distances are needed. Returns two DNDarrays of size :math:`m \\times n_{\\text{smallest}}` containing the smallest distances and the corresponding indices.

    Parameters
    ----------
    X : DNDarray
        2D array of size :math:`m \\times f`
    Y : DNDarray
        2D array of size :math:`n \\times f`
    n_smallest : int, optional
        Number of smallest distances to be calculated. Default is 10.
    metric : Callable or str, optional
        The distance metric to use. Can be a callable or one of {"euclidean", "euclidian", "gaussian", "manhattan"}.
        Default is ``_euclidean``.
    chunks : int, optional
        Define if the distances on each process are calculated iteratively. For example, if ``chunks=2``,
        each process will first compute one half of the distance matrix and then the second half. Default is 1.

    Raises
    ------
    ValueError
        If ``X`` or ``Y`` is not a 2D DNDarray, they differ in ``shape[1]``, ``metric`` is an unknown
        string, or ``n_smallest`` is larger than ``Y.shape[0]``.
    TypeError
        If ``metric`` is neither a string nor a callable.
    NotImplementedError
        If the split combination or the datatype is not supported (see Notes).

    Notes
    -----
    - The matrix cdist_small is not square as in :func:`cdist`.
    - To reduce the number of required processes, the parameter ``chunks`` enables a chunk-wise calculation of the distance
      matrix in an iterative fashion. This allows to choose a trade-off between total memory consumption and computation time.
    - Supported splits are ``X.split = Y.split = None`` and ``X.split = Y.split = 0``.
    - The inputs are promoted to a common floating point type: ``int64`` and ``float64`` to ``float64``,
      all other real types (integers, booleans, ``float32``) to ``float32``. Complex types are not supported.
    - For ``split=0``, the returned indices assume that ``Y`` is balanced along axis 0
      (see :func:`~heat.core.dndarray.DNDarray.is_balanced`).

    See Also
    --------
    - :func:`cdist`
    """
    promoted_type = _sanitize_cdist_small_input(X, Y)

    if isinstance(metric, str):
        if metric not in METRIC_MAP:
            raise ValueError(
                f"Invalid metric '{metric}'. Must be one of {list(METRIC_MAP.keys())} or a callable."
            )
        metric = METRIC_MAP[metric]
    elif not callable(metric):
        raise TypeError(f"'metric' must be a callable or string, but got {type(metric)}.")

    if n_smallest > Y.shape[0]:
        raise ValueError(
            f"The parameter n_smallest ({n_smallest}) cannot be larger than the total number of samples in Y ({Y.shape[0]})."
        )

    if X.dtype != promoted_type:
        X = X.astype(promoted_type)
    if Y.dtype != promoted_type:
        Y = Y.astype(promoted_type)

    # if both X and Y are not distributed, we can use the standard torch.topk() function
    if X.split is None:
        current_dist, current_idx = _chunk_wise_topk(
            X.larray,
            Y.larray,
            n_smallest,
            metric=metric,
            chunks=chunks,
            device=X.device.torch_device,
        )
        return ht.array(current_dist, split=None, device=X.device, comm=X.comm), ht.array(
            current_idx, split=None, device=X.device, comm=X.comm
        )

    torch_type = promoted_type.torch_type()

    # setup for MPI communication
    comm = X.comm
    rank = comm.Get_rank()
    size = comm.Get_size()
    _, ydispl, _ = Y.comm.counts_displs_shape(Y.shape, Y.split)
    x_ = X.larray
    y_ = Y.larray

    # distance between X and Y that are currently assigned to the same process and take only the n_smallest distances
    k_eff = min(n_smallest, y_.shape[0])
    current_dist, current_idx = _chunk_wise_topk(
        x_, y_, k_eff, metric=metric, chunks=chunks, device=X.device.torch_device
    )
    current_idx += ydispl[rank]

    # For size==1: keep torch.topk() tie-break behaviour to match ht.topk()
    if size > 1 and current_dist.shape[1] > 0:
        # enforce deterministic order for the initial block: (dist asc, idx asc)
        current_dist, current_idx = _stable_lexsort(current_dist, current_idx)

    # always keep only the first n_smallest entries
    current_dist = current_dist[:, :n_smallest]
    current_idx = current_idx[:, :n_smallest]

    # Communicate the parts of Y between the processes in a circular fashion and keep parts of X fixed.
    # Reduce memory consumption of the distance matrix with the following strategy (during each communication step):
    #   1.  Calculate the distances between the parts of X in each process with the part of Y that is received
    #       by the respective process. Result is stored in the local matrix `new_dist`
    #   2.  Merge `new_dist` and `current_dist` to one matrix and take only the n_smallest distances. Result is stored in `current_dist`
    #   3.  Constantly keep track of indices of the n_smallest distances.

    # To avoid issues with MPI that is not CUDA aware, ensure that the local Y chunk is on CPU for MPI communication
    if y_.device.type == "cuda":
        # copy once from GPU to CPU; this stays constant in all iterations
        y_send = y_.to("cpu")
    else:
        # already on CPU, no copy needed
        y_send = y_

    # reusable CPU receive buffer, will be allocated / resized on demand
    recv_buffer_cpu = None

    # circular communication of the parts of Y between the processes
    # while keeping the local part of X fixed
    for iter in range(1, size):
        receiver = (rank + iter) % size
        sender = (rank - iter) % size

        # shape of the Y chunk that we expect to receive from `sender`
        recv_nrows, recv_ncols = Y.lshape_map[sender]

        # (re)allocate receive buffer only if shape changed or not yet allocated
        if (
            recv_buffer_cpu is None
            or recv_buffer_cpu.shape[0] != recv_nrows
            or recv_buffer_cpu.shape[1] != recv_ncols
        ):
            # buffer must be on CPU for MPI
            recv_buffer_cpu = torch.empty(
                (recv_nrows, recv_ncols),
                dtype=torch_type,
                device="cpu",
            )

        # non-blocking receive into CPU buffer
        req_recv = comm.Irecv(recv_buffer_cpu, source=sender, tag=iter)
        # non-blocking send of our local Y chunk (also on CPU)
        req_send = comm.Isend(y_send, dest=receiver, tag=iter)

        # wait for both operations to complete
        req_recv.wait()
        req_send.wait()

        # move the newly received Y chunk to the device of X for computation
        buffer = recv_buffer_cpu.to(X.device.torch_device)

        # compute distances between local X and received Y chunk
        k_eff = min(n_smallest, buffer.shape[0])
        new_dist, new_idx = _chunk_wise_topk(
            x_,
            buffer,
            k_eff,
            metric=metric,
            chunks=chunks,
            device=X.device.torch_device,
        )
        # correct global indices by displacement of the sender's Y chunk
        new_idx += ydispl[sender]

        # merge the current distances with the new ones
        merged_dist = torch.cat((current_dist, new_dist), dim=1)
        merged_idx = torch.cat((current_idx, new_idx), dim=1)

        # to enforce deterministic selection of the n_smallest pairs
        if merged_dist.shape[1] > 0:
            merged_dist_sorted, merged_idx_sorted = _stable_lexsort(merged_dist, merged_idx)
            current_dist = merged_dist_sorted[:, :n_smallest]
            current_idx = merged_idx_sorted[:, :n_smallest]
        else:
            current_dist = merged_dist
            current_idx = merged_idx

    # Ensure correct 2D shape (0, n_smallest) for zero-row ranks
    if current_dist.shape[0] == 0 and current_dist.shape[1] != n_smallest:
        current_dist = torch.empty((0, n_smallest), dtype=torch_type, device=X.device.torch_device)
        current_idx = torch.empty((0, n_smallest), dtype=torch.int64, device=X.device.torch_device)

    # assign the local results (torch.tensor) to distributed Heat arrays
    dist_small = ht.array(current_dist, is_split=0, device=X.device, comm=X.comm)
    indices = ht.array(current_idx, is_split=0, device=X.device, comm=X.comm)

    return dist_small, indices


def _dist(X: DNDarray, Y: DNDarray = None, metric: Callable = _euclidean) -> DNDarray:
    """
    Pairwise distance calculation between all elements along axis 0 of ``X`` and ``Y``. Returns 2D DNDarray of size :math:`m \\times n`.
    ``X.split`` and ``Y.split`` can be distributed among axis 0.
        - if neither ``X`` nor ``Y`` is split, result will also be ``split = None``
        - if ``X.split == 0``, result will be ``split = 0`` regardless of ``Y.split``
    The distance matrix is calculated tile-wise with ring communication between the processes
    holding each a piece of ``X`` and/or ``Y``.

    Parameters
    ----------
    X : DNDarray
        2D array of size :math:`m \\times f`
    Y : DNDarray, optional
        2D array of size :math:`n \\times f`.
        If Y is None, the distances will be calculated between all elements of ``X``
    metric: Callable
        The distance to be calculated between ``X`` and ``Y``
        If metric requires additional arguments, it must be handed over as a lambda function: ``lambda x, y: metric(x, y, **args)``

    Notes
    -----
    If ``X.split=None`` and ``Y.split=0``, result will be ``split=1``
    """
    if len(X.shape) > 2:
        raise NotImplementedError("Only 2D data matrices are currently supported")

    if Y is None:
        if X.dtype == types.float32:
            torch_type = torch.float32
            mpi_type = MPI.FLOAT
        elif X.dtype == types.float64:
            torch_type = torch.float64
            mpi_type = MPI.DOUBLE
        else:
            promoted_type = types.promote_types(X.dtype, types.float32)
            X = X.astype(promoted_type)
            if promoted_type == types.float32:
                torch_type = torch.float32
                mpi_type = MPI.FLOAT
            elif promoted_type == types.float64:
                torch_type = torch.float64
                mpi_type = MPI.DOUBLE
            else:
                raise NotImplementedError(f"Datatype {X.dtype} currently not supported as input")

        d = factories.zeros(
            (X.shape[0], X.shape[0]), dtype=X.dtype, split=X.split, device=X.device, comm=X.comm
        )

        if X.split is None:
            d.larray = metric(X.larray, X.larray)

        elif X.split == 0:
            comm = X.comm
            rank = comm.Get_rank()
            size = comm.Get_size()
            K, f = X.shape

            counts, displ, _ = comm.counts_displs_shape(X.shape, X.split)
            num_iter = (size + 1) // 2

            stationary = X.larray
            rows = (displ[rank], displ[rank + 1] if (rank + 1) != size else K)

            # 0th iteration, calculate diagonal
            d_ij = metric(stationary, stationary)
            d.larray[:, rows[0] : rows[1]] = d_ij
            for iter in range(1, num_iter):
                # Send rank's part of the matrix to the next process in a circular fashion
                receiver = (rank + iter) % size
                sender = (rank - iter) % size

                col1 = displ[sender]
                col2 = displ[sender + 1] if sender != size - 1 else K
                columns = (col1, col2)
                # All but the first iter processes are receiving, then sending
                if (rank // iter) != 0:
                    stat = MPI.Status()
                    comm.handle.Probe(source=sender, tag=iter, status=stat)
                    count = int(stat.Get_count(mpi_type) / f)
                    moving = torch.zeros((count, f), dtype=torch_type, device=X.device.torch_device)
                    comm.Recv(moving, source=sender, tag=iter)
                # Sending to next Process
                comm.Send(stationary, dest=receiver, tag=iter)
                # The first iter processes can now receive after sending
                if (rank // iter) == 0:
                    stat = MPI.Status()
                    comm.handle.Probe(source=sender, tag=iter, status=stat)
                    count = int(stat.Get_count(mpi_type) / f)
                    moving = torch.zeros((count, f), dtype=torch_type, device=X.device.torch_device)
                    comm.Recv(moving, source=sender, tag=iter)

                d_ij = metric(stationary, moving)
                d.larray[:, columns[0] : columns[1]] = d_ij

                # Receive calculated tile
                scol1 = displ[receiver]
                scol2 = displ[receiver + 1] if receiver != size - 1 else K
                scolumns = (scol1, scol2)
                symmetric = torch.zeros(
                    scolumns[1] - scolumns[0],
                    (rows[1] - rows[0]),
                    dtype=torch_type,
                    device=X.device.torch_device,
                )
                if (rank // iter) != 0:
                    comm.Recv(symmetric, source=receiver, tag=iter)

                # sending result back to sender of moving matrix (for symmetry)
                comm.Send(d_ij, dest=sender, tag=iter)
                if (rank // iter) == 0:
                    comm.Recv(symmetric, source=receiver, tag=iter)
                d.larray[:, scolumns[0] : scolumns[1]] = symmetric.transpose(0, 1)

            if (size + 1) % 2 != 0:  # we need one more iteration for the first n/2 processes
                receiver = (rank + num_iter) % size
                sender = (rank - num_iter) % size
                # Case 1: only receiving
                if rank < (size // 2):
                    stat = MPI.Status()
                    comm.handle.Probe(source=sender, tag=num_iter, status=stat)
                    count = int(stat.Get_count(mpi_type) / f)
                    moving = torch.zeros((count, f), dtype=torch_type, device=X.device.torch_device)
                    comm.Recv(moving, source=sender, tag=num_iter)

                    col1 = displ[sender]
                    col2 = displ[sender + 1] if sender != size - 1 else K
                    columns = (col1, col2)

                    d_ij = metric(stationary, moving)
                    d.larray[:, columns[0] : columns[1]] = d_ij

                    # sending result back to sender of moving matrix (for symmetry)
                    comm.Send(d_ij, dest=sender, tag=num_iter)

                # Case 2 : only sending processes
                else:
                    comm.Send(stationary, dest=receiver, tag=num_iter)

                    # Receiving back result
                    scol1 = displ[receiver]
                    scol2 = displ[receiver + 1] if receiver != size - 1 else K
                    scolumns = (scol1, scol2)
                    symmetric = torch.zeros(
                        (scolumns[1] - scolumns[0], rows[1] - rows[0]),
                        dtype=torch_type,
                        device=X.device.torch_device,
                    )
                    comm.Recv(symmetric, source=receiver, tag=num_iter)
                    d.larray[:, scolumns[0] : scolumns[1]] = symmetric.transpose(0, 1)

        else:
            raise NotImplementedError(
                f"Input split was X.split = {X.split}. Splittings other than 0 or None currently not supported."
            )
    else:
        if len(Y.shape) > 2:
            raise NotImplementedError(
                f"Only 2D data matrices are supported, but input shapes were X: {X.shape}, Y: {Y.shape}"
            )

        if X.comm != Y.comm:
            raise NotImplementedError("Differing communicators not supported")

        if X.split is None:
            if Y.split is None:
                split = None
            elif Y.split == 0:
                split = 1
            else:
                raise NotImplementedError(
                    f"Input splits were X.split = {X.split}, Y.split = {Y.split}. Splittings other than 0 or None currently not supported."
                )
        elif X.split == 0:
            split = X.split
        else:
            # ToDo: Find out if even possible
            raise NotImplementedError(
                f"Input splits were X.split = {X.split}, Y.split = {Y.split}. Splittings other than 0 or None currently not supported."
            )

        promoted_type = types.promote_types(X.dtype, Y.dtype)
        promoted_type = types.promote_types(promoted_type, types.float32)
        X = X.astype(promoted_type)
        Y = Y.astype(promoted_type)
        if promoted_type == types.float32:
            torch_type = torch.float32
            mpi_type = MPI.FLOAT
        elif promoted_type == types.float64:
            torch_type = torch.float64
            mpi_type = MPI.DOUBLE
        else:
            raise NotImplementedError(f"Datatype {X.dtype} currently not supported as input")

        d = factories.zeros(
            (X.shape[0], Y.shape[0]), dtype=promoted_type, split=split, device=X.device, comm=X.comm
        )

        if X.split is None:
            d.larray = metric(X.larray, Y.larray)

        elif X.split == 0:
            if Y.split is None:
                d.larray = metric(X.larray, Y.larray)

            elif Y.split == 0:
                if X.shape[1] != Y.shape[1]:
                    raise ValueError("Inputs must have same shape[1]")

                comm = X.comm
                rank = comm.Get_rank()
                size = comm.Get_size()

                m, f = X.shape
                n = Y.shape[0]

                xcounts, xdispl, _ = X.comm.counts_displs_shape(X.shape, X.split)
                ycounts, ydispl, _ = Y.comm.counts_displs_shape(Y.shape, Y.split)
                num_iter = size

                x_ = X.larray
                stationary = Y.larray
                cols = (ydispl[rank], ydispl[rank + 1] if (rank + 1) != size else n)

                # 0th iteration, calculate diagonal
                d_ij = metric(x_, stationary)
                d.larray[:, cols[0] : cols[1]] = d_ij

                for iter in range(1, num_iter):
                    # Send rank's part of the matrix to the next process in a circular fashion
                    receiver = (rank + iter) % size
                    sender = (rank - iter) % size

                    col1 = ydispl[sender]
                    col2 = ydispl[sender + 1] if sender != size - 1 else n
                    columns = (col1, col2)

                    # All but the first iter processes are receiving, then sending
                    if (rank // iter) != 0:
                        stat = MPI.Status()
                        Y.comm.handle.Probe(source=sender, tag=iter, status=stat)
                        count = int(stat.Get_count(mpi_type) / f)
                        moving = torch.zeros(
                            (count, f), dtype=torch_type, device=X.device.torch_device
                        )
                        Y.comm.Recv(moving, source=sender, tag=iter)

                    # Sending to next Process
                    Y.comm.Send(stationary, dest=receiver, tag=iter)

                    # The first iter processes can now receive after sending
                    if (rank // iter) == 0:
                        stat = MPI.Status()
                        Y.comm.handle.Probe(source=sender, tag=iter, status=stat)
                        count = int(stat.Get_count(mpi_type) / f)
                        moving = torch.zeros(
                            (count, f), dtype=torch_type, device=X.device.torch_device
                        )
                        Y.comm.Recv(moving, source=sender, tag=iter)

                    d_ij = metric(x_, moving)
                    d.larray[:, columns[0] : columns[1]] = d_ij

    return d
