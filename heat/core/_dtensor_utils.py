"""
Internal utilities for bridging Heat DNDarrays and PyTorch DTensor.
"""

import math
import torch
import warnings
from typing import Optional, Sequence, Tuple, Union, Callable

from .communication import MPI, MPI_WORLD
from .dndarray import DNDarray
import torch.distributed as dist
import contextlib


try:
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Shard, Replicate
    from torch.distributed.tensor.placement_types import Placement, Partial

    DTENSOR_AVAILABLE = True
except ImportError:  # pragma: no cover
    DTENSOR_AVAILABLE = False
    DTensor = None
    DeviceMesh = None
    Shard = Replicate = Partial = None

_DEVICE_MESHES = {}


def destroy_dtensor_mesh():
    """
    Clears cached device meshes and releases cached GPU memory.

    The application owns its PyTorch process group and is responsible for destroying it.
    """
    global _DEVICE_MESHES

    # 1. Clear cached mesh objects
    _DEVICE_MESHES.clear()

    # Synchronize and return memory to CUDA driver
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


@contextlib.contextmanager
def dtensor_context():
    """
    Context manager that clears Heat's meshes and cached GPU memory on exit.
    """
    try:
        yield
    finally:
        destroy_dtensor_mesh()


def get_or_create_mesh(device, comm) -> Optional["DeviceMesh"]:
    """
    Retrieves a 1D DeviceMesh for an existing, application-owned process group.
    """
    if not DTENSOR_AVAILABLE or not dist.is_available() or not dist.is_initialized():
        return None

    mesh_type = "cuda" if str(device)[:3] == "gpu" else "cpu"
    comm_id = comm.handle.py2f() if hasattr(comm.handle, "py2f") else id(comm.handle)
    group = dist.group.WORLD
    cache_key = (mesh_type, comm_id, group)

    if cache_key in _DEVICE_MESHES:
        return _DEVICE_MESHES[cache_key]

    mesh = DeviceMesh.from_group(group, mesh_type)
    _DEVICE_MESHES[cache_key] = mesh
    return mesh


def is_dtensor_eligible(*arrays) -> bool:
    """
    Checks if all input arrays can be safely represented as DTensors.
    Requires a distinct CUDA device per rank, the global MPI_WORLD
    communicator, and evenly split dimensions.
    """
    if not DTENSOR_AVAILABLE or not arrays or all(a.split is None for a in arrays):
        return False

    first_comm = arrays[0].comm
    # Subcommunicators must use native MPI, without a collective on MPI_WORLD.
    # Device checks stay below so mixed CPU/GPU ranks still enter allgather together.
    if first_comm != MPI_WORLD or not first_comm.is_distributed():
        return False

    # Collect one small identifier per rank, never the distributed operands.
    # Checking local shard shapes avoids a conditional collective in is_balanced().
    device_uuid = None
    try:
        device = arrays[0].larray.device
        if device.type == "cuda" and all(
            str(a.device)[:3] == "gpu"
            and a.comm == first_comm
            and a.larray.device == device
            and (
                a.split is None
                or (
                    a.gshape[a.split] % first_comm.size == 0
                    and a.lshape == first_comm.chunk(a.gshape, a.split)[1]
                )
            )
            for a in arrays
        ):
            device_uuid = torch.cuda.get_device_properties(device).uuid
            if device_uuid:
                device_uuid = str(device_uuid)
    except Exception:
        device_uuid = None

    device_uuids = first_comm.handle.allgather(device_uuid)
    return all(device_uuids) and len(set(device_uuids)) == first_comm.size


def dndarray_to_dtensor(dndarray: "DNDarray", mesh: "DeviceMesh") -> "DTensor":
    """
    Wraps the local torch.Tensor of a DNDarray into a DTensor.
    """
    placements = [Replicate()] if dndarray.split is None else [Shard(dndarray.split)]
    return DTensor.from_local(dndarray.larray, mesh, placements)


def dtensor_to_dndarray(
    dtensor: "DTensor",
    target_split: Optional[int],
    reference_array: "DNDarray",
    out_shape: Tuple[int, ...],
) -> "DNDarray":
    """
    Redistributes a DTensor to target placement and wraps it back into a DNDarray.
    """
    from .dndarray import DNDarray

    target_placement = Replicate() if target_split is None else Shard(target_split)

    # Force network resolution if result contains unreduced Partial sums or placement mismatch
    if (
        any(isinstance(p, Partial) for p in dtensor.placements)
        or dtensor.placements[0] != target_placement
    ):
        dtensor = dtensor.redistribute(dtensor.device_mesh, [target_placement])

    local_tensor = dtensor.to_local()
    return DNDarray(
        local_tensor,
        out_shape,
        reference_array.dtype,
        split=target_split,
        device=reference_array.device,
        comm=reference_array.comm,
        balanced=True,
    )


def try_dtensor_op(
    torch_op: Callable,
    *args: "DNDarray",
    target_split: Optional[int],
    out_shape: Optional[Tuple[int, ...]] = None,
    empty_cache: bool = False,
    **kwargs,
) -> Optional["DNDarray"]:
    if not is_dtensor_eligible(*args):
        return None

    comm = args[0].comm
    if torch_op is torch.matmul and any(a.ndim < 2 for a in args):
        return None
    # A DTensor shard must match Heat's partition before it is marked balanced.
    if target_split is not None and (out_shape is None or out_shape[target_split] % comm.size != 0):
        return None

    # All MPI ranks must agree that an application-owned group is usable before
    # any rank enters DTensor. Never initialize or change the application's group.
    comm_handle = comm.handle if hasattr(comm, "handle") else comm
    try:
        ready = (
            dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() == comm.size
            and dist.get_rank() == comm.rank
            and torch.cuda.is_available()
            and all(a.larray.device.type == "cuda" for a in args)
            and all(a.larray.device.index == torch.cuda.current_device() for a in args)
        )
    except Exception:
        ready = False
    if not comm_handle.allreduce(int(ready), op=MPI.MIN):
        return None

    # Collective memory check
    if str(args[0].device)[:3] == "gpu" and torch.cuda.is_available():
        device_idx = args[0].larray.device
        try:
            local_free_mem, _ = torch.cuda.mem_get_info(device_idx)
        except Exception:
            local_free_mem = 0
        min_free_mem = comm_handle.allreduce(local_free_mem, op=MPI.MIN)
        if min_free_mem <= 0:
            return None

        if torch_op is torch.matmul and len(args) == 2:
            full_out_shape = (
                out_shape
                if out_shape is not None
                else (*args[0].gshape[:-2], args[0].gshape[-2], args[1].gshape[-1])
            )
            total_bytes = math.prod(full_out_shape) * args[0].dtype.torch_type().itemsize
            inner_split = (args[0].split == args[0].ndim - 1) or (args[1].split == args[1].ndim - 2)
            sharded_output = (target_split is not None) and not inner_split
            needed_bytes = (total_bytes // comm.size) if sharded_output else total_bytes
            if needed_bytes > 0.8 * min_free_mem:
                return None

    # Mesh creation is local; agree on its success before entering DTensor.
    try:
        mesh = get_or_create_mesh(args[0].device, comm)
    except Exception:
        mesh = None
    if not comm_handle.allreduce(int(mesh is not None), op=MPI.MIN):
        return None

    dt_args = None
    dt_res = None
    exec_error: Optional[Exception] = None
    try:
        dt_args = [dndarray_to_dtensor(a, mesh) for a in args]
        dt_res = torch_op(*dt_args, **kwargs)
    except Exception as e:
        exec_error = e

    # Agree on DTensor execution success before any rank enters redistribution or fallback.
    if not comm_handle.allreduce(int(exec_error is None), op=MPI.MIN):
        del dt_args, dt_res
        if comm.rank == 0:
            detail = f": {exec_error}" if exec_error is not None else "."
            warnings.warn(
                f"DTensor execution failed on at least one rank, falling back to MPI routine{detail}"
            )
        return None

    result = None
    conv_error: Optional[Exception] = None
    try:
        final_shape = out_shape if out_shape is not None else tuple(dt_res.shape)
        result = dtensor_to_dndarray(dt_res, target_split, args[0], final_shape)
    except Exception as e:
        conv_error = e
    finally:
        # Free python references to the DTensor graph immediately
        del dt_args, dt_res

    if not comm_handle.allreduce(int(conv_error is None), op=MPI.MIN):
        del result
        if comm.rank == 0:
            detail = f": {conv_error}" if conv_error is not None else "."
            warnings.warn(
                f"DTensor result conversion failed on at least one rank, falling back to MPI routine{detail}"
            )
        return None

    # Release cached memory blocks back to driver if requested
    if empty_cache and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result
