from types import SimpleNamespace
from unittest.mock import Mock

import torch
import pytest
import heat as ht

from heat.core import _dtensor_utils as utils


def _array(comm, split=0, shape=(4, 4), index=0, lshape=None):
    return SimpleNamespace(
        comm=comm,
        split=split,
        gshape=shape,
        lshape=shape if lshape is None else lshape,
        ndim=len(shape),
        device="gpu:0",
        larray=SimpleNamespace(device=SimpleNamespace(type="cuda", index=index)),
        is_balanced=lambda: True,
    )


def test_replicated_inputs_do_not_enter_dtensor(monkeypatch):
    comm = ht.MPI_WORLD
    monkeypatch.setattr(utils, "DTENSOR_AVAILABLE", True)
    assert not utils.is_dtensor_eligible(_array(comm, None), _array(comm, None))


@pytest.mark.parametrize("case", ["unique", "shared", "missing", "unbalanced"])
def test_eligibility_requires_distinct_gpu_on_every_rank(monkeypatch, case):
    comm = ht.MPI_WORLD
    shape = (2 * comm.size, 4)
    lshape = comm.chunk(shape, 0)[1]
    if case == "unbalanced" and comm.rank == 0:
        lshape = (lshape[0] + 1, lshape[1])
    distributed = _array(comm, shape=shape, lshape=lshape)
    replicated = _array(comm, split=None, shape=shape)

    def properties(device):
        if case == "missing" and comm.rank == 0:
            raise RuntimeError("GPU identifier unavailable")
        return SimpleNamespace(uuid="shared" if case == "shared" else f"gpu-{comm.rank}")

    monkeypatch.setattr(utils, "DTENSOR_AVAILABLE", True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    assert utils.is_dtensor_eligible(distributed, replicated) == (case == "unique" and comm.size > 1)


def test_vector_and_uneven_output_decline_before_collectives(monkeypatch):
    comm = SimpleNamespace(size=4, handle=Mock())
    monkeypatch.setattr(utils, "is_dtensor_eligible", lambda *args: True)
    vector = _array(comm, shape=(4,))
    matrix = _array(comm)
    assert utils.try_dtensor_op(torch.matmul, vector, vector, target_split=None) is None
    assert utils.try_dtensor_op(
        torch.matmul, matrix, matrix, target_split=1, out_shape=(4, 5)
    ) is None
    comm.handle.allreduce.assert_not_called()


def test_missing_group_or_incompatible_rank_declines_collectively(monkeypatch):
    handle = SimpleNamespace(allreduce=Mock(side_effect=lambda value, **kw: value))
    comm = SimpleNamespace(size=2, rank=0, handle=handle)
    matrix = _array(comm)
    dist = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: False,
        get_world_size=lambda: 2,
        get_rank=lambda: 1,
    )
    monkeypatch.setattr(utils, "is_dtensor_eligible", lambda *args: True)
    monkeypatch.setattr(utils, "dist", dist)
    assert (
        utils.try_dtensor_op(torch.matmul, matrix, matrix, target_split=0, out_shape=(4, 4)) is None
    )
    dist.is_initialized = lambda: True
    assert (
        utils.try_dtensor_op(torch.matmul, matrix, matrix, target_split=0, out_shape=(4, 4)) is None
    )
    assert comm.handle.allreduce.call_count == 2
    assert all(call.args[0] == 0 for call in comm.handle.allreduce.call_args_list)


def test_mesh_uses_existing_group_and_cleanup_preserves_it(monkeypatch):
    first_group, second_group = object(), object()
    dist = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        group=SimpleNamespace(WORLD=first_group),
        destroy_process_group=Mock(),
    )
    create_mesh = Mock(side_effect=[object(), object()])
    monkeypatch.setattr(utils, "dist", dist)
    monkeypatch.setattr(utils, "DTENSOR_AVAILABLE", True)
    monkeypatch.setattr(utils, "DeviceMesh", SimpleNamespace(from_group=create_mesh))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    utils._DEVICE_MESHES.clear()
    comm = SimpleNamespace(handle=object())
    first = utils.get_or_create_mesh("gpu:0", comm)
    assert utils.get_or_create_mesh("gpu:0", comm) is first
    dist.group.WORLD = second_group
    assert utils.get_or_create_mesh("gpu:0", comm) is not first
    assert create_mesh.call_count == 2
    utils.destroy_dtensor_mesh()
    dist.destroy_process_group.assert_not_called()
    assert not utils._DEVICE_MESHES


def test_mesh_setup_failure_is_agreed_before_dtensor(monkeypatch):
    handle = SimpleNamespace(allreduce=Mock(side_effect=lambda value, **kw: value))
    comm = SimpleNamespace(size=2, rank=0, handle=handle)
    matrix = _array(comm)
    matrix.dtype = SimpleNamespace(torch_type=lambda: SimpleNamespace(itemsize=4))
    dist = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        get_world_size=lambda: 2,
        get_rank=lambda: 0,
    )
    monkeypatch.setattr(utils, "is_dtensor_eligible", lambda *args: True)
    monkeypatch.setattr(utils, "dist", dist)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1024, 1024))
    monkeypatch.setattr(utils, "get_or_create_mesh", Mock(side_effect=RuntimeError("mesh failed")))
    wrap = Mock()
    monkeypatch.setattr(utils, "dndarray_to_dtensor", wrap)
    assert (
        utils.try_dtensor_op(torch.matmul, matrix, matrix, target_split=0, out_shape=(4, 4)) is None
    )
    assert [call.args[0] for call in handle.allreduce.call_args_list] == [1, 1024, 0]
    wrap.assert_not_called()
