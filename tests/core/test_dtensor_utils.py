from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import heat as ht

from heat.core import _dtensor_utils as utils
from heat.core.linalg import basics as linalg_basics


def _array(comm, split=0, shape=(4, 4), index=0, lshape=None, device="gpu:0", device_type="cuda"):
    return SimpleNamespace(
        comm=comm,
        split=split,
        gshape=shape,
        lshape=shape if lshape is None else lshape,
        ndim=len(shape),
        device=device,
        larray=SimpleNamespace(device=SimpleNamespace(type=device_type, index=index)),
        is_balanced=lambda: True,
    )


def test_replicated_inputs_do_not_enter_dtensor(monkeypatch):
    comm = ht.MPI_WORLD
    monkeypatch.setattr(utils, "DTENSOR_AVAILABLE", True)
    assert not utils.is_dtensor_eligible(_array(comm, None), _array(comm, None))


@pytest.mark.parametrize("case", ["unique", "shared", "missing", "unbalanced", "mixed_cpu_gpu"])
def test_eligibility_requires_distinct_gpu_on_every_rank(monkeypatch, case):
    comm = ht.MPI_WORLD
    shape = (2 * comm.size, 4)
    lshape = comm.chunk(shape, 0)[1]
    if case == "unbalanced" and comm.rank == 0:
        lshape = (lshape[0] + 1, lshape[1])
    if case == "mixed_cpu_gpu" and comm.rank == 0:
        distributed = _array(comm, shape=shape, lshape=lshape, device="cpu:0", device_type="cpu")
        replicated = _array(
            comm, split=None, shape=shape, device="cpu:0", device_type="cpu"
        )
    else:
        distributed = _array(comm, shape=shape, lshape=lshape)
        replicated = _array(comm, split=None, shape=shape)

    def properties(device):
        if case == "missing" and comm.rank == 0:
            raise RuntimeError("GPU identifier unavailable")
        return SimpleNamespace(uuid="shared" if case == "shared" else f"gpu-{comm.rank}")

    monkeypatch.setattr(utils, "DTENSOR_AVAILABLE", True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    assert utils.is_dtensor_eligible(distributed, replicated) == (case == "unique" and comm.size > 1)


def test_subcommunicator_declines_without_world_collective(monkeypatch):
    monkeypatch.setattr(utils, "DTENSOR_AVAILABLE", True)
    arr = _array(ht.MPI_SELF)
    assert not utils.is_dtensor_eligible(arr)
    assert utils.try_dtensor_op(torch.matmul, arr, arr, target_split=0) is None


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


def test_dtensor_context_and_uninitialized_mesh(monkeypatch):
    sync = Mock()
    empty = Mock()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty)
    monkeypatch.setattr(
        utils,
        "dist",
        SimpleNamespace(is_available=lambda: True, is_initialized=lambda: False),
    )
    monkeypatch.setattr(utils, "DTENSOR_AVAILABLE", True)
    assert utils.get_or_create_mesh("cpu:0", ht.MPI_WORLD) is None

    utils._DEVICE_MESHES[("cuda", 1, object())] = object()
    with utils.dtensor_context():
        assert len(utils._DEVICE_MESHES) == 1
    assert not utils._DEVICE_MESHES
    sync.assert_called_once()
    empty.assert_called_once()


def test_dndarray_dtensor_conversion_and_redistribution(monkeypatch):
    comm = ht.MPI_WORLD
    shape = (2 * comm.size, 4)
    arr_split = ht.ones(shape, dtype=ht.float32, split=0)
    arr_rep = ht.ones(shape, dtype=ht.float32, split=None)

    from_local = Mock(side_effect=lambda local, mesh, placements: (local, mesh, placements))
    monkeypatch.setattr(utils, "DTensor", SimpleNamespace(from_local=from_local))
    mesh = object()

    _, _, placements_split = utils.dndarray_to_dtensor(arr_split, mesh)
    _, _, placements_rep = utils.dndarray_to_dtensor(arr_rep, mesh)
    assert placements_split == [utils.Shard(0)]
    assert placements_rep == [utils.Replicate()]

    class _FakePartial:
        pass

    monkeypatch.setattr(utils, "Partial", _FakePartial)

    class _FakeDTensor:
        def __init__(self, tensor, placements):
            self._tensor = tensor
            self.placements = placements
            self.device_mesh = mesh
            self.redistribute = Mock(
                side_effect=lambda m, target: _FakeDTensor(self._tensor, target)
            )

        def to_local(self):
            return self._tensor

    local_out = torch.full(arr_split.lshape, 2.0, dtype=torch.float32, device=arr_split.larray.device)

    # Matching placement does not redistribute
    dt_match = _FakeDTensor(local_out, [utils.Shard(0)])
    out_match = utils.dtensor_to_dndarray(dt_match, 0, arr_split, shape)
    dt_match.redistribute.assert_not_called()
    assert out_match.split == 0
    assert out_match.lshape == arr_split.lshape
    assert np.allclose(out_match.numpy(), np.full(shape, 2.0, dtype=np.float32))

    # Mismatched placement redistributes to target_split
    dt_mismatch = _FakeDTensor(local_out, [utils.Replicate()])
    out_mismatch = utils.dtensor_to_dndarray(dt_mismatch, 0, arr_split, shape)
    dt_mismatch.redistribute.assert_called_once_with(mesh, [utils.Shard(0)])
    assert out_mismatch.split == 0
    assert out_mismatch.lshape == arr_split.lshape

    # Partial placement forces redistribution even to Replicate()
    rep_local = torch.full(shape, 3.0, dtype=torch.float32, device=arr_rep.larray.device)
    dt_partial = _FakeDTensor(rep_local, [_FakePartial()])
    out_partial = utils.dtensor_to_dndarray(dt_partial, None, arr_rep, shape)
    dt_partial.redistribute.assert_called_once_with(mesh, [utils.Replicate()])
    assert out_partial.split is None
    assert out_partial.lshape == shape
    assert np.allclose(out_partial.numpy(), np.full(shape, 3.0, dtype=np.float32))


def test_try_dtensor_op_ready_error_and_memory_guards(monkeypatch):
    handle = SimpleNamespace(allreduce=Mock(side_effect=lambda value, **kw: value))
    comm = SimpleNamespace(size=2, rank=0, handle=handle)
    matrix = _array(comm, split=0, shape=(4, 4))
    matrix.dtype = SimpleNamespace(torch_type=lambda: SimpleNamespace(itemsize=4))
    monkeypatch.setattr(utils, "is_dtensor_eligible", lambda *args: True)

    # Exception in readiness check declines collectively
    dist_err = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        get_world_size=lambda: 2,
        get_rank=Mock(side_effect=RuntimeError("dist failure")),
    )
    monkeypatch.setattr(utils, "dist", dist_err)
    assert utils.try_dtensor_op(torch.matmul, matrix, matrix, target_split=0, out_shape=(4, 4)) is None

    # mem_get_info error declines collectively
    dist_ok = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        get_world_size=lambda: 2,
        get_rank=lambda: 0,
    )
    monkeypatch.setattr(utils, "dist", dist_ok)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", Mock(side_effect=RuntimeError("cuda query failed"))
    )
    assert utils.try_dtensor_op(torch.matmul, matrix, matrix, target_split=0, out_shape=(4, 4)) is None

    # Insufficient free memory declines collectively (2D and batched)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (16, 16))
    assert utils.try_dtensor_op(torch.matmul, matrix, matrix, target_split=0, out_shape=(4, 4)) is None

    # Batched (1024, 128, 128) float32 split on axis 0 across 2 ranks needs 32 MiB per shard
    batched = _array(comm, split=0, shape=(1024, 128, 128))
    batched.dtype = SimpleNamespace(torch_type=lambda: SimpleNamespace(itemsize=4))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (16 * 1024 * 1024, 16 * 1024 * 1024))
    assert (
        utils.try_dtensor_op(
            torch.matmul, batched, batched, target_split=0, out_shape=(1024, 128, 128)
        )
        is None
    )


def test_try_dtensor_op_happy_path_and_coordinated_failure(monkeypatch):
    comm = ht.MPI_WORLD
    shape = (2 * comm.size, 4)
    a = ht.arange(shape[0] * shape[1], dtype=ht.float32).reshape(shape)
    a = ht.resplit(a, axis=0)
    b = ht.ones((4, 3), dtype=ht.float32, split=None)

    dist_ok = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        get_world_size=lambda: comm.size,
        get_rank=lambda: comm.rank,
    )
    monkeypatch.setattr(utils, "is_dtensor_eligible", lambda *args: True)
    monkeypatch.setattr(utils, "dist", dist_ok)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: a.larray.device.index)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (10**9, 10**9))
    empty_cache = Mock()
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(utils, "get_or_create_mesh", lambda device, c: object())
    monkeypatch.setattr(utils, "dndarray_to_dtensor", lambda arr, mesh: arr.larray)

    # Patch device attribute for readiness check when running on CPU
    a_proxy = SimpleNamespace(
        comm=a.comm,
        split=a.split,
        gshape=a.gshape,
        lshape=a.lshape,
        ndim=a.ndim,
        dtype=a.dtype,
        device=a.device,
        larray=SimpleNamespace(device=SimpleNamespace(type="cuda", index=0)),
        raw=a.larray,
    )
    b_proxy = SimpleNamespace(
        comm=b.comm,
        split=b.split,
        gshape=b.gshape,
        lshape=b.lshape,
        ndim=b.ndim,
        dtype=b.dtype,
        device=b.device,
        larray=SimpleNamespace(device=SimpleNamespace(type="cuda", index=0)),
        raw=b.larray,
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(utils, "dndarray_to_dtensor", lambda arr, mesh: arr.raw)
    monkeypatch.setattr(
        utils,
        "dtensor_to_dndarray",
        lambda dt, target_split, ref, out_shape: ht.DNDarray(
            dt, out_shape, ref.dtype, split=target_split, device=ref.device, comm=ref.comm, balanced=True
        ),
    )

    out = utils.try_dtensor_op(
        torch.matmul, a_proxy, b_proxy, target_split=0, out_shape=(shape[0], 3), empty_cache=True
    )
    assert out is not None
    assert out.split == 0
    assert out.lshape == (2, 3)
    expected = np.matmul(a.numpy(), b.numpy())
    assert np.allclose(out.numpy(), expected)
    empty_cache.assert_called_once()

    # Stage A: error on a single rank must abort on ALL ranks before dtensor_to_dndarray
    failing_rank = comm.size - 1
    convert_spy = Mock()
    monkeypatch.setattr(utils, "dtensor_to_dndarray", convert_spy)

    def flaky_op(x, y):
        if comm.rank == failing_rank:
            raise RuntimeError("rank-local execution failure")
        return torch.matmul(x, y)

    if comm.rank == 0:
        with pytest.warns(UserWarning, match="DTensor execution failed"):
            res = utils.try_dtensor_op(
                flaky_op, a_proxy, b_proxy, target_split=0, out_shape=(shape[0], 3)
            )
    else:
        res = utils.try_dtensor_op(
            flaky_op, a_proxy, b_proxy, target_split=0, out_shape=(shape[0], 3)
        )
    assert res is None
    convert_spy.assert_not_called()

    # Stage B: error during result conversion on a single rank must fall back on ALL ranks
    def flaky_convert(dt, target_split, ref, out_shape):
        if comm.rank == failing_rank:
            raise RuntimeError("rank-local conversion failure")
        return ht.DNDarray(
            dt, out_shape, ref.dtype, split=target_split, device=ref.device, comm=ref.comm, balanced=True
        )

    monkeypatch.setattr(utils, "dtensor_to_dndarray", flaky_convert)
    if comm.rank == 0:
        with pytest.warns(UserWarning, match="DTensor result conversion failed"):
            res = utils.try_dtensor_op(
                torch.matmul, a_proxy, b_proxy, target_split=0, out_shape=(shape[0], 3)
            )
    else:
        res = utils.try_dtensor_op(
            torch.matmul, a_proxy, b_proxy, target_split=0, out_shape=(shape[0], 3)
        )
    assert res is None


@pytest.mark.parametrize(
    "shape_a,shape_b,split_a,split_b,dtype_a,dtype_b,allow_dtensor,expect_called,expected_split",
    [
        # Default allow_dtensor=False never calls DTensor
        ((6, 4), (4, 5), 0, None, ht.float32, ht.float32, False, False, 0),
        # Eligible layouts with allow_dtensor=True
        ((6, 4), (4, 5), 0, None, ht.float32, ht.float32, True, True, 0),
        ((6, 4), (4, 5), None, 1, ht.float32, ht.float32, True, True, 1),
        ((6, 4, 3), (6, 3, 5), 0, 0, ht.float32, ht.float32, True, True, 0),
        ((4, 3, 2, 3), (4, 3, 3, 2), 0, 0, ht.float32, ht.float32, True, True, 0),
        # Non-leading batch shard must NOT enter DTensor
        ((2, 4, 3, 3), (2, 4, 3, 2), 1, 1, ht.float32, ht.float32, True, False, 1),
        # Mixed dtypes and integer dtypes must NOT enter DTensor
        ((6, 4), (4, 5), 0, None, ht.float32, ht.float64, True, False, 0),
        ((6, 4), (4, 5), 0, None, ht.int32, ht.int32, True, False, 0),
        # Replicated and two-split 2D layouts must NOT enter DTensor
        ((6, 4), (4, 5), None, None, ht.float32, ht.float32, True, False, None),
        ((6, 4), (4, 5), 0, 0, ht.float32, ht.float32, True, False, 0),
        ((6, 4), (4, 5), 1, 0, ht.float32, ht.float32, True, False, 1),
    ],
)
def test_matmul_dtensor_gate(
    monkeypatch,
    shape_a,
    shape_b,
    split_a,
    split_b,
    dtype_a,
    dtype_b,
    allow_dtensor,
    expect_called,
    expected_split,
):
    comm = ht.MPI_WORLD
    a_np = np.arange(int(np.prod(shape_a)), dtype=np.float32).reshape(shape_a)
    b_np = np.arange(int(np.prod(shape_b)), dtype=np.float32).reshape(shape_b)
    if dtype_a is ht.int32:
        a_np = a_np.astype(np.int32)
        b_np = b_np.astype(np.int32)
    else:
        a_np = a_np.astype(np.float64 if dtype_a is ht.float64 else np.float32)
        b_np = b_np.astype(np.float64 if dtype_b is ht.float64 else np.float32)

    a = ht.array(a_np, dtype=dtype_a, split=split_a)
    b = ht.array(b_np, dtype=dtype_b, split=split_b)

    def fake_try_dtensor_op(op, lhs, rhs, target_split, out_shape):
        local_res = op(lhs.larray, rhs.larray)
        return ht.DNDarray(
            local_res,
            out_shape,
            lhs.dtype,
            split=target_split,
            device=lhs.device,
            comm=lhs.comm,
            balanced=lhs.is_balanced() if target_split == lhs.split else rhs.is_balanced(),
        )

    spy = Mock(side_effect=fake_try_dtensor_op)
    monkeypatch.setattr(linalg_basics, "try_dtensor_op", spy)

    res = (
        ht.matmul(a, b, allow_dtensor=True)
        if allow_dtensor
        else ht.matmul(a, b)
    )
    assert spy.called is expect_called

    expected_np = np.matmul(a_np, b_np)
    out_split = None if (comm.size == 1 and not expect_called) else expected_split
    assert res.split == out_split
    expected_lshape = (
        expected_np.shape
        if out_split is None
        else comm.chunk(expected_np.shape, out_split)[1]
    )
    assert res.lshape == expected_lshape
    assert np.allclose(res.numpy(), expected_np)


def test_matmul_vector_inputs_skip_dtensor(monkeypatch):
    comm = ht.MPI_WORLD
    spy = Mock()
    monkeypatch.setattr(linalg_basics, "try_dtensor_op", spy)

    v1_np = np.arange(6, dtype=np.float32)
    v2_np = np.arange(6, dtype=np.float32)
    v1 = ht.array(v1_np, dtype=ht.float32, split=0)
    v2 = ht.array(v2_np, dtype=ht.float32, split=0)
    dot = ht.matmul(v1, v2, allow_dtensor=True)
    spy.assert_not_called()
    assert dot.split is None
    assert dot.lshape == ()
    assert np.allclose(dot.numpy(), np.matmul(v1_np, v2_np))

    m_np = np.arange(24, dtype=np.float32).reshape(4, 6)
    m = ht.array(m_np, dtype=ht.float32, split=0)
    mv = ht.matmul(m, ht.array(v2_np, dtype=ht.float32, split=None), allow_dtensor=True)
    spy.assert_not_called()
    exp_mv = np.matmul(m_np, v2_np)
    exp_split = None if comm.size == 1 else 0
    assert mv.split == exp_split
    assert mv.lshape == (exp_mv.shape if exp_split is None else comm.chunk(exp_mv.shape, 0)[1])
    assert np.allclose(mv.numpy(), exp_mv)
