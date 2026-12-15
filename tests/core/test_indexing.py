import pytest

import heat as ht
from heat.testing.basic_test import TestCase

import torch
import numpy as np

def compare_ht_where_to_numpy_where(ht_res, np_res):
    if isinstance(np_res, tuple):
        assert isinstance(ht_res, tuple)

        assert len(ht_res) == len(np_res)
        for _ht_res, _np_res in zip(ht_res, np_res):
            assert ht.equal(_ht_res, ht.array(_np_res))

        assert ht_res[0].dtype == ht.int64

    else:
        assert np.allclose(ht_res.shape, np_res.shape)
        assert ht.equal(ht_res, ht.array(np_res))
        assert ht_res[0].dtype == ht.types.canonical_heat_type(np_res.dtype)

@pytest.mark.parametrize('split', [None, 0, 1])
@pytest.mark.parametrize('cond_type', ['mean', 'max'])
def test_nonzero(split, cond_type):
    # Pass split=split so the array is distributed across processes
    a = ht.random.random((2 * ht.comm.size, 3 * ht.comm.size, 4 * ht.comm.size), split=split)
    if cond_type == 'mean':
        cond = a > a.mean() / 2
    elif cond_type == 'max':
        cond = a == a.max()
    else:
        raise NotImplementedError

    # 1. As tuple branch
    nz_as_tuple = ht.nonzero(cond, as_tuple=True)
    nz_as_tuple_ref = np.nonzero(cond.numpy())
    for i in range(len(nz_as_tuple)):
        assert nz_as_tuple[i].dtype == ht.int64
        assert np.allclose(nz_as_tuple[i].numpy(), nz_as_tuple_ref[i])
        if cond.is_distributed():
            assert nz_as_tuple[i].split == 0
        else:
            assert nz_as_tuple[i].split is None

    # 2. Single 2D DNDarray branch (as_tuple=False)
    nz_no_tuple = ht.nonzero(cond, as_tuple=False)
    nz_no_tuple_ref = torch.nonzero(cond.resplit(None).larray, as_tuple=False)
    assert nz_no_tuple.dtype == ht.int64
    assert np.allclose(nz_no_tuple.numpy(), nz_no_tuple_ref.cpu().numpy())
    if cond.is_distributed():
        assert nz_no_tuple.split == 0
    else:
        assert nz_no_tuple.split is None

    if cond_type == 'max':
        assert len(cond[cond]) == 1
        for me in nz_as_tuple:
            assert me.shape == (1,)
        assert nz_no_tuple.shape == (1, a.ndim)

@pytest.mark.parametrize('split', [None, 0, 1])
def test_where_against_numpy(split):
    # no x and y
    a = ht.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], split=split)
    cond = a > 3
    ht_res = ht.where(cond)
    np_res = np.where(cond.numpy())
    compare_ht_where_to_numpy_where(ht_res, np_res)
    if split is None or not cond.is_distributed():
        assert ht_res[0].split == None
    else:
        assert ht_res[0].split == 0

    # x and y DNDarray
    a = ht.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], split=split, dtype=ht.float32)
    b = -a
    cond = a > 3
    ht_res = ht.where(cond, a, b)
    np_res = np.where(cond.numpy(), a.numpy(), b.numpy())
    compare_ht_where_to_numpy_where(ht_res, np_res)
    assert ht_res.split == split

    # x and y float
    a = ht.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], split=split, dtype=ht.float32)
    cond = a > 3
    ht_res = ht.where(cond, 1., -1.)
    np_res = np.where(cond.numpy(), 1., -1.)
    compare_ht_where_to_numpy_where(ht_res, np_res.astype(np.float32))
    assert ht_res.split == split

    # x and y int
    a = ht.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], split=split, dtype=ht.float32)
    cond = a > 3
    ht_res = ht.where(cond, 1, -1)
    np_res = np.where(cond.numpy(), 1, -1)
    compare_ht_where_to_numpy_where(ht_res, np_res.astype(np.int32))
    assert ht_res.split == split



@pytest.mark.parametrize('split', [None, 0, 1])
def test_where_nan_inf_not_selected(split):
    # nan or inf in the branch that is not selected must not leak into the result
    a = np.array(
        [[-1.0, 0.0, 1.0], [np.e, 10.0, -5.0], [4.0, -0.5, 2.0], [0.0, 3.0, -2.0]], dtype=np.float32
    )
    x = ht.array(a, split=split)
    with np.errstate(all="ignore"):
        cases = [
            (ht.where(x > 0, ht.log(x), 0.0), np.where(a > 0, np.log(a), 0.0)),
            (ht.where(x != 0, 1.0 / x, 0.0), np.where(a != 0, 1.0 / a, 0.0)),
            (ht.where(x > 0, x, float("nan")), np.where(a > 0, a, np.nan)),
            (ht.where(x > 0, float("inf"), x), np.where(a > 0, np.inf, a)),
            (ht.where(x <= 0, -x, ht.sqrt(-x)), np.where(a <= 0, -a, np.sqrt(-a))),
        ]
    for ht_res, np_res in cases:
        assert ht_res.split == split
        assert ht_res.shape == np_res.shape
        # float32 math on GPUs may differ from NumPy by a few ulps, e.g. log(e) = 0.99999988
        np.testing.assert_allclose(ht_res.numpy(), np_res, rtol=1e-6, equal_nan=True)


def test_where_narrow_cond_not_cast_per_branch():
    # a non-zero 0-d condition must stay non-zero even if a branch has a narrower dtype
    cond = ht.array(1e-30, dtype=ht.float32)  # non-zero in float32, zero in float16
    x = ht.array([1.0], dtype=ht.float32)
    y = ht.array([3.0], dtype=ht.float16)
    res = ht.where(cond, x, y)
    assert res.dtype == ht.float32
    assert res.numpy().tolist() == [1.0]
    res = ht.where(cond, x, ht.array([float("nan")], dtype=ht.float16))
    assert res.numpy().tolist() == [1.0]
    # a 0-d branch must not be cast to bool by a dimensioned boolean condition
    res = ht.where(ht.array([True, False]), ht.array(2.5), ht.array([-1.0, -2.0]))
    assert res.dtype == ht.float32
    assert res.numpy().tolist() == [2.5, -2.0]



def test_where_scalar_branch_cast_like_tensor():
    # a scalar branch is cast like a tensor: no error for values out of range of the result dtype
    res = ht.where(ht.array([1], dtype=ht.int8), ht.array([7], dtype=ht.int8), 1000)
    assert res.dtype == ht.int8
    assert res.numpy().tolist() == [7]
    # float64 result falls back to float32 on MPS instead of failing
    cond = ht.array([True, False])
    res = ht.where(cond, ht.array([1, 2], dtype=ht.int64), 0.0)
    assert res.dtype == (ht.float32 if cond.larray.is_mps else ht.float64)
    assert res.numpy().tolist() == [1.0, 0.0]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_where_dtype_inference_ignores_torch_default_device():
    # CPU arrays must not fail because torch's default device is MPS (no float64 there)
    cond = ht.array([True, False], device="cpu")
    x = ht.array([1.0, 2.0], dtype=ht.float64, device="cpu")
    y = ht.array([3.0, 4.0], dtype=ht.float64, device="cpu")
    torch.set_default_device("mps")
    try:
        res = ht.where(cond, x, y)
    finally:
        torch.set_default_device(None)
    assert res.dtype == ht.float64
    assert res.numpy().tolist() == [1.0, 4.0]


def test_where_mixed_ndim_split_branches():
    # replicated 1-d cond, split 1-d x and split 2-d y: the result keeps the split of y
    cond = ht.array([True, False, True, False])
    x = ht.arange(4, dtype=ht.float32, split=0)
    y = -ht.arange(16, dtype=ht.float32, split=0).reshape((4, 4))
    res = ht.where(cond, x, y)
    np_res = np.where(cond.numpy(), x.numpy(), y.numpy())
    assert res.split == 0
    assert res.numpy().tolist() == np_res.tolist()

@pytest.mark.parametrize("split", [None, 0])
def test_where_preserves_sign_of_zero(split):
    cond = ht.array([False, True, False, True], split=split)
    x = ht.array([-1.0, -0.0, 2.0, 0.0], split=split)
    y = ht.array([-0.0, 5.0, 0.0, 7.0], split=split)
    res = ht.where(cond, x, y).numpy()
    np_res = np.where(cond.numpy(), x.numpy(), y.numpy())
    assert res.tolist() == np_res.tolist()
    assert np.signbit(res).tolist() == np.signbit(np_res).tolist() == [True, True, False, False]


@pytest.mark.parametrize("split", [None, 0])
def test_where_does_not_copy_branches_of_result_dtype(split):
    # a branch that already has the result dtype is used as is, not copied
    x = ht.array([1.0, 2.0, 3.0], dtype=ht.float32, split=split)
    assert ht.core.indexing._as_dtype(x, ht.float32, x) is x
    y = ht.array([1, 2, 3], dtype=ht.int32, split=split)
    y_cast = ht.core.indexing._as_dtype(y, ht.float32, x)
    assert y_cast is not y
    assert y_cast.dtype == ht.float32
    assert y.dtype == ht.int32
    # float64 is float32 on MPS: an MPS float32 branch needs no conversion either
    if x.larray.is_mps:
        assert ht.core.indexing._as_dtype(x, ht.float64, x) is x
    # where itself leaves its inputs unchanged
    cond = ht.array([True, False, True], split=split)
    res = ht.where(cond, x, y)
    assert res.dtype == ht.float32
    assert res.numpy().tolist() == [1.0, 2.0, 3.0]
    assert x.numpy().tolist() == [1.0, 2.0, 3.0]
    assert y.numpy().tolist() == [1, 2, 3]


class TestIndexing(TestCase):
    def test_nonzero_special_cases(self):
        # edge case: single non-zero element
        for split in [None, 0, 1]:
            print(f"Testing split={split}")
            a = ht.zeros((4, 3), dtype=ht.bool, split=split)
            a[1, 2] = True
            nz = ht.indexing.nonzero(a, as_tuple=True)
            self.assertTrue(ht.allclose(a[nz], a[a]))
            a.comm.Barrier()

        # as_tuple = False (torch-style output)
        a = ht.array([[1, 0, 0], [0, 4, 1], [0, 6, 0]], split=1)
        nz = ht.nonzero(a, as_tuple=False)
        self.assertEqual(nz.gshape, (4, 2))
        self.assertEqual(nz.dtype, ht.int64)
        if a.is_distributed():
            self.assertEqual(nz.split, 0)
        else:
            self.assertEqual(nz.split, None)
        t_a =  a.resplit_(None).larray
        t_nz = torch.nonzero(t_a, as_tuple=False)
        self.assertTrue(ht.equal(nz, ht.array(t_nz)))

        # attribute error
        a = a.numpy()
        with self.assertRaises(TypeError):
            ht.nonzero(a)

    def test_where_special_cases(self):
        # not split cond
        a = ht.array([[0.0, 1.0, 2.0], [0.0, 2.0, 4.0], [0.0, 3.0, 6.0]], split=None)
        res = ht.array([[0.0, 1.0, 2.0], [0.0, 2.0, -1.0], [0.0, 3.0, -1.0]], split=None)
        ht_res = ht.where(a < 4.0, a, -1)
        self.assertTrue(
            ht.equal(a[ht.nonzero(a < 4)], ht.array([0.0, 1.0, 2.0, 0.0, 2.0, 0.0, 3.0]))
        )
        self.assertTrue(ht.equal(ht_res, res))
        self.assertEqual(ht_res.gshape, (3, 3))
        self.assertEqual(ht_res.dtype, ht.float32)

        # split cond
        a = ht.array([[0.0, 1.0, 2.0], [0.0, 2.0, 4.0], [0.0, 3.0, 6.0]], split=0)
        res = ht.array([[0.0, 1.0, 2.0], [0.0, 2.0, -1.0], [0.0, 3.0, -1.0]], split=0)
        ht_res = ht.where(a < 4.0, a, -1)
        self.assertTrue(ht.all(ht_res[ht.nonzero(a >= 4)] == -1))
        self.assertTrue(ht.equal(ht_res, res))
        self.assertEqual(ht_res.gshape, (3, 3))
        self.assertEqual(ht_res.dtype, ht.float32)
        self.assertEqual(ht_res.split, 0)

        a = ht.array([[0.0, 1.0, 2.0], [0.0, 2.0, 4.0], [0.0, 3.0, 6.0]], split=1)
        res = ht.array([[0.0, 1.0, 2.0], [0.0, 2.0, -1.0], [0.0, 3.0, -1.0]], split=1)
        ht_res = ht.where(a < 4.0, a, -1.0)
        self.assertTrue(ht.equal(ht_res, res))
        self.assertEqual(ht_res.gshape, (3, 3))
        self.assertEqual(ht_res.dtype, ht.float)
        self.assertEqual(ht_res.split, 1)

        with self.assertRaises(TypeError):
            ht.where(a < 3, a)

        with self.assertRaises(NotImplementedError):
            ht.where(a < 3, ht.ones((3, 3), split=0), ht.ones((3, 3), split=1))
