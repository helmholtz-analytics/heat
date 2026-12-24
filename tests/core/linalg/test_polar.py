import heat as ht
import unittest
import torch
import numpy as np

from heat.testing.basic_test import TestCase


class TestZolopolar(TestCase):
    def _check_polar(self, A, U, H, dtypetol):
        # check whether output has right type, shape, split, lshape, and dtype
        comm = A.comm
        expected_split = None if comm.size == 1 else A.split
        self.assertTrue(isinstance(U, ht.DNDarray))
        self.assertEqual(U.shape, A.shape)
        self.assertEqual(U.split, expected_split)
        self.assertEqual(
            U.lshape, A.shape if expected_split is None else comm.chunk(A.shape, expected_split)[1]
        )
        self.assertEqual(U.dtype, A.dtype)
        self.assertTrue(isinstance(H, ht.DNDarray))
        self.assertEqual(H.shape, (A.shape[1], A.shape[1]))
        self.assertEqual(H.split, expected_split)
        self.assertEqual(
            H.lshape,
            (A.shape[1], A.shape[1])
            if expected_split is None
            else comm.chunk((A.shape[1], A.shape[1]), expected_split)[1],
        )
        self.assertEqual(H.dtype, A.dtype)

        # check whether output is correct
        A_np = A.numpy()
        U_np = U.numpy()
        H_np = H.numpy()
        # U unitary/orthogonal
        self.assertTrue(
            np.allclose(U_np.conj().T @ U_np, np.eye(U_np.shape[1]), atol=dtypetol, rtol=dtypetol)
        )
        # H Hermitian/symmetric
        self.assertTrue(np.allclose(H_np.conj().T, H_np, atol=dtypetol, rtol=dtypetol))
        # H positive definite, i.e., eigenvalues > 0
        self.assertTrue((np.linalg.eigvalsh(H_np) > 0).all())
        # A = U H
        self.assertTrue(np.allclose(A_np, U_np @ H_np, atol=dtypetol, rtol=dtypetol))

    def test_catch_wrong_inputs(self):
        # if A is not a DNDarray
        with self.assertRaises(TypeError):
            ht.polar("I am clearly not a DNDarray. Do you mind?")
        # test wrong input dimension
        with self.assertRaises(ValueError):
            ht.polar(ht.zeros((10, 10, 10), dtype=ht.float32))
        # test wrong input shape
        with self.assertRaises(ValueError):
            ht.polar(ht.random.rand(10, 11, dtype=ht.float32))
        # test wrong input dtype
        with self.assertRaises(TypeError):
            ht.polar(ht.ones((10, 10), dtype=ht.int32))
        # wrong input for r
        with self.assertRaises(ValueError):
            ht.polar(ht.ones((11, 10)), r=1.0)
        # wrong input for tol
        with self.assertRaises(TypeError):
            ht.polar(ht.ones((11, 10)), r=2, condition_estimate=1)

    def test_polar_split0(self):
        # split=0, float32, no condition estimate provided, silent mode
        for r in range(1, 9):
            with self.subTest(r=r):
                A = ht.random.randn(100, 10 * r, split=0, dtype=ht.float32)
                if (
                    ht.MPI_WORLD.size % r == 0 and ht.MPI_WORLD.size != r
                ) or ht.MPI_WORLD.size == 1:
                    U, H = ht.polar(A, r=r)
                    dtypetol = 1e-4
                    self._check_polar(A, U, H, dtypetol)
                else:
                    with self.assertRaises(ValueError):
                        U, H = ht.polar(A, r=r)

        # cases not covered so far
        A = ht.random.randn(100, 100, split=0, dtype=ht.float64)
        U, H = ht.polar(A, condition_estimate=1.0e16, silent=False)
        dtypetol = 1e-7

        self._check_polar(A, U, H, dtypetol)

        # case without calculating H
        A = ht.random.randn(100, 10, split=0, dtype=ht.float32)
        U = ht.polar(A, calcH=False)
        U_np = U.numpy()
        self.assertTrue(np.allclose(U_np.T @ U_np, np.eye(U_np.shape[1]), atol=1e-4, rtol=1e-4))
        H_np = U_np.T @ A.numpy()
        self.assertTrue(np.allclose(H_np.T, H_np, atol=1e-4, rtol=1e-4))
        self.assertTrue((np.linalg.eigvalsh(H_np) > 0).all())

    def test_polar_split1(self):
        # split=1, float64, condition estimate provided, non-silent mode
        for r in range(1, 9):
            with self.subTest(r=r):
                A = ht.random.randn(100, 99, split=1, dtype=ht.float64)
                if (
                    ht.MPI_WORLD.size % r == 0 and ht.MPI_WORLD.size != r
                ) or ht.MPI_WORLD.size == 1:
                    U, H = ht.polar(A, r=r, silent=False, condition_estimate=1.0e16)
                    dtypetol = 1e-7

                    self._check_polar(A, U, H, dtypetol)
                else:
                    with self.assertRaises(ValueError):
                        U, H = ht.polar(A, r=r)

        # cases not covered so far
        A = ht.random.randn(100, 99, split=1, dtype=ht.float32)
        U, H = ht.polar(A, silent=False, condition_estimate=1.0e16)
        dtypetol = 1e-4
        self._check_polar(A, U, H, dtypetol)

        # case without calculating H
        A = ht.random.randn(100, 100, split=1, dtype=ht.float64)
        U = ht.polar(A, calcH=False, condition_estimate=1.0e16)
        U_np = U.numpy()
        self.assertTrue(np.allclose(U_np.T @ U_np, np.eye(U_np.shape[1]), atol=1e-7, rtol=1e-7))
        H_np = U_np.T @ A.numpy()
        self.assertTrue(np.allclose(H_np.T, H_np, atol=1e-8, rtol=1e-8))
        self.assertTrue((np.linalg.eigvalsh(H_np) > 0).all())

    def test_polar_complex(self):
        if self.is_mps:
            self.skipTest("Complex polar decomposition not tested on MPS")
        for split in [None, 0, 1]:
            for dtype, dtypetol in [(ht.complex64, 1e-3), (ht.complex128, 1e-6)]:
                with self.subTest(split=split, dtype=dtype):
                    A = ht.random.randn(40, 25, split=split, dtype=dtype)
                    U, H = ht.polar(A)
                    self._check_polar(A, U, H, dtypetol)
                    U_only = ht.polar(A, calcH=False)
                    self.assertEqual(U_only.split, None if A.comm.size == 1 else split)
                    self.assertEqual(U_only.lshape, U.lshape)
                    U_np = U_only.numpy()
                    self.assertTrue(
                        np.allclose(
                            U_np.conj().T @ U_np, np.eye(U_np.shape[1]), atol=dtypetol, rtol=dtypetol
                        )
                    )
        # exercise internal condition-number estimation on complex distributed input
        # under both Batchparallel and Threefry RNGs
        prev_state = ht.random.get_state()
        try:
            for generator in ("Batchparallel", "Threefry"):
                setattr(ht.random, "__rng", generator)
                ht.random.set_state((generator, 42, 0))
                A_cond = ht.array(
                    np.random.default_rng(11).standard_normal((40, 25))
                    + 1j * np.random.default_rng(12).standard_normal((40, 25)),
                    dtype=ht.complex128,
                    split=0,
                )
                U_cond, H_cond = ht.polar(A_cond, condition_estimate=0.5)
                self._check_polar(A_cond, U_cond, H_cond, 1e-6)
        finally:
            setattr(ht.random, "__rng", prev_state[0])
            ht.random.set_state(prev_state)
