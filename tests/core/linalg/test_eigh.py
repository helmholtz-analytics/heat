import heat as ht
import unittest
import numpy as np

from heat.testing.basic_test import TestCase


class TestEigh(TestCase):
    def _check_eigh_result(self, X, Lambda, H):
        dtypetol = 1e-3 if X.dtype in (ht.float32, ht.complex64) else 1e-5
        expected_lambda_dtype = (
            ht.float32 if X.dtype in (ht.float32, ht.complex64) else ht.float64
        )
        comm = X.comm
        self.assertEqual(Lambda.shape, (X.shape[0],))
        self.assertEqual(H.shape, X.shape)
        self.assertEqual(H.split, X.split)
        self.assertEqual(Lambda.split, 0)
        self.assertEqual(
            H.lshape, X.shape if X.split is None else comm.chunk(X.shape, X.split)[1]
        )
        # Recursive spectral divide-and-conquer splits Lambda by subproblem size k (not always balanced)
        self.assertEqual(len(Lambda.lshape), 1)
        self.assertEqual(comm.allreduce(Lambda.lshape[0]), X.shape[0])
        self.assertEqual(H.dtype, X.dtype)
        self.assertEqual(Lambda.dtype, expected_lambda_dtype)

        X_rec = H @ ht.diag(Lambda) @ H.conj().T
        self.assertTrue(ht.norm(X - X_rec) / ht.norm(X) < dtypetol)
        HtH = H.conj().T @ H
        eye_size_H = ht.eye(HtH.shape[0], split=HtH.split, dtype=X.dtype)
        self.assertTrue(ht.norm(HtH - eye_size_H) / ht.norm(eye_size_H) < dtypetol)

        lam_np = np.linalg.eigvalsh(X.numpy())[::-1]
        self.assertTrue(np.allclose(Lambda.numpy(), lam_np, atol=dtypetol, rtol=dtypetol))

    def test_eigh(self):
        # test with default values
        splits = [None, 0, 1]
        dtypes = (
            [ht.float32]
            if self.is_mps
            else [ht.float32, ht.float64, ht.complex64, ht.complex128]
        )
        for split in splits:
            for dtype in dtypes:
                with self.subTest(split=split, dtype=dtype):
                    X = ht.random.randn(100, 100, split=split, dtype=dtype)
                    X = X + X.conj().T.resplit_(X.split)
                    Lambda, H = ht.linalg.eigh(X)
                    self._check_eigh_result(X, Lambda, H)

        # test edge case discussed in #2171
        if not self.is_mps and ht.comm.size == 2:  # with some communicator sizes this fails, see Issue #2093
            X = ht.ones((32, 32), split=0, dtype=ht.float64)
            X = X + X.T.resplit_(X.split)
            Lambda, H = ht.linalg.eigh(X)
            self._check_eigh_result(X, Lambda, H)

    def test_eigh_options(self):
        # test non-default options
        X = ht.random.randn(101, 101, split=0, dtype=ht.float32)
        X = X @ X.T
        Lambda, H = ht.linalg.eigh(X, r_max_zolopd=1, silent=False)
        self._check_eigh_result(X, Lambda, H)

    def test_eigh_complex_threefry_and_small_subproblem(self):
        if self.is_mps:
            self.skipTest("Complex eigh not tested on MPS")
        rng = np.random.default_rng(7)
        prev_state = ht.random.get_state()
        try:
            ht.random.set_state(("Threefry", 42, 0))
            for n, dtypes in ((6, (ht.complex128,)), (25, (ht.complex64, ht.complex128))):
                data = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
                data = data + data.conj().T
                for dtype in dtypes:
                    for split in (None, 0, 1):
                        with self.subTest(n=n, dtype=dtype, split=split):
                            A = ht.array(data, dtype=dtype, split=split)
                            Lambda, V = ht.linalg.eigh(A)
                            self._check_eigh_result(A, Lambda, V)
        finally:
            setattr(ht.random, "__rng", prev_state[0])
            ht.random.set_state(prev_state)

    def test_eigh_catch_wrong_inputs(self):
        # non-DNDarray input
        with self.assertRaises(TypeError):
            ht.linalg.eigh([[1.0, 0.0], [0.0, 1.0]])

        # non-2D DNDarray as input
        X_3d = ht.random.rand(4, 4, 4, split=0, dtype=ht.float32)
        with self.assertRaises(ValueError):
            ht.linalg.eigh(X_3d)

        # unsupported dtype
        X_int = ht.ones((10, 10), split=0, dtype=ht.int32)
        with self.assertRaises(TypeError):
            ht.linalg.eigh(X_int)

        # non-square DNDarray as input
        X = ht.random.rand(100, 101, split=0, dtype=ht.float32)
        with self.assertRaises(ValueError):
            ht.linalg.eigh(X)

        # r_max_zolopd not of right type
        X = ht.random.rand(100, 100, split=0, dtype=ht.float32)
        with self.assertRaises(ValueError):
            ht.linalg.eigh(X, r_max_zolopd=2.2)
