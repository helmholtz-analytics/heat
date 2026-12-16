import heat as ht
import numpy as np
from mpi4py import MPI

from heat.testing.basic_test import TestCase

atol_fit = 1e-5
atol_inv = 1e-4


# generates a test data set with varying mean and variation per feature; variances of the two last features are zero, mean of the last feature is also zero, whereas mean of second last feature is nonzero.
def _generate_test_data_set(n_data_points, n_features, split, dtype=ht.float32):
    mu = ht.arange(0, n_features)
    mu[-1] = 1e-12
    sigma = ht.arange(n_features - 1, -1, -1)
    sigma[-1] = 1e-9
    sigma[-2] = 1e-9
    return ht.random.normal(mu, sigma, shape=(n_data_points, n_features), split=split, dtype=dtype)


# (nan_index, zero_index) pairs along the distributed axis of length n: both on the first rank,
# both on the last rank, and on the first and last rank in both orders.
def _nan_zero_layouts(n):
    return [(0, 1), (n - 2, n - 1), (0, n - 1), (n - 1, 0)]


# tolerance used by the scalers to detect an (almost) zero scale, see heat/preprocessing/preprocessing.py
def _np_tol(dtype):
    return 1e-7 if dtype == np.float32 else 1e-14


# per-element zero-scale fallback (as scikit-learn's _handle_zeros_in_scale): almost-zero entries
# become 1, NaN entries stay NaN
def _np_handle_zeros(scale, dtype):
    return np.where(np.abs(scale) < _np_tol(dtype), 1.0, scale)


# data with one NaN entry in feature nan_col (row nan_row) and a constant feature const_col
def _nan_and_constant_feature_data(n_rows, n_features, nan_row, nan_col, const_col, const, dtype):
    x = np.random.default_rng(42).standard_normal((n_rows, n_features)).astype(dtype)
    x[:, const_col] = const
    x[nan_row, nan_col] = np.nan
    return x


# checks a featurewise scaler on data with a NaN feature next to a constant feature, for all
# relevant rank layouts, both split axes and float32/float64. The constant feature and all clean
# features are compared with NumPy. The NaN feature itself is only checked if check_nan_feature is
# set: whether it comes out NaN depends on NaN propagation in the reduction used by the scaler
# (distributed max/min, see #2724, and percentile), not on the zero-scale fallback tested here.
def _check_featurewise_scaler_nan_and_constant(
    test, make_scaler, np_transform, const, check_nan_feature=True
):
    size = MPI.COMM_WORLD.Get_size()
    n_rows, n_features = 2 * size + 1, 2 * size
    for dtype, ht_dtype in [(np.float32, ht.float32), (np.float64, ht.float64)]:
        for split in [0, 1]:
            for nan_col, const_col in _nan_zero_layouts(n_features):
                for nan_row in [0, n_rows - 1]:
                    with test.subTest(
                        dtype=dtype, split=split, nan_col=nan_col, const_col=const_col, nan_row=nan_row
                    ):
                        x_np = _nan_and_constant_feature_data(
                            n_rows, n_features, nan_row, nan_col, const_col, const, dtype
                        )
                        X = ht.array(x_np, split=split, dtype=ht_dtype)
                        Y = make_scaler().fit_transform(X)
                        expected = np_transform(x_np.astype(np.float64), dtype)
                        test.assertEqual(Y.split, X.split)
                        test.assertEqual(Y.lshape, X.lshape)
                        test.assertEqual(Y.dtype, ht_dtype)
                        y_np = Y.numpy()
                        # the constant feature gets the fallback scale 1 and is not NaN
                        test.assertFalse(np.isnan(y_np[:, const_col]).any())
                        clean = [c for c in range(n_features) if c != nan_col]
                        np.testing.assert_allclose(
                            y_np[:, clean], expected[:, clean], rtol=1e-5, atol=1e-5
                        )
                        if check_nan_feature:
                            test.assertTrue(np.isnan(y_np[:, nan_col]).all())


class TestStandardScaler(TestCase):
    def test_StandardScaler(self):
        for split in [0, 1]:
            # first option: with copy = True
            copy = True
            X = _generate_test_data_set(
                MPI.COMM_WORLD.Get_size() * 10,
                MPI.COMM_WORLD.Get_size() * 4,
                split=split,
                dtype=ht.float32,
            )
            scaler = ht.preprocessing.StandardScaler(copy=copy)
            scaler.fit(X)
            Y = scaler.transform(X)
            self.assertTrue(ht.allclose(Y.mean(axis=0), ht.zeros(Y.shape[1]), atol=atol_fit))
            # last two features have variance 0 and are not scaled therefore
            self.assertTrue(
                ht.allclose(Y.var(axis=0)[:-2], ht.ones(Y.shape[1])[:-2], atol=atol_fit)
            )
            self.assertTrue(ht.allclose(Y.var(axis=0)[-2:], ht.zeros(2), atol=atol_fit))
            Y = scaler.inverse_transform(Y)
            self.assertTrue(ht.allclose(Y, X, atol=atol_inv))
            Z = ht.zeros(
                (MPI.COMM_WORLD.Get_size() * 10, MPI.COMM_WORLD.Get_size() * 2), split=split
            )
            with self.assertRaises(ValueError):
                scaler.transform(Z)

            # second option: copy = False
            copy = False
            X = _generate_test_data_set(
                MPI.COMM_WORLD.Get_size() * 10,
                MPI.COMM_WORLD.Get_size() * 4,
                split=split,
                dtype=ht.float32,
            )
            X_cpy = X.copy()  # for later checks only...
            scaler = ht.preprocessing.StandardScaler(copy=copy)
            scaler.fit(X)
            scaler.transform(X)
            self.assertTrue(ht.allclose(X.mean(axis=0), ht.zeros(X.shape[1]), atol=atol_fit))
            # last two features have variance 0 and are not scaled therefore
            self.assertTrue(
                ht.allclose(X.var(axis=0)[:-2], ht.ones(X.shape[1])[:-2], atol=atol_fit)
            )
            self.assertTrue(ht.allclose(X.var(axis=0)[-2:], ht.zeros(2), atol=atol_fit))
            scaler.inverse_transform(X)
            self.assertTrue(ht.allclose(X, X_cpy, atol=atol_inv))

        scaler = ht.preprocessing.StandardScaler()
        with self.assertRaises(TypeError):
            scaler.fit(["abc"])
        with self.assertRaises(ValueError):
            scaler.fit(ht.zeros((10, 10, 10), dtype=ht.float32))
        with self.assertRaises(TypeError):
            scaler.fit(ht.zeros(10, 10, dtype=ht.int32))

    def test_StandardScaler_nan_and_constant_feature(self):
        # a constant feature must get the fallback scale even if another feature contains NaN
        def np_transform(x, dtype):
            scale = _np_handle_zeros(x.var(axis=0), dtype)
            return (x - x.mean(axis=0)) / np.sqrt(scale)

        _check_featurewise_scaler_nan_and_constant(
            self, ht.preprocessing.StandardScaler, np_transform, const=5.0
        )


class TestMinMaxScaler(TestCase):
    def test_MinMaxScaler(self):
        for split in [0, 1]:
            # first case: use standard operations
            copy = True
            X = _generate_test_data_set(
                MPI.COMM_WORLD.Get_size() * 10,
                MPI.COMM_WORLD.Get_size() * 4,
                split=split,
                dtype=ht.float32,
            )
            scaler = ht.preprocessing.MinMaxScaler(copy=copy)
            scaler.fit(X)
            Y = scaler.transform(X)
            self.assertTrue(
                ht.allclose(Y.min(axis=0)[:-2], ht.zeros(Y.shape[1])[:-2], atol=atol_fit)
            )
            self.assertTrue(
                ht.allclose(Y.max(axis=0)[:-2], ht.ones(Y.shape[1])[:-2], atol=atol_fit)
            )
            self.assertTrue(ht.allclose(Y.min(axis=0)[-2:], ht.zeros(2), atol=atol_fit))
            self.assertTrue(ht.allclose(Y.max(axis=0)[-2:], ht.zeros(2), atol=atol_fit))
            Y = scaler.inverse_transform(Y)
            self.assertTrue(ht.allclose(Y, X, atol=atol_inv))
            with self.assertRaises(ValueError):
                scaler = ht.preprocessing.MinMaxScaler(feature_range=(0.5, 0.5), copy=copy)
            Z = ht.zeros(
                (MPI.COMM_WORLD.Get_size() * 10, MPI.COMM_WORLD.Get_size() * 2), split=split
            )
            with self.assertRaises(ValueError):
                scaler.transform(Z)
            # second case: use in-place operations
            copy = False
            X = _generate_test_data_set(
                MPI.COMM_WORLD.Get_size() * 10,
                MPI.COMM_WORLD.Get_size() * 4,
                split=split,
                dtype=ht.float32,
            )
            X_cpy = X.copy()  # for comparison only
            scaler = ht.preprocessing.MinMaxScaler(copy=copy)
            scaler.fit(X)
            scaler.transform(X)
            self.assertTrue(
                ht.allclose(X.min(axis=0)[:-2], ht.zeros(X.shape[1])[:-2], atol=atol_fit)
            )
            self.assertTrue(
                ht.allclose(X.max(axis=0)[:-2], ht.ones(X.shape[1])[:-2], atol=atol_fit)
            )
            self.assertTrue(ht.allclose(X.min(axis=0)[-2:], ht.zeros(2), atol=atol_fit))
            self.assertTrue(ht.allclose(X.max(axis=0)[-2:], ht.zeros(2), atol=atol_fit))
            scaler.inverse_transform(X)
            self.assertTrue(ht.allclose(X, X_cpy, atol=atol_inv))

        scaler = ht.preprocessing.MinMaxScaler()
        with self.assertRaises(TypeError):
            scaler.fit(["abc"])
        with self.assertRaises(ValueError):
            scaler.fit(ht.zeros((10, 10, 10), dtype=ht.float32))
        with self.assertRaises(TypeError):
            scaler.fit(ht.zeros(10, 10, dtype=ht.int32))

    def test_MinMaxScaler_nan_and_constant_feature(self):
        def np_transform(x, dtype):
            data_min = x.min(axis=0)
            scale = _np_handle_zeros(x.max(axis=0) - data_min, dtype)
            return (x - data_min) / scale

        _check_featurewise_scaler_nan_and_constant(
            self, ht.preprocessing.MinMaxScaler, np_transform, const=5.0, check_nan_feature=False
        )


class TestNormalizer(TestCase):
    def test_Normalizer(self):
        for split in [0, 1]:
            for copy in [True, False]:
                norms = ["l2", "l1", "max"]
                ords = [2, 1, ht.inf]
                for k in range(3):
                    X = ht.random.randn(
                        MPI.COMM_WORLD.Get_size() * 10, MPI.COMM_WORLD.Get_size() * 4, split=split
                    )
                    X = ht.vstack([X, 1e-16 * ht.random.rand(10, MPI.COMM_WORLD.Get_size() * 4)])
                    scaler = ht.preprocessing.Normalizer(norm=norms[k], copy=copy)
                    scaler.fit(X)
                    if copy:
                        X = scaler.transform(X)
                    else:
                        scaler.transform(X)
                    self.assertTrue(
                        ht.allclose(
                            ht.norm(X, axis=1, ord=ords[k])[:-10],
                            ht.ones(X.shape[0])[:-10],
                            atol=atol_fit,
                        )
                    )
                    self.assertTrue(
                        ht.allclose(
                            ht.norm(X, axis=1, ord=ords[k])[-10:],
                            ht.zeros(X.shape[0])[-10:],
                            atol=atol_fit,
                        )
                    )
                with self.assertRaises(NotImplementedError):
                    scaler = ht.preprocessing.Normalizer(norm="l3", copy=copy)
        scaler = ht.preprocessing.Normalizer()
        with self.assertRaises(TypeError):
            scaler.transform(["abc"])
        with self.assertRaises(ValueError):
            scaler.transform(ht.zeros((10, 10, 10), dtype=ht.float32))
        with self.assertRaises(TypeError):
            scaler.transform(ht.zeros(10, 10, dtype=ht.int32))

    def test_Normalizer_nan_and_zero_row(self):
        # an all-zero row must get the fallback norm 1 even if another row contains NaN
        size = MPI.COMM_WORLD.Get_size()
        n_rows, n_features = 2 * size + 1, 2 * size
        for dtype, ht_dtype in [(np.float32, ht.float32), (np.float64, ht.float64)]:
            for split in [0, 1]:
                for nan_row, zero_row in _nan_zero_layouts(n_rows):
                    for nan_col in [0, n_features - 1]:
                        with self.subTest(
                            dtype=dtype, split=split, nan_row=nan_row, zero_row=zero_row, nan_col=nan_col
                        ):
                            x_np = np.random.default_rng(42).standard_normal((n_rows, n_features))
                            x_np = x_np.astype(dtype)
                            x_np[zero_row] = 0.0
                            x_np[nan_row, nan_col] = np.nan
                            X = ht.array(x_np, split=split, dtype=ht_dtype)
                            Y = ht.preprocessing.Normalizer().fit_transform(X)
                            x64 = x_np.astype(np.float64)
                            norms = np.sqrt((x64**2).sum(axis=1, keepdims=True))
                            expected = x64 / _np_handle_zeros(norms, dtype)
                            self.assertEqual(Y.split, X.split)
                            self.assertEqual(Y.lshape, X.lshape)
                            self.assertEqual(Y.dtype, ht_dtype)
                            y_np = Y.numpy()
                            np.testing.assert_array_equal(y_np[zero_row], np.zeros(n_features))
                            self.assertTrue(np.isnan(y_np[nan_row]).all())
                            np.testing.assert_allclose(
                                y_np, expected, rtol=1e-5, atol=1e-5, equal_nan=True
                            )


    def test_zero_scale_fallback_on_a_custom_communicator(self):
        # one size-one communicator per process, distinct from the default one
        sub = MPI.COMM_WORLD.Split(MPI.COMM_WORLD.Get_rank(), 0)
        comm = ht.MPICommunication(sub)
        try:
            x = np.array([[0.0, 0.0], [np.nan, 1.0], [3.0, 4.0]], dtype=np.float32)
            Y = ht.preprocessing.Normalizer().fit_transform(ht.array(x, split=0, comm=comm))
            norms = np.linalg.norm(x, axis=1, keepdims=True)
            expected = x / np.where(norms < 1e-8, 1.0, norms)
            self.assertEqual(Y.split, 0)
            self.assertEqual(Y.lshape, (3, 2))
            np.testing.assert_allclose(Y.numpy(), expected, rtol=1e-6)

            x = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]], dtype=np.float32)
            Y = ht.preprocessing.StandardScaler().fit_transform(ht.array(x, split=1, comm=comm))
            expected = (x - x.mean(axis=0)) / np.where(x.std(axis=0) < 1e-8, 1.0, x.std(axis=0))
            self.assertEqual(Y.split, 1)
            self.assertEqual(Y.lshape, (3, 2))
            np.testing.assert_allclose(Y.numpy(), expected, rtol=1e-6, atol=1e-6)
        finally:
            sub.Free()


class TestMaxAbsScaler(TestCase):
    def test_MaxAbsScaler(self):
        for split in [0, 1]:
            # first case: use normal operations
            copy = True
            X = _generate_test_data_set(
                MPI.COMM_WORLD.Get_size() * 10,
                MPI.COMM_WORLD.Get_size() * 4,
                split=split,
                dtype=ht.float32,
            )
            scaler = ht.preprocessing.MaxAbsScaler(copy=copy)
            scaler.fit(X)
            Y = scaler.transform(X)
            self.assertTrue(
                ht.allclose(ht.max(ht.abs(Y), axis=0)[:-1], ht.ones(Y.shape[1])[:-1], atol=atol_fit)
            )
            self.assertTrue(ht.allclose(ht.max(ht.abs(Y), axis=0)[-1], ht.zeros(1), atol=atol_fit))
            Y = scaler.inverse_transform(Y)
            self.assertTrue(ht.allclose(Y, X, atol=atol_inv))
            Z = ht.zeros(
                (MPI.COMM_WORLD.Get_size() * 10, MPI.COMM_WORLD.Get_size() * 2), split=split
            )
            with self.assertRaises(ValueError):
                scaler.transform(Z)
            # second case: use in-place operations
            copy = False
            X = _generate_test_data_set(
                MPI.COMM_WORLD.Get_size() * 10,
                MPI.COMM_WORLD.Get_size() * 4,
                split=split,
                dtype=ht.float32,
            )
            X_cpy = X.copy()  # for later comparison only
            scaler = ht.preprocessing.MaxAbsScaler(copy=copy)
            scaler.fit(X)
            scaler.transform(X)
            self.assertTrue(
                ht.allclose(ht.max(ht.abs(X), axis=0)[:-1], ht.ones(X.shape[1])[:-1], atol=atol_fit)
            )
            self.assertTrue(ht.allclose(ht.max(ht.abs(X), axis=0)[-1], ht.zeros(1), atol=atol_fit))
            scaler.inverse_transform(X)
            self.assertTrue(ht.allclose(X, X_cpy, atol=atol_inv))

        scaler = ht.preprocessing.MaxAbsScaler()
        with self.assertRaises(TypeError):
            scaler.fit(["abc"])
        with self.assertRaises(ValueError):
            scaler.fit(ht.zeros((10, 10, 10), dtype=ht.float32))
        with self.assertRaises(TypeError):
            scaler.fit(ht.zeros(10, 10, dtype=ht.int32))

    def test_MaxAbsScaler_nan_and_zero_feature(self):
        def np_transform(x, dtype):
            return x / _np_handle_zeros(np.abs(x).max(axis=0), dtype)

        _check_featurewise_scaler_nan_and_constant(
            self, ht.preprocessing.MaxAbsScaler, np_transform, const=0.0, check_nan_feature=False
        )


class TestRobustScaler(TestCase):
    def test_RobustScaler(self):
        for split in [0, 1]:
            for with_centering in [False, True]:
                for with_scaling in [False, True]:
                    if not with_centering and not with_scaling:
                        with self.assertRaises(ValueError):
                            scaler = ht.preprocessing.RobustScaler(
                                quantile_range=(24.0, 76.0),
                                with_centering=with_centering,
                                with_scaling=with_scaling,
                            )
                    else:
                        # first case: use standard operations
                        copy = True
                        X = _generate_test_data_set(
                            MPI.COMM_WORLD.Get_size() * 10,
                            MPI.COMM_WORLD.Get_size() * 4,
                            split=split,
                            dtype=ht.float32,
                        )
                        scaler = ht.preprocessing.RobustScaler(
                            quantile_range=(24.0, 76.0),
                            copy=copy,
                            with_centering=with_centering,
                            with_scaling=with_scaling,
                        )
                        scaler.fit(X)
                        Y = scaler.transform(X)
                        if with_centering:
                            self.assertTrue(
                                ht.allclose(
                                    ht.median(Y, axis=0), ht.zeros(Y.shape[1]), atol=atol_fit
                                )
                            )
                        if with_scaling:
                            self.assertTrue(
                                ht.allclose(
                                    ht.percentile(Y, 76.0, axis=0)[:-2]
                                    - ht.percentile(Y, 24.0, axis=0)[:-2],
                                    ht.ones(Y.shape[1])[:-2],
                                    atol=atol_fit,
                                )
                            )
                        Y = scaler.inverse_transform(Y)
                        self.assertTrue(ht.allclose(X, Y, atol=atol_inv))
                        with self.assertRaises(ValueError):
                            scaler = ht.preprocessing.RobustScaler(
                                quantile_range=(-0.1, 3.0),
                                copy=copy,
                                with_centering=with_centering,
                                with_scaling=with_scaling,
                            )
                            scaler = ht.preprocessing.RobustScaler(
                                quantile_range=(3.0, 101.0),
                                copy=copy,
                                with_centering=with_centering,
                                with_scaling=with_scaling,
                            )
                            scaler = ht.preprocessing.RobustScaler(
                                quantile_range=(75.0, 23.0),
                                copy=copy,
                                with_centering=with_centering,
                                with_scaling=with_scaling,
                            )
                        Z = ht.zeros(
                            (MPI.COMM_WORLD.Get_size() * 10, MPI.COMM_WORLD.Get_size() * 2),
                            split=split,
                        )
                        with self.assertRaises(ValueError):
                            scaler.transform(Z)
                        # second case: use in-place operations
                        copy = False
                        X = _generate_test_data_set(
                            MPI.COMM_WORLD.Get_size() * 10,
                            MPI.COMM_WORLD.Get_size() * 4,
                            split=split,
                            dtype=ht.float32,
                        )
                        X_cpy = X.copy()  # for comparison only
                        scaler = ht.preprocessing.RobustScaler(
                            quantile_range=(24.0, 76.0),
                            copy=copy,
                            with_centering=with_centering,
                            with_scaling=with_scaling,
                        )
                        scaler.fit(X)
                        scaler.transform(X)
                        if with_centering:
                            self.assertTrue(
                                ht.allclose(
                                    ht.median(X, axis=0), ht.zeros(X.shape[1]), atol=atol_fit
                                )
                            )
                        if with_scaling:
                            self.assertTrue(
                                ht.allclose(
                                    ht.percentile(X, 76.0, axis=0)[:-2]
                                    - ht.percentile(X, 24.0, axis=0)[:-2],
                                    ht.ones(X.shape[1])[:-2],
                                    atol=atol_fit,
                                )
                            )
                        scaler.inverse_transform(X)
                        self.assertTrue(ht.allclose(X, X_cpy, atol=atol_inv))
        scaler = ht.preprocessing.RobustScaler()
        with self.assertRaises(TypeError):
            scaler.fit(["abc"])
        with self.assertRaises(ValueError):
            scaler.fit(ht.zeros((10, 10, 10), dtype=ht.float32))
        with self.assertRaises(TypeError):
            scaler.fit(ht.zeros(10, 10, dtype=ht.int32))

    def test_robust_scaler_sketched(self):
        for split in [0, 1]:
            with_centering = True
            with_scaling = True
            copy = True
            X = _generate_test_data_set(
                MPI.COMM_WORLD.Get_size() * 10,
                MPI.COMM_WORLD.Get_size() * 4,
                split=split,
                dtype=ht.float32,
            )
            scaler = ht.preprocessing.RobustScaler(
                quantile_range=(24.0, 76.0),
                copy=copy,
                with_centering=with_centering,
                with_scaling=with_scaling,
                sketched=True,
            )
            scaler.fit(X)
            Y = scaler.transform(X)
            Y = scaler.inverse_transform(Y)
            self.assertTrue(ht.allclose(X, Y, atol=atol_inv))

    def test_RobustScaler_nan_and_constant_feature(self):
        def np_transform(x, dtype):
            iqr = np.percentile(x, 75.0, axis=0) - np.percentile(x, 25.0, axis=0)
            return (x - np.median(x, axis=0)) / _np_handle_zeros(iqr, dtype)

        _check_featurewise_scaler_nan_and_constant(
            self, ht.preprocessing.RobustScaler, np_transform, const=5.0, check_nan_feature=False
        )
