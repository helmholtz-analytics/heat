import os
import unittest
import numpy as np
import torch
import heat as ht

from pathlib import Path
from heat.utils.data.spherical import create_spherical_dataset
from heat.testing.basic_test import TestCase


class TestKMeans(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.CSV_PATH = str(Path(ht.__file__).parent / "datasets" / "iris.csv")

    def test_clusterer(self):
        kmeans = ht.cluster.KMeans()
        self.assertTrue(ht.is_estimator(kmeans))
        self.assertTrue(ht.is_clusterer(kmeans))

    def test_get_and_set_params(self):
        kmeans = ht.cluster.KMeans()
        params = kmeans.get_params()

        self.assertEqual(
            params,
            {"n_clusters": 8, "init": "random", "max_iter": 300, "tol": 1e-4, "random_state": None},
        )

        params["n_clusters"] = 10
        kmeans.set_params(**params)
        self.assertEqual(10, kmeans.n_clusters)

    def test_fit_iris_unsplit(self):
        oversampling=10
        for split in [None, 0]:
            # get some test data
            iris = ht.load(self.CSV_PATH, sep=";", split=split)

            # fit the clusters
            k = 3
            kmeans = ht.cluster.KMeans(n_clusters=k)
            kmeans.fit(iris, oversampling=oversampling)

            # check whether the results are correct
            self.assertIsInstance(kmeans.cluster_centers_, ht.DNDarray)
            self.assertEqual(kmeans.cluster_centers_.shape, (k, iris.shape[1]))

            # same test with init=kmeans++
            kmeans = ht.cluster.KMeans(n_clusters=k, init="probability_based")
            kmeans.fit(iris, oversampling=oversampling)

            # check whether the results are correct
            self.assertIsInstance(kmeans.cluster_centers_, ht.DNDarray)
            self.assertEqual(kmeans.cluster_centers_.shape, (k, iris.shape[1]))

        iris = ht.load(self.CSV_PATH, sep=";", split=0)
        # same test with init=batchparallel
        kmeans = ht.cluster.KMeans(n_clusters=k, init="batchparallel")
        kmeans.fit(iris, oversampling=oversampling)

        # check whether the results are correct
        self.assertIsInstance(kmeans.cluster_centers_, ht.DNDarray)
        self.assertEqual(kmeans.cluster_centers_.shape, (k, iris.shape[1]))

    def test_exceptions(self):
        # get some test data
        iris_split = ht.load(self.CSV_PATH, sep=";", split=1)

        # build a clusterer
        k = 3
        kmeans = ht.cluster.KMeans(n_clusters=k)

        with self.assertRaises(NotImplementedError):
            kmeans.fit(iris_split)
        with self.assertRaises(ValueError):
            kmeans.set_params(foo="bar")
        with self.assertRaises(ValueError):
            kmeans = ht.cluster.KMeans(n_clusters=k, init="random_number")
            kmeans.fit(iris_split)
        with self.assertRaises(NotImplementedError):
            kmeans = ht.cluster.KMeans(n_clusters=k, init="batchparallel")
            kmeans.fit(iris_split)
        with self.assertRaises(ValueError):
            kmeans = ht.cluster.KMeans(n_clusters=k, init=np.array([1, 2, 3]))
            kmeans.fit(iris_split)
        with self.assertRaises(ValueError):
            kmeans = ht.cluster.KMeans(n_clusters=k)
            kmeans.fit(iris_split, oversampling=-1)
        with self.assertRaises(ValueError):
            kmeans = ht.cluster.KMeans(n_clusters=k)
            kmeans.fit(iris_split, iter_multiplier=-1)
        with self.assertRaises(ValueError):
            kmeans = ht.cluster.KMeans(n_clusters=k, init=ht.array([1, 2]))
            kmeans.fit(iris_split)
        with self.assertRaises(NotImplementedError):
            kmeans = ht.cluster.KMeans(n_clusters=k, init="probability_based")
            kmeans.fit(iris_split)


    def test_spherical_clusters(self):
        seed = 1
        n = 20 * ht.MPI_WORLD.size
        data = create_spherical_dataset(
            num_samples_cluster=n, radius=1.0, offset=4.0, dtype=ht.float32, random_state=seed
        )

        kmeans = ht.cluster.KMeans(n_clusters=4, init="kmeans++")
        kmeans.fit(data)

        self.assertIsInstance(kmeans.cluster_centers_, ht.DNDarray)
        self.assertEqual(kmeans.cluster_centers_.shape, (4, 3))
        # More Samples
        n = 100 * ht.MPI_WORLD.size
        data = create_spherical_dataset(
            num_samples_cluster=n, radius=1.0, offset=4.0, dtype=ht.float32, random_state=seed
        )
        kmeans = ht.cluster.KMeans(n_clusters=4, init="kmeans++")
        kmeans.fit(data)
        self.assertIsInstance(kmeans.cluster_centers_, ht.DNDarray)
        self.assertEqual(kmeans.cluster_centers_.shape, (4, 3))

        # different datatype
        n = 20 * ht.MPI_WORLD.size
        if self.is_mps:
            # MPS does not support float64
            dtype = ht.float32
        else:
            dtype = ht.float64
        data = create_spherical_dataset(
            num_samples_cluster=n, radius=1.0, offset=4.0, dtype=dtype, random_state=seed
        )
        kmeans = ht.cluster.KMeans(n_clusters=4, init="kmeans++")
        kmeans.fit(data)
        self.assertIsInstance(kmeans.cluster_centers_, ht.DNDarray)
        self.assertEqual(kmeans.cluster_centers_.shape, (4, 3))

        # on Ints (different radius, offset and datatype)
        data = create_spherical_dataset(
            num_samples_cluster=n, radius=10.0, offset=40.0, dtype=ht.int32, random_state=seed
        )
        kmeans = ht.cluster.KMeans(n_clusters=4, init="kmeans++")
        kmeans.fit(data)
        self.assertIsInstance(kmeans.cluster_centers_, ht.DNDarray)
        self.assertEqual(kmeans.cluster_centers_.shape, (4, 3))

    def test_fit_non_default_device(self):
        if self.other_device == self.device:
            self.skipTest("Requires a second device (CPU + GPU/MPS)")
        if self.other_device.torch_device.startswith("mps") and self.comm.size > 1:
            self.skipTest("Multi-rank MPI communication is not supported on MPS")

        self.assertEqual(ht.get_device(), self.device)
        centers_np = np.array([[-10.0, 0.0], [0.0, 10.0], [10.0, 0.0]], dtype=np.float32)
        offsets = np.linspace(-0.2, 0.2, 15, dtype=np.float32)[:, None]
        data_np = np.vstack([c + offsets for c in centers_np])
        k = centers_np.shape[0]

        for split in [None, 0]:
            x = ht.array(data_np, dtype=ht.float32, split=split, device=self.other_device)
            inits = ["kmeans++", "random"] if split is None else ["kmeans++", "random", "batchparallel"]
            for init in inits:
                kmeans = ht.cluster.KMeans(n_clusters=k, init=init, random_state=42)
                kmeans.fit(x)

                self.assertEqual(ht.get_device(), self.device)
                self.assertEqual(kmeans.cluster_centers_.device, self.other_device)
                self.assertEqual(
                    kmeans.cluster_centers_.larray.device,
                    torch.device(self.other_device.torch_device),
                )
                self.assertIsNone(kmeans.cluster_centers_.split)
                self.assertEqual(kmeans.cluster_centers_.shape, (k, 2))
                self.assertEqual(kmeans.cluster_centers_.lshape, (k, 2))

                self.assertEqual(kmeans.labels_.device, self.other_device)
                self.assertEqual(kmeans.labels_.split, split)
                self.assertEqual(kmeans.labels_.lshape, (x.lshape[0], 1))

                # verify labels match nearest fitted cluster center in NumPy
                fitted_centers = kmeans.cluster_centers_.larray.cpu().numpy()
                dists = np.linalg.norm(
                    data_np[:, None, :] - fitted_centers[None, :, :], axis=2
                )
                expected_labels = np.argmin(dists, axis=1, keepdims=True)
                self.assert_array_equal(kmeans.labels_, expected_labels)

                if init == "kmeans++":
                    sorted_fitted = fitted_centers[np.argsort(fitted_centers[:, 0])]
                    sorted_expected = centers_np[np.argsort(centers_np[:, 0])]
                    np.testing.assert_allclose(sorted_fitted, sorted_expected, atol=1e-4)
