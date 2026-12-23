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
        kmedoid = ht.cluster.KMedoids()
        self.assertTrue(ht.is_estimator(kmedoid))
        self.assertTrue(ht.is_clusterer(kmedoid))

    def test_get_and_set_params(self):
        kmedoid = ht.cluster.KMedoids()
        params = kmedoid.get_params()

        self.assertEqual(
            params, {"n_clusters": 8, "init": "random", "max_iter": 300, "random_state": None}
        )

        params["n_clusters"] = 10
        kmedoid.set_params(**params)
        self.assertEqual(10, kmedoid.n_clusters)

    def test_fit_iris_unsplit(self):
        split = 0
        # get some test data
        iris = ht.load(self.CSV_PATH, sep=";", split=split)
        # fit the clusters
        k = 3
        kmedoid = ht.cluster.KMedoids(n_clusters=k, random_state=1)
        kmedoid.fit(iris)

        # check whether the results are correct
        self.assertIsInstance(kmedoid.cluster_centers_, ht.DNDarray)
        self.assertEqual(kmedoid.cluster_centers_.shape, (k, iris.shape[1]))
        # same test with init=kmedoids++
        kmedoid = ht.cluster.KMedoids(n_clusters=k, init="kmedoids++")
        kmedoid.fit(iris)

        # check whether the results are correct
        self.assertIsInstance(kmedoid.cluster_centers_, ht.DNDarray)
        self.assertEqual(kmedoid.cluster_centers_.shape, (k, iris.shape[1]))

        # check whether result is actually a datapoint
        for i in range(kmedoid.cluster_centers_.shape[0]):
            self.assertTrue(
                ht.any(ht.sum(ht.abs(kmedoid.cluster_centers_[i, :] - iris), axis=1) == 0)
            )

    def test_exceptions(self):
        # get some test data
        iris_split = ht.load(self.CSV_PATH, sep=";", split=1)

        # build a clusterer
        k = 3
        kmedoid = ht.cluster.KMedoids(n_clusters=k)

        with self.assertRaises(NotImplementedError):
            kmedoid.fit(iris_split)
        with self.assertRaises(ValueError):
            kmedoid.set_params(foo="bar")
        with self.assertRaises(ValueError):
            kmedoid = ht.cluster.KMedoids(n_clusters=k, init="random_number")
            kmedoid.fit(iris_split)

        iris_split = ht.load(self.CSV_PATH, sep=";", split=0)
        with self.assertRaises(ValueError):
            kmedoid = ht.cluster.KMedoids(n_clusters=k, init="batchparallel")
            kmedoid.fit(iris_split)

    def test_spherical_clusters(self):
        seed = 1
        n = 20 * ht.MPI_WORLD.size
        data = create_spherical_dataset(
            num_samples_cluster=n, radius=1.0, offset=4.0, dtype=ht.float32, random_state=seed
        )
        kmedoid = ht.cluster.KMedoids(n_clusters=4, init="kmedoids++")
        kmedoid.fit(data)
        self.assertIsInstance(kmedoid.cluster_centers_, ht.DNDarray)
        self.assertEqual(kmedoid.cluster_centers_.shape, (4, 3))
        for i in range(kmedoid.cluster_centers_.shape[0]):
            self.assertTrue(
                ht.any(ht.sum(ht.abs(kmedoid.cluster_centers_[i, :] - data), axis=1) == 0)
            )

        # More Samples
        n = 100 * ht.MPI_WORLD.size
        data = create_spherical_dataset(
            num_samples_cluster=n, radius=1.0, offset=4.0, dtype=ht.float32, random_state=seed
        )
        kmedoid = ht.cluster.KMedoids(n_clusters=4, init="kmedoids++")
        kmedoid.fit(data)
        self.assertIsInstance(kmedoid.cluster_centers_, ht.DNDarray)
        self.assertEqual(kmedoid.cluster_centers_.shape, (4, 3))
        # check whether result is actually a datapoint
        for i in range(kmedoid.cluster_centers_.shape[0]):
            self.assertTrue(
                ht.any(ht.sum(ht.abs(kmedoid.cluster_centers_[i, :] - data), axis=1) == 0)
            )

        # different datatype
        n = 20 * ht.MPI_WORLD.size
        # MPS does not support float64
        if self.is_mps:
            dtype = ht.float32
        else:
            dtype = ht.float64
        data = create_spherical_dataset(
            num_samples_cluster=n, radius=1.0, offset=4.0, dtype=dtype, random_state=seed
        )
        kmedoid = ht.cluster.KMedoids(n_clusters=4, init="kmedoids++")
        kmedoid.fit(data)
        self.assertIsInstance(kmedoid.cluster_centers_, ht.DNDarray)
        self.assertEqual(kmedoid.cluster_centers_.shape, (4, 3))
        for i in range(kmedoid.cluster_centers_.shape[0]):
            self.assertTrue(
                ht.any(ht.sum(ht.abs(kmedoid.cluster_centers_[i, :] - data), axis=1) == 0)
            )

        # on Ints (different radius, offset and datatype
        data = create_spherical_dataset(
            num_samples_cluster=n, radius=10.0, offset=40.0, dtype=ht.int32, random_state=seed
        )
        kmedoid = ht.cluster.KMedoids(n_clusters=4, init="kmedoids++")
        kmedoid.fit(data)
        self.assertIsInstance(kmedoid.cluster_centers_, ht.DNDarray)
        self.assertEqual(kmedoid.cluster_centers_.shape, (4, 3))
        for i in range(kmedoid.cluster_centers_.shape[0]):
            self.assertTrue(
                ht.any(ht.sum(ht.abs(kmedoid.cluster_centers_[i, :] - data), axis=1) == 0)
            )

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

        x = ht.array(data_np, dtype=ht.float32, split=0, device=self.other_device)
        for init in ["kmedoids++", "random"]:
            kmedoid = ht.cluster.KMedoids(n_clusters=k, init=init, random_state=42)
            kmedoid.fit(x)

            self.assertEqual(ht.get_device(), self.device)
            self.assertEqual(kmedoid.cluster_centers_.device, self.other_device)
            self.assertEqual(
                kmedoid.cluster_centers_.larray.device,
                torch.device(self.other_device.torch_device),
            )
            self.assertIsNone(kmedoid.cluster_centers_.split)
            self.assertEqual(kmedoid.cluster_centers_.shape, (k, 2))
            self.assertEqual(kmedoid.cluster_centers_.lshape, (k, 2))

            self.assertEqual(kmedoid.labels_.device, self.other_device)
            self.assertEqual(kmedoid.labels_.split, 0)
            self.assertEqual(kmedoid.labels_.lshape, (x.lshape[0], 1))

            fitted_centers = kmedoid.cluster_centers_.larray.cpu().numpy()
            dists = np.sum(np.abs(data_np[:, None, :] - fitted_centers[None, :, :]), axis=2)
            expected_labels = np.argmin(dists, axis=1, keepdims=True)
            self.assert_array_equal(kmedoid.labels_, expected_labels)

        # exercise empty-cluster failsafe allocation on non-default device
        far_init = ht.array(
            [[-10.0, 0.0], [10.0, 0.0], [1000.0, 1000.0]],
            dtype=ht.float32,
            device=self.other_device,
        )
        kmedoid = ht.cluster.KMedoids(n_clusters=3, init=far_init, random_state=42)
        kmedoid.fit(x)
        self.assertEqual(kmedoid.cluster_centers_.device, self.other_device)
        self.assertIsNone(kmedoid.cluster_centers_.split)
        self.assertEqual(kmedoid.cluster_centers_.lshape, (3, 2))
        self.assertEqual(kmedoid.labels_.device, self.other_device)
        self.assertEqual(kmedoid.labels_.split, 0)
        self.assertEqual(kmedoid.labels_.lshape, (x.lshape[0], 1))
        fallback_centers = kmedoid.cluster_centers_.larray.cpu().numpy()
        for center in fallback_centers:
            self.assertTrue(np.any(np.all(data_np == center, axis=1)))
        dists = np.sum(np.abs(data_np[:, None, :] - fallback_centers[None, :, :]), axis=2)
        expected_labels = np.argmin(dists, axis=1, keepdims=True)
        self.assert_array_equal(kmedoid.labels_, expected_labels)
