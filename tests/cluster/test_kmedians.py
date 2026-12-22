import os
import unittest

import heat as ht
import numpy as np
import torch

from pathlib import Path
from heat.utils.data.spherical import create_spherical_dataset
from heat.testing.basic_test import TestCase


class TestKMedians(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.CSV_PATH = str(Path(ht.__file__).parent / "datasets" / "iris.csv")

    def test_clusterer(self):
        kmedian = ht.cluster.KMedians()
        self.assertTrue(ht.is_estimator(kmedian))
        self.assertTrue(ht.is_clusterer(kmedian))

    def test_get_and_set_params(self):
        kmedian = ht.cluster.KMedians()
        params = kmedian.get_params()

        self.assertEqual(
            params,
            {"n_clusters": 8, "init": "random", "max_iter": 300, "tol": 1e-4, "random_state": None},
        )

        params["n_clusters"] = 10
        kmedian.set_params(**params)
        self.assertEqual(10, kmedian.n_clusters)

    def test_fit_iris_unsplit(self):
        split = 0
        # get some test data
        iris = ht.load(self.CSV_PATH, sep=";", split=split)

        # fit the clusters
        k = 3
        kmedian = ht.cluster.KMedians(n_clusters=k, random_state=1)
        kmedian.fit(iris)

        # check whether the results are correct
        self.assertIsInstance(kmedian.cluster_centers_, ht.DNDarray)
        self.assertEqual(kmedian.cluster_centers_.shape, (k, iris.shape[1]))
        # same test with init=kmedians++
        kmedian = ht.cluster.KMedians(n_clusters=k, init="kmedians++")
        kmedian.fit(iris)

        # check whether the results are correct
        self.assertIsInstance(kmedian.cluster_centers_, ht.DNDarray)
        self.assertEqual(kmedian.cluster_centers_.shape, (k, iris.shape[1]))

        # same test with init=kmedians++
        kmedian = ht.cluster.KMedians(n_clusters=k, init="batchparallel")
        kmedian.fit(iris)

        # check whether the results are correct
        self.assertIsInstance(kmedian.cluster_centers_, ht.DNDarray)
        self.assertEqual(kmedian.cluster_centers_.shape, (k, iris.shape[1]))

    def test_exceptions(self):
        # get some test data
        iris_split = ht.load(self.CSV_PATH, sep=";", split=1)

        # build a clusterer
        k = 3
        kmedian = ht.cluster.KMedians(n_clusters=k)

        with self.assertRaises(NotImplementedError):
            kmedian.fit(iris_split)
        with self.assertRaises(ValueError):
            kmedian.set_params(foo="bar")
        with self.assertRaises(ValueError):
            kmedian = ht.cluster.KMedians(n_clusters=k, init="random_number")
            kmedian.fit(iris_split)
        with self.assertRaises(NotImplementedError):
            kmedian = ht.cluster.KMedians(n_clusters=k, init="batchparallel")
            kmedian.fit(iris_split)

    def test_spherical_clusters(self):
        seed = 1
        n = 20 * ht.MPI_WORLD.size
        data = create_spherical_dataset(
            num_samples_cluster=n, radius=1.0, offset=4.0, dtype=ht.float32, random_state=seed
        )
        kmedians = ht.cluster.KMedians(n_clusters=4, init="kmedians++")
        kmedians.fit(data)
        self.assertIsInstance(kmedians.cluster_centers_, ht.DNDarray)
        self.assertEqual(kmedians.cluster_centers_.shape, (4, 3))

        # More Samples
        n = 100 * ht.MPI_WORLD.size
        data = create_spherical_dataset(
            num_samples_cluster=n, radius=1.0, offset=4.0, dtype=ht.float32, random_state=seed
        )
        kmedians = ht.cluster.KMedians(n_clusters=4, init="kmedians++")
        kmedians.fit(data)
        self.assertIsInstance(kmedians.cluster_centers_, ht.DNDarray)
        self.assertEqual(kmedians.cluster_centers_.shape, (4, 3))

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
        kmedians = ht.cluster.KMedians(n_clusters=4, init="kmedians++")
        kmedians.fit(data)
        self.assertIsInstance(kmedians.cluster_centers_, ht.DNDarray)
        self.assertEqual(kmedians.cluster_centers_.shape, (4, 3))

        # on Ints (different radius, offset and datatype
        data = create_spherical_dataset(
            num_samples_cluster=n, radius=10.0, offset=40.0, dtype=ht.int32, random_state=seed
        )
        kmedians = ht.cluster.KMedians(n_clusters=4, init="kmedians++")
        kmedians.fit(data)
        self.assertIsInstance(kmedians.cluster_centers_, ht.DNDarray)
        self.assertEqual(kmedians.cluster_centers_.shape, (4, 3))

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
            for init in ["kmedians++", "random"]:
                kmedians = ht.cluster.KMedians(n_clusters=k, init=init, random_state=42)
                kmedians.fit(x)

                self.assertEqual(ht.get_device(), self.device)
                self.assertEqual(kmedians.cluster_centers_.device, self.other_device)
                self.assertEqual(
                    kmedians.cluster_centers_.larray.device,
                    torch.device(self.other_device.torch_device),
                )
                self.assertIsNone(kmedians.cluster_centers_.split)
                self.assertEqual(kmedians.cluster_centers_.shape, (k, 2))
                self.assertEqual(kmedians.cluster_centers_.lshape, (k, 2))

                self.assertEqual(kmedians.labels_.device, self.other_device)
                self.assertEqual(kmedians.labels_.split, split)
                self.assertEqual(kmedians.labels_.lshape, (x.lshape[0], 1))

                fitted_centers = kmedians.cluster_centers_.larray.cpu().numpy()
                dists = np.sum(
                    np.abs(data_np[:, None, :] - fitted_centers[None, :, :]), axis=2
                )
                expected_labels = np.argmin(dists, axis=1, keepdims=True)
                self.assert_array_equal(kmedians.labels_, expected_labels)

        # exercise empty-cluster failsafe allocation on non-default device
        x = ht.array(data_np, dtype=ht.float32, split=0, device=self.other_device)
        far_init = ht.array(
            [[-10.0, 0.0], [10.0, 0.0], [1000.0, 1000.0]],
            dtype=ht.float32,
            device=self.other_device,
        )
        kmedians = ht.cluster.KMedians(n_clusters=3, init=far_init, random_state=42)
        kmedians.fit(x)
        self.assertEqual(kmedians.cluster_centers_.device, self.other_device)
        self.assertIsNone(kmedians.cluster_centers_.split)
        self.assertEqual(kmedians.cluster_centers_.lshape, (3, 2))
        self.assertEqual(kmedians.labels_.device, self.other_device)
        self.assertEqual(kmedians.labels_.split, 0)
        self.assertEqual(kmedians.labels_.lshape, (x.lshape[0], 1))
        fallback_centers = kmedians.cluster_centers_.larray.cpu().numpy()
        self.assertTrue(np.all(fallback_centers >= data_np.min(axis=0) - 1e-6))
        self.assertTrue(np.all(fallback_centers <= data_np.max(axis=0) + 1e-6))
        dists = np.sum(np.abs(data_np[:, None, :] - fallback_centers[None, :, :]), axis=2)
        expected_labels = np.argmin(dists, axis=1, keepdims=True)
        self.assert_array_equal(kmedians.labels_, expected_labels)
