"""Tests for loading a folder of NumPy .npy files."""

import os
import random

import numpy as np

import heat as ht

from ._base import IOTestCase


class TestNPY(IOTestCase):
    """Tests for loading a folder of NumPy .npy files."""

    def test_load_npy_int(self):
        temp_path, tmpdir = self.get_tmpdir()
        # testing for int arrays
        if ht.MPI_WORLD.rank == 0:
            crea_array = []
            for i in range(0, ht.MPI_WORLD.size * 5):
                x = np.random.randint(1000, size=(random.randint(0, 30), 6, 11))
                np.save(os.path.join(temp_path, f"int_data{i:06d}.npy"), x)
                crea_array.append(x)
            int_array = np.concatenate(crea_array)
        ht.MPI_WORLD.Barrier()
        load_array = ht.load_npy_from_path(
            str(temp_path), dtype=ht.int32, split=0
        )
        load_array_npy = load_array.numpy()

        self.assertIsInstance(load_array, ht.DNDarray)
        self.assertEqual(load_array.dtype, ht.int32)
        if ht.MPI_WORLD.rank == 0:
            self.assertTrue((load_array_npy == int_array).all())

    def test_load_npy_float(self):
        temp_path, tmpdir = self.get_tmpdir()
        # testing for float arrays and split dimension other than 0
        if ht.MPI_WORLD.rank == 0:
            crea_array = []
            for i in range(0, ht.MPI_WORLD.size * 5 + 1):
                x = np.random.rand(2, random.randint(1, 10), 11)
                np.save(os.path.join(temp_path, f"float_data{i:06d}.npy"), x)
                crea_array.append(x)
            float_array = np.concatenate(crea_array, 1)
        ht.MPI_WORLD.Barrier()

        if not self.is_mps:
            # float64 not supported in MPS
            load_array = ht.load_npy_from_path(
                str(temp_path), dtype=ht.float64, split=1
            )
            load_array_npy = load_array.numpy()
            self.assertIsInstance(load_array, ht.DNDarray)
            self.assertEqual(load_array.dtype, ht.float64)
            if ht.MPI_WORLD.rank == 0:
                self.assertTrue((load_array_npy == float_array).all())

    def test_load_npy_bad_shard(self):
        """An invalid file stops every rank before array assembly."""
        path, tmpdir = self.get_tmpdir()
        comm = ht.MPI_WORLD
        if comm.rank == 0:
            for i in range(comm.size):
                np.save(os.path.join(path, f"{i:06d}.npy"), np.array([i]))
            with open(os.path.join(path, f"{comm.size - 1:06d}.npy"), "wb") as handle:
                handle.write(b"invalid npy data")
        comm.Barrier()

        if comm.size > 1:
            with self.assertRaisesRegex(ValueError, "split=None"):
                ht.load_npy_from_path(path, split=None)
        with self.assertRaises(ValueError):
            ht.load_npy_from_path(path, split=0)
        comm.Barrier()

    def test_load_npy_split_none_on_single_process(self):
        """``split=None`` flattens the files and concatenates them in sorted order."""
        folder, tmpdir = self.get_tmpdir()
        path = os.path.join(folder, str(ht.MPI_WORLD.rank))
        os.mkdir(path)
        arrays = [np.arange(6).reshape((2, 3)) + 10 * i for i in range(3)]
        for i in (2, 0, 1):
            np.save(os.path.join(path, f"{i}.npy"), arrays[i])
        loaded = ht.load_npy_from_path(path, split=None, comm=ht.MPI_SELF)
        self.assertIsNone(loaded.split)
        self.assertEqual(loaded.lshape, (18,))
        np.testing.assert_array_equal(loaded.numpy(), np.concatenate(arrays, None))
        ht.MPI_WORLD.Barrier()

    def test_load_npy_exception(self):
        with self.assertRaises(TypeError):
            ht.load_npy_from_path(path=1, split=0)
        with self.assertRaises(TypeError):
            ht.load_npy_from_path("heat/datasets", split="ABC")
        with self.assertRaises(ValueError):
            ht.load_npy_from_path(path="heat", dtype=ht.int64, split=0)
        if ht.MPI_WORLD.size > 1:
            path, tmpdir = self.get_tmpdir()
            if ht.MPI_WORLD.rank == 0:
                x = np.random.rand(2, random.randint(1, 10), 11)
                np.save(os.path.join(path, "float_data"), x)
            ht.MPI_WORLD.Barrier()
            with self.assertRaises(RuntimeError):
                ht.load_npy_from_path(path, dtype=ht.int64, split=0)
            ht.MPI_WORLD.Barrier()
