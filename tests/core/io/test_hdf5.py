"""Tests for reading and writing HDF5 files."""

import fnmatch
import os
import random
import shutil
import tempfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable
from unittest import mock

import numpy as np
import torch

import heat as ht
from heat.core.io import hdf5

from ._base import IOTestCase

if ht.io.supports("hdf5"):
    import h5py


@unittest.skipUnless(ht.io.supports("hdf5"), "Requires hdf5")
class TestHDF5(IOTestCase):
    """Tests for reading and writing HDF5 files."""

    def test_load_hdf5(self):
        # HDF5 support is optional

        # default parameters
        iris = ht.load_hdf5(self.HDF5_PATH, self.HDF5_DATASET, dtype=ht.float32)
        self.assertIsInstance(iris, ht.DNDarray)
        self.assertEqual(iris.shape, self.IRIS.shape)
        self.assertEqual(iris.dtype, ht.float32)
        self.assertEqual(iris.larray.dtype, torch.float32)
        self.assertTrue((self.IRIS == iris.larray).all())

        # positive split axis
        iris = ht.load_hdf5(self.HDF5_PATH, self.HDF5_DATASET, split=0)
        self.assertIsInstance(iris, ht.DNDarray)
        self.assertEqual(iris.shape, self.IRIS.shape)
        self.assertEqual(iris.dtype, ht.float64)
        lshape = iris.lshape
        self.assertLessEqual(lshape[0], self.IRIS.shape[0])
        self.assertEqual(lshape[1], self.IRIS.shape[1])

        # negative split axis
        iris = ht.load_hdf5(self.HDF5_PATH, self.HDF5_DATASET, split=-1, dtype=ht.float32)
        self.assertIsInstance(iris, ht.DNDarray)
        self.assertEqual(iris.shape, self.IRIS.shape)
        self.assertEqual(iris.dtype, ht.float32)
        lshape = iris.lshape
        self.assertEqual(lshape[0], self.IRIS.shape[0])
        self.assertLessEqual(lshape[1], self.IRIS.shape[1])

        # different data type
        iris = ht.load_hdf5(self.HDF5_PATH, self.HDF5_DATASET, dtype=ht.int8)
        self.assertIsInstance(iris, ht.DNDarray)
        self.assertEqual(iris.shape, self.IRIS.shape)
        self.assertEqual(iris.dtype, ht.int8)
        self.assertEqual(iris.larray.dtype, torch.int8)

    def test_load_hdf5_exception(self):
        # HDF5 support is optional

        # improper argument types
        with self.assertRaises(TypeError):
            ht.load_hdf5(1, "data")
        with self.assertRaises(TypeError):
            ht.load_hdf5("iris.h5", 1)
        with self.assertRaises(TypeError):
            ht.load_hdf5("iris.h5", dataset="data", split=1.0)

        # file or dataset does not exist
        with self.assertRaises(IOError):
            ht.load_hdf5("foo.h5", dataset="data")
        with self.assertRaises(IOError):
            ht.load_hdf5("iris.h5", dataset="foo")

    def test_save_hdf5(self):
        # HDF5 support is optional
        if not ht.io.supports("hdf5"):
            return

        # local unsplit data
        local_data = ht.arange(100)
        ht.save_hdf5(
            local_data, self.HDF5_OUT_PATH, self.HDF5_DATASET, dtype=torch.int32
        )
        if local_data.comm.rank == 0:
            with h5py.File(self.HDF5_OUT_PATH, "r") as handle:
                comparison = torch.tensor(
                    handle[self.HDF5_DATASET], dtype=torch.int32, device=self.device.torch_device
                )
            self.assertTrue((local_data.larray == comparison).all())

        # distributed data range
        split_data = ht.arange(100, split=0)
        ht.save_hdf5(
            split_data, self.HDF5_OUT_PATH, self.HDF5_DATASET
        )
        if split_data.comm.rank == 0:
            with h5py.File(self.HDF5_OUT_PATH, "r") as handle:
                comparison = torch.tensor(
                    handle[self.HDF5_DATASET], dtype=torch.int32, device=self.device.torch_device
                )
            self.assertTrue((local_data.larray == comparison).all())

    def test_serial_save_hdf5_ring_only_for_split_data(self):
        """Without parallel HDF5, replicated data is written by rank 0 alone."""
        comm = ht.MPI_WORLD
        path = self.HDF5_OUT_PATH
        expected = np.arange(10)
        with (
            mock.patch.object(hdf5, "hdf5_has_mpi", return_value=False),
            mock.patch.object(hdf5, "serialized_writes", wraps=hdf5.serialized_writes) as ring,
        ):
            for split, ring_calls in ((None, 0), (0, 1)):
                with self.subTest(split=split):
                    ht.save_hdf5(ht.array(expected, split=split), path, self.HDF5_DATASET)
                    self.assertEqual(ring.call_count, ring_calls)
                    comm.Barrier()
                    with h5py.File(path, "r") as handle:
                        np.testing.assert_array_equal(handle[self.HDF5_DATASET][...], expected)
                    comm.Barrier()

    def test_serial_save_hdf5_failure_raises_on_every_rank(self):
        """Unsplit data is written by rank 0 alone, but its failure raises everywhere."""
        folder, tmpdir = self.get_tmpdir()
        path = os.path.join(folder, "missing", "data.h5")
        with mock.patch.object(hdf5, "hdf5_has_mpi", return_value=False):
            for split in (None, 0):
                with self.subTest(split=split):
                    with self.assertRaises(OSError):
                        ht.save_hdf5(ht.arange(4, split=split), path, self.HDF5_DATASET)
        ht.MPI_WORLD.Barrier()

    def test_hdf5_more_processes_than_rows(self):
        """Empty shards are written and read without touching the file."""
        folder, tmpdir = self.get_tmpdir()
        path = os.path.join(folder, "data.h5")
        expected = np.arange(6, dtype=np.float32).reshape((2, 3))
        ht.save_hdf5(ht.array(expected, split=0), path, self.HDF5_DATASET)
        for split, slices in ((0, None), (1, None), (0, [slice(1, 2)]), (None, [slice(1, 2)])):
            with self.subTest(split=split, slices=slices):
                loaded = ht.load_hdf5(path, self.HDF5_DATASET, split=split, slices=slices)
                local = expected if slices is None else expected[tuple(slices)]
                _, lshape, _ = ht.MPI_WORLD.chunk(local.shape, split)
                self.assertEqual(loaded.split, split)
                self.assertEqual(loaded.lshape, lshape)
                np.testing.assert_array_equal(loaded.numpy(), local)
        ht.MPI_WORLD.Barrier()

    def test_load_hdf5_rejects_more_slices_than_dimensions(self):
        with self.assertRaisesRegex(ValueError, "more arguments than the length"):
            ht.load_hdf5(self.HDF5_PATH, self.HDF5_DATASET, slices=[slice(None)] * 3)

    def test_load_hdf5_failure_on_one_rank_raises_on_every_rank(self):
        """A rank that cannot open the file must not leave the others waiting."""
        comm = ht.MPI_WORLD
        fail = mock.patch.object(h5py, "File", side_effect=OSError("cannot open on last rank"))
        if comm.rank == comm.size - 1:
            fail.start()
        try:
            with self.assertRaisesRegex(OSError, "cannot open on last rank"):
                ht.load_hdf5(self.HDF5_PATH, self.HDF5_DATASET, split=0)
        finally:
            if comm.rank == comm.size - 1:
                fail.stop()

    def test_save_hdf5_unbalanced(self):
        """Every process writes its own shard, whatever the distribution."""
        folder, tmpdir = self.get_tmpdir()
        for split in (0, 1):
            with self.subTest(split=split):
                values, data = self.unbalanced_array(split)
                path = os.path.join(folder, f"unbalanced_{split}.h5")
                ht.save_hdf5(data, path, self.HDF5_DATASET)
                loaded = ht.load_hdf5(path, self.HDF5_DATASET, split=split)
                _, lshape, _ = ht.MPI_WORLD.chunk(values.shape, split)
                self.assertEqual(loaded.split, split)
                self.assertEqual(loaded.lshape, lshape)
                np.testing.assert_array_equal(loaded.numpy(), values)
        ht.MPI_WORLD.Barrier()

    def test_hdf5_path_without_extension(self):
        """The direct HDF5 API does not require an HDF5 file extension."""
        folder, tmpdir = self.get_tmpdir()
        expected = np.arange(12, dtype=np.float32).reshape((4, 3))
        for suffix in ("", ".bin"):
            for split in (None, 0):
                with self.subTest(suffix=suffix, split=split):
                    path = os.path.join(folder, f"data_{split}{suffix}")
                    ht.save_hdf5(ht.array(expected, split=split), path, self.HDF5_DATASET)
                    ht.MPI_WORLD.Barrier()
                    loaded = ht.load_hdf5(path, self.HDF5_DATASET, split=split)
                    _, lshape, _ = ht.MPI_WORLD.chunk(expected.shape, split)
                    self.assertEqual(loaded.split, split)
                    self.assertEqual(loaded.lshape, lshape)
                    np.testing.assert_array_equal(loaded.numpy(), expected)
        ht.MPI_WORLD.Barrier()

    def test_save_hdf5_exception(self):
        # HDF5 support is optional

        # dummy data
        data = ht.arange(1)

        with self.assertRaises(TypeError):
            ht.save_hdf5(1, self.HDF5_OUT_PATH, self.HDF5_DATASET)
        with self.assertRaises(TypeError):
            ht.save_hdf5(data, 1, self.HDF5_DATASET)
        with self.assertRaises(TypeError):
            ht.save_hdf5(data, self.HDF5_OUT_PATH, 1)

    @unittest.skipIf(not ht.io.supports("hdf5"), reason="Requires HDF5")
    def test_load_partial_hdf5(self):
        test_axis = [None, 0, 1]
        test_slices = [
            (slice(0, 50, None), slice(None, None, None)),
            (slice(0, 50, None), slice(0, 2, None)),
            (slice(50, 100, None), slice(None, None, None)),
            (slice(None, None, None), slice(2, 4, None)),
            (slice(50), None),
            (None, slice(0, 3, 2)),
            (slice(50),),
            (slice(50, 100),),
        ]
        test_cases = [(a, s) for a in test_axis for s in test_slices]

        for axis, slices in test_cases:
            with self.subTest(axis=axis, slices=slices):
                HDF5_DATASET = "data"
                expect_error = False
                for s in slices:
                    if s and s.step not in [None, 1]:
                        expect_error = True
                        break

                if expect_error:
                    with self.assertRaises(ValueError):
                        sliced_iris = ht.load_hdf5(
                            self.HDF5_PATH, HDF5_DATASET, split=axis, slices=slices
                        )
                else:
                    original_iris = ht.load_hdf5(self.HDF5_PATH, HDF5_DATASET, split=axis)
                    tmp_slices = tuple(slice(None) if s is None else s for s in slices)
                    expected_iris = original_iris[tmp_slices]
                    sliced_iris = ht.load_hdf5(self.HDF5_PATH, HDF5_DATASET, split=axis, slices=slices)
                    self.assertTrue(ht.equal(sliced_iris, expected_iris))

    def test_load_multiple_hdf5_even(self):

        import h5py

        N_FILES = 11
        N_ROWS = 4
        N_COLUMNS = 5
        G_SHAPE = (N_FILES * N_ROWS, N_COLUMNS)
        ELEMS = G_SHAPE[0] * G_SHAPE[1]
        comm = ht.MPI_WORLD

        original_data = torch.arange(0, ELEMS, dtype=torch.int64).view(G_SHAPE)

        rank_slices = [comm.chunk(G_SHAPE, split=0, rank=i)[-1][0] for i in range(N_FILES)]  # all row slices
        local_slice = rank_slices[comm.rank]

        Path(self.HDF5_MULTIPLE_FOLDER).mkdir(exist_ok=True)

        if comm.rank == 0:
            for n in range(N_FILES):
                file_path = Path(self.HDF5_MULTIPLE_FOLDER, self.HDF5_MULTIPLE_FILE_PREFIX+str(n)+self.HDF5_MULTIPLE_FILE_ENDING)
                with h5py.File(str(file_path), "w") as file:
                    file[self.HDF5_MULTIPLE_DATASET] = original_data[rank_slices[n]].numpy()

        comm.Barrier()

        dndarray = ht.io.load_multiple_hdf5(self.HDF5_MULTIPLE_FOLDER, self.HDF5_MULTIPLE_DATASET, dtype=torch.int64)
        dndarray_np = dndarray.numpy()
        original_data_np = original_data.numpy()
        self.assertTrue((dndarray_np == original_data_np).all())

    def test_load_multiple_hdf5_uneven(self):

        import h5py

        N_FILES = 9
        N_ROWS = [2, 3, 1, 4, 6, 2, 1, 9, 2]
        TOTAL_ROWS = sum(N_ROWS)
        N_COLUMNS = 2
        G_SHAPE = (TOTAL_ROWS, N_COLUMNS)
        ELEMS = G_SHAPE[0] * G_SHAPE[1]
        comm = ht.MPI_WORLD

        original_data = torch.arange(0, ELEMS, dtype=torch.float32).view(G_SHAPE)

        Path(self.HDF5_MULTIPLE_FOLDER).mkdir(exist_ok=True)

        if comm.rank == 0:
            for n in range(N_FILES):
                file_path = Path(self.HDF5_MULTIPLE_FOLDER, self.HDF5_MULTIPLE_FILE_PREFIX+str(n)+self.HDF5_MULTIPLE_FILE_ENDING)
                written_rows = sum(N_ROWS[:n])
                to_write = N_ROWS[n]
                with h5py.File(str(file_path), "w") as file:
                    file[self.HDF5_MULTIPLE_DATASET] = original_data[written_rows:written_rows+to_write].numpy()

        comm.Barrier()

        dndarray = ht.io.load_multiple_hdf5(self.HDF5_MULTIPLE_FOLDER, self.HDF5_MULTIPLE_DATASET)
        dndarray_np = dndarray.numpy()
        original_data_np = original_data.numpy()
        self.assertTrue((dndarray_np == original_data_np).all())

    def _write_multiple_hdf5(self, data: np.ndarray, sections: list[int]) -> None:
        comm = ht.MPI_WORLD
        folder = Path(self.HDF5_MULTIPLE_FOLDER)
        if comm.rank == 0:
            folder.mkdir(exist_ok=True)
            for n, chunk in enumerate(np.split(data, sections)):
                with h5py.File(folder / f"data_{n}.h5", "w") as handle:
                    handle[self.HDF5_MULTIPLE_DATASET] = chunk
        comm.Barrier()

    def test_load_multiple_hdf5_more_processes_than_rows(self):
        """Ranks without rows get empty shards; extensions match case-insensitively."""
        comm = ht.MPI_WORLD
        folder, tmpdir = self.get_tmpdir()
        data = np.arange(6, dtype=np.float32).reshape((2, 3))
        if comm.rank == 0:
            for name, chunk in zip(("a.H5", "b.Hdf5"), data):
                with h5py.File(os.path.join(folder, name), "w") as handle:
                    handle[self.HDF5_MULTIPLE_DATASET] = chunk[np.newaxis]
            with h5py.File(os.path.join(folder, "c.txt"), "w") as handle:
                handle[self.HDF5_MULTIPLE_DATASET] = data
        comm.Barrier()
        loaded = ht.io.load_multiple_hdf5(folder, self.HDF5_MULTIPLE_DATASET, dtype=ht.float32)
        _, lshape, _ = comm.chunk(data.shape, 0)
        self.assertEqual(loaded.split, 0)
        self.assertEqual(loaded.lshape, lshape)
        np.testing.assert_array_equal(loaded.numpy(), data)
        comm.Barrier()

    def test_load_multiple_hdf5_allocation_error(self):
        """A rank that cannot allocate its slab reports the failure to all callers."""
        folder, tmpdir = self.get_tmpdir()
        comm = ht.MPI_WORLD
        if comm.rank == 0:
            with h5py.File(os.path.join(folder, "data.h5"), "w") as handle:
                handle["data"] = np.arange(comm.size)
        comm.Barrier()
        with mock.patch.object(hdf5.factories, "empty", wraps=hdf5.factories.empty) as allocate:
            if comm.rank == comm.size - 1:
                allocate.side_effect = MemoryError("cannot allocate local shard")
            with self.assertRaisesRegex(MemoryError, "cannot allocate local shard"):
                ht.load_multiple_hdf5(folder, "data", dtype=ht.int64)
        comm.Barrier()

    def test_load_multiple_hdf5_comm_device(self):
        data = np.arange(30, dtype=np.float32).reshape(10, 3)
        self._write_multiple_hdf5(data, [4, 7])

        comm = ht.communication.MPI_SELF
        loaded = ht.io.load_multiple_hdf5(
            Path(self.HDF5_MULTIPLE_FOLDER),
            self.HDF5_MULTIPLE_DATASET,
            dtype=ht.float32,
            device=self.device,
            comm=comm,
        )
        self.assertIs(loaded.comm, comm)
        self.assertEqual(loaded.device, self.device)
        # a single-process communicator holds the whole array on every rank
        self.assertEqual(loaded.lshape, data.shape)
        np.testing.assert_array_equal(loaded.numpy(), data)

    def test_load_multiple_hdf5_closes_files(self):
        data = np.arange(30, dtype=np.float32).reshape(10, 3)
        self._write_multiple_hdf5(data, [4, 7])

        # keep a reference to every handle so that garbage collection cannot close them
        h5py_file = h5py.File
        opened = []

        def record(*args, **kwargs):
            handle = h5py_file(*args, **kwargs)
            opened.append(handle)
            return handle

        with mock.patch.object(h5py, "File", side_effect=record):
            ht.io.load_multiple_hdf5(
                self.HDF5_MULTIPLE_FOLDER, self.HDF5_MULTIPLE_DATASET, dtype=ht.float32
            )
        self.assertTrue(opened)
        self.assertFalse(any(opened), "load_multiple_hdf5 left HDF5 files open")

    @unittest.skipIf(not ht.io.supports("hdf5"), reason="Requires HDF5")
    def test_load_multiple_hdf5_exceptions(self):
        # wrong type for folder path
        with self.assertRaises(TypeError):
            ht.io.load_multiple_hdf5(1, "my_dataset_name")

        # wrong type for dataset name
        with self.assertRaises(TypeError):
            ht.io.load_multiple_hdf5("/my_folder_name", 3.14)

        # wrong type for sorting function
        with self.assertRaises(TypeError):
            ht.io.load_multiple_hdf5("/my_folder_name", "my_dataset_name", sorting_func=5)

        # folder does not exist
        with self.assertRaises(ValueError):
            ht.io.load_multiple_hdf5("/this/folder/does/not/exist", "my_dataset_name")

        import h5py
        comm = ht.MPI_WORLD

        # folder is empty
        empty_folder = Path(self.HDF5_MULTIPLE_FOLDER, "empty_test_folder")
        if comm.rank == 0:
            empty_folder.mkdir(parents=True,exist_ok=True)
        comm.Barrier()
        with self.assertRaises(ValueError):
            ht.io.load_multiple_hdf5(str(empty_folder), "my_dataset_name")
        comm.Barrier()
        if comm.rank == 0:
            empty_folder.rmdir()
        comm.Barrier()

        # Amount of dimensions of all hdf5 files must be the same
        inconsistent_folder = Path(self.HDF5_MULTIPLE_FOLDER, "inconsistent_test_folder")
        if comm.rank == 0:
            inconsistent_folder.mkdir(exist_ok=True)
            # create first file with dataset of shape (4, 5)
            with h5py.File(str(Path(inconsistent_folder, "file_0.h5")), "w") as file:
                file["my_dataset"] = np.random.rand(4, 5)
            # create second file with dataset of shape (4, 5, 6)
            with h5py.File(str(Path(inconsistent_folder, "file_1.h5")), "w") as file:
                file["my_dataset"] = np.random.rand(4, 5, 6)
        comm.Barrier()
        with self.assertRaises(ValueError):
            ht.io.load_multiple_hdf5(str(inconsistent_folder), "my_dataset")
        comm.Barrier()
        if comm.rank == 0:
            shutil.rmtree(inconsistent_folder)

        # Dimension missmatch on ndim
        missmatch_folder = Path(self.HDF5_MULTIPLE_FOLDER, "missmatch_test_folder")
        if comm.rank == 0:
            missmatch_folder.mkdir(exist_ok=True)
            # create first file with dataset of shape (4, 5)
            with h5py.File(str(Path(missmatch_folder, "file_0.h5")), "w") as file:
                file["my_dataset"] = np.random.rand(4, 5)
            # create second file with dataset of shape (6, 5)
            with h5py.File(str(Path(missmatch_folder, "file_1.h5")), "w") as file:
                file["my_dataset"] = np.random.rand(6, 7)
        comm.Barrier()
        with self.assertRaises(ValueError):
            ht.io.load_multiple_hdf5(str(missmatch_folder), "my_dataset", dtype=ht.float32)
        comm.Barrier()
        if comm.rank == 0:
            shutil.rmtree(missmatch_folder)
