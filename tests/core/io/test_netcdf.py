"""Tests for reading and writing NetCDF4 files."""

import fnmatch
import os
import random
import shutil
import tempfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable
from unittest.mock import MagicMock, call, patch

import numpy as np
import torch

import heat as ht
from heat.core.io import netcdf

from ._base import IOTestCase

if ht.io.supports("netcdf"):
    import netCDF4 as nc


@unittest.skipUnless(ht.io.supports("netcdf"), "Requires netcdf")
class TestNetCDF(IOTestCase):
    """Tests for reading and writing NetCDF4 files."""

    def test_load_netcdf(self):
        # netcdf support is optional

        # default parameters
        iris = ht.load_netcdf(self.NETCDF_PATH, self.NETCDF_VARIABLE)
        self.assertIsInstance(iris, ht.DNDarray)
        self.assertEqual(iris.shape, self.IRIS.shape)
        self.assertEqual(iris.dtype, ht.float32)
        self.assertEqual(iris.larray.dtype, torch.float32)
        self.assertTrue((self.IRIS == iris.larray).all())

        # positive split axis
        iris = ht.load_netcdf(self.NETCDF_PATH, self.NETCDF_VARIABLE, split=0)
        self.assertIsInstance(iris, ht.DNDarray)
        self.assertEqual(iris.shape, self.IRIS.shape)
        self.assertEqual(iris.dtype, ht.float32)
        lshape = iris.lshape
        self.assertLessEqual(lshape[0], self.IRIS.shape[0])
        self.assertEqual(lshape[1], self.IRIS.shape[1])

        # negative split axis
        iris = ht.load_netcdf(self.NETCDF_PATH, self.NETCDF_VARIABLE, split=-1)
        self.assertIsInstance(iris, ht.DNDarray)
        self.assertEqual(iris.shape, self.IRIS.shape)
        self.assertEqual(iris.dtype, ht.float32)
        lshape = iris.lshape
        self.assertEqual(lshape[0], self.IRIS.shape[0])
        self.assertLessEqual(lshape[1], self.IRIS.shape[1])

        # different data type
        iris = ht.load_netcdf(self.NETCDF_PATH, self.NETCDF_VARIABLE, dtype=ht.int8)
        self.assertIsInstance(iris, ht.DNDarray)
        self.assertEqual(iris.shape, self.IRIS.shape)
        self.assertEqual(iris.dtype, ht.int8)
        self.assertEqual(iris.larray.dtype, torch.int8)

    def test_load_netcdf_exception(self):
        # netcdf support is optional

        # improper argument types
        with self.assertRaises(TypeError):
            ht.load_netcdf(1, "data")
        with self.assertRaises(TypeError):
            ht.load_netcdf("iris.nc", variable=1)
        with self.assertRaises(TypeError):
            ht.load_netcdf("iris.nc", variable="data", split=1.0)

        # file or variable does not exist
        with self.assertRaises(IOError):
            ht.load_netcdf("foo.nc", variable="data")
        with self.assertRaises(IOError):
            ht.load_netcdf("iris.nc", variable="foo")

    def test_save_netcdf(self):
        # netcdf support is optional

        # local unsplit data
        local_data = ht.arange(100)
        ht.save_netcdf(local_data, self.NETCDF_OUT_PATH, self.NETCDF_VARIABLE)
        if local_data.comm.rank == 0:
            with nc.Dataset(self.NETCDF_OUT_PATH, "r") as handle:
                comparison = torch.tensor(
                    handle[self.NETCDF_VARIABLE][:],
                    dtype=torch.int32,
                    device=self.device.torch_device,
                )
            self.assertTrue((local_data.larray == comparison).all())

        # distributed data range
        split_data = ht.arange(100, split=0)
        ht.save_netcdf(split_data, self.NETCDF_OUT_PATH, self.NETCDF_VARIABLE)
        if split_data.comm.rank == 0:
            with nc.Dataset(self.NETCDF_OUT_PATH, "r") as handle:
                comparison = torch.tensor(
                    handle[self.NETCDF_VARIABLE][:],
                    dtype=torch.int32,
                    device=self.device.torch_device,
                )
            self.assertTrue((local_data.larray == comparison).all())

    def test_dimension_names_for_existing_and_new_variables(self):
        """Existing variables ignore string and tuple names; new variables check the count."""
        path, variable = self.NETCDF_OUT_PATH, self.NETCDF_VARIABLE
        data = ht.arange(6).reshape((2, 3))
        ht.save_netcdf(data, path, variable)
        for names in ("row", ("row",)):
            ht.save_netcdf(data + 1, path, variable, mode="r+", dimension_names=names)
            with self.assertRaisesRegex(ValueError, "names given"):
                ht.save_netcdf(data, path, variable, mode="w", dimension_names=names)
            with self.assertRaisesRegex(ValueError, "names given"):
                ht.save_netcdf(data, path, "new", mode="a", dimension_names=names)
        with self.assertRaisesRegex(ValueError, "names given"):
            ht.save_netcdf(data, path, variable, mode="r+", dimension_names=["row"])

        loaded = ht.load_netcdf(path, variable)
        ht.MPI_WORLD.Barrier()
        self.assertIsNone(loaded.split)
        self.assertEqual(loaded.lshape, (2, 3))
        np.testing.assert_array_equal(loaded.numpy(), np.arange(1, 7).reshape((2, 3)))

    def test_wrong_dimension_count_does_not_truncate_file(self):
        """A bad ``dimension_names`` for ``mode="w"`` raises before the file is opened."""
        path, variable = self.NETCDF_OUT_PATH, self.NETCDF_VARIABLE
        expected = np.arange(6).reshape((2, 3))
        ht.save_netcdf(ht.array(expected, split=0), path, variable)
        for names in ("row", ("row",)):
            with self.subTest(names=names):
                with self.assertRaisesRegex(ValueError, "1 names given for 2 dimensions"):
                    ht.save_netcdf(ht.zeros((2, 3)), path, variable, dimension_names=names)
                loaded = ht.load_netcdf(path, variable)
                self.assertIsNone(loaded.split)
                self.assertEqual(loaded.lshape, expected.shape)
                np.testing.assert_array_equal(loaded.numpy(), expected)
        ht.MPI_WORLD.Barrier()

    def test_netcdf_path_without_extension(self):
        """The direct netCDF API does not require a netCDF file extension."""
        folder, tmpdir = self.get_tmpdir()
        expected = np.arange(12, dtype=np.float32).reshape((4, 3))
        for suffix in ("", ".bin"):
            for split in (None, 0):
                with self.subTest(suffix=suffix, split=split):
                    path = os.path.join(folder, f"data_{split}{suffix}")
                    ht.save_netcdf(ht.array(expected, split=split), path, self.NETCDF_VARIABLE)
                    loaded = ht.load_netcdf(path, self.NETCDF_VARIABLE, split=split)
                    _, lshape, _ = ht.MPI_WORLD.chunk(expected.shape, split)
                    self.assertEqual(loaded.split, split)
                    self.assertEqual(loaded.lshape, lshape)
                    np.testing.assert_array_equal(loaded.numpy(), expected)
        ht.MPI_WORLD.Barrier()

    def test_load_netcdf_split_axis_shorter_than_processes(self):
        """Processes beyond the length of the split axis hold empty shards."""
        expected = np.arange(10, dtype=np.float32).reshape((2, 5))
        ht.save_netcdf(ht.array(expected), self.NETCDF_OUT_PATH, self.NETCDF_VARIABLE)
        loaded = ht.load_netcdf(self.NETCDF_OUT_PATH, self.NETCDF_VARIABLE, split=0)
        _, lshape, _ = ht.MPI_WORLD.chunk(expected.shape, 0)
        self.assertEqual(loaded.split, 0)
        self.assertEqual(loaded.lshape, lshape)
        np.testing.assert_array_equal(loaded.numpy(), expected)

    def test_new_variable_reuses_existing_dimensions(self):
        """A variable created on existing dimensions shares them instead of failing."""
        path, names = self.NETCDF_OUT_PATH, ["row", "column"]
        first = np.arange(6).reshape((2, 3))
        ht.save_netcdf(ht.array(first, split=0), path, "first", dimension_names=names)
        ht.save_netcdf(ht.array(first + 1, split=1), path, "second", "a", names)
        for variable, expected in (("first", first), ("second", first + 1)):
            loaded = ht.load_netcdf(path, variable)
            self.assertIsNone(loaded.split)
            self.assertEqual(loaded.lshape, expected.shape)
            np.testing.assert_array_equal(loaded.numpy(), expected)
        if ht.MPI_WORLD.rank == 0:
            with nc.Dataset(path, "r") as handle:
                self.assertEqual(list(handle.dimensions), names)
        ht.MPI_WORLD.Barrier()

    def test_save_split_data_into_expanded_variable(self):
        """Split data may fill a variable with extra length-1 axes."""
        path, variable = self.NETCDF_OUT_PATH, self.NETCDF_VARIABLE
        ht.save_netcdf(ht.zeros((4, 1, 3), dtype=ht.int32), path, variable)
        ht.save_netcdf(ht.array([7], split=0), path, variable, "r+", file_slices=(1, 0, 2))
        expected = np.zeros((4, 1, 3), dtype=np.int32)
        expected[1, 0, 2] = 7
        loaded = ht.load_netcdf(path, variable)
        self.assertIsNone(loaded.split)
        self.assertEqual(loaded.lshape, expected.shape)
        np.testing.assert_array_equal(loaded.numpy(), expected)
        ht.MPI_WORLD.Barrier()

        with self.assertRaisesRegex(ValueError, "differ in non-empty dimensions"):
            ht.save_netcdf(
                ht.zeros((3, 4), dtype=ht.int32, split=0),
                path,
                variable,
                "r+",
                file_slices=(slice(None), 0, slice(None)),
            )

    def test_save_netcdf_more_processes_than_rows(self):
        """Ranks with empty shards take part in the serialized write without writing."""
        folder, tmpdir = self.get_tmpdir()
        path = os.path.join(folder, "data.nc")
        expected = np.arange(6, dtype=np.float32).reshape((2, 3))
        for split in (None, 0, 1):
            with self.subTest(split=split):
                ht.save_netcdf(ht.array(expected, split=split), path, self.NETCDF_VARIABLE)
                loaded = ht.load_netcdf(path, self.NETCDF_VARIABLE, split=split)
                _, lshape, _ = ht.MPI_WORLD.chunk(expected.shape, split)
                self.assertEqual(loaded.split, split)
                self.assertEqual(loaded.lshape, lshape)
                np.testing.assert_array_equal(loaded.numpy(), expected)
                # every rank must close the file before the next iteration truncates it
                ht.MPI_WORLD.Barrier()

    def test_save_netcdf_failure_raises_on_every_rank(self):
        """A failure to open the file on rank 0 raises on every rank."""
        folder, tmpdir = self.get_tmpdir()
        path = os.path.join(folder, "missing", "data.nc")
        for split in (None, 0):
            with self.subTest(split=split):
                with self.assertRaises(OSError):
                    ht.save_netcdf(ht.arange(4, split=split), path, self.NETCDF_VARIABLE)
        ht.MPI_WORLD.Barrier()

    def test_load_netcdf_failure_on_one_rank_raises_on_every_rank(self):
        """A rank that cannot open the file must not leave the others waiting."""
        comm = ht.MPI_WORLD
        fail = patch.object(nc, "Dataset", side_effect=OSError("cannot open on last rank"))
        if comm.rank == comm.size - 1:
            fail.start()
        try:
            # a parallel open is collective, the other processes would wait in it
            with patch.object(netcdf, "netcdf_has_parallel", return_value=False):
                with self.assertRaisesRegex(OSError, "cannot open on last rank"):
                    ht.load_netcdf(self.NETCDF_PATH, self.NETCDF_VARIABLE, split=0)
        finally:
            if comm.rank == comm.size - 1:
                fail.stop()

    def test_save_netcdf_unbalanced(self):
        """Every process writes its own shard, whatever the distribution."""
        folder, tmpdir = self.get_tmpdir()
        for split in (0, 1):
            with self.subTest(split=split):
                values, data = self.unbalanced_array(split)
                path = os.path.join(folder, f"unbalanced_{split}.nc")
                ht.save_netcdf(data, path, self.NETCDF_VARIABLE)
                loaded = ht.load_netcdf(path, self.NETCDF_VARIABLE, split=split)
                _, lshape, _ = ht.MPI_WORLD.chunk(values.shape, split)
                self.assertEqual(loaded.split, split)
                self.assertEqual(loaded.lshape, lshape)
                np.testing.assert_array_equal(loaded.numpy(), values)
        ht.MPI_WORLD.Barrier()

    def test_merge_slices_selects_local_chunk_of_unsplit_data(self):
        """Unsplit data written in parallel is chunked along axis 0, matching its key."""
        comm = ht.MPI_WORLD
        folder, tmpdir = self.get_tmpdir()
        path = os.path.join(folder, "data.nc")
        ht.save_netcdf(ht.zeros((8, 3)), path, "flat")
        ht.save_netcdf(ht.zeros((2, 6, 3)), path, "stacked", mode="a")
        data = ht.zeros((6, 3))
        _, _, local_slices = comm.chunk(data.shape, 0)
        cases = (
            ("flat", slice(2, 8)),
            ("flat", (slice(1, 7), slice(None))),
            ("flat", slice(7, 1, -1)),
            ("stacked", (1, slice(None), slice(None))),
        )
        with nc.Dataset(path, "r") as handle:
            for variable, file_slices in cases:
                with self.subTest(variable=variable, file_slices=file_slices):
                    var = handle[variable]
                    key = netcdf._merge_slices(var, file_slices, data, local_slices, 0)
                    reference = np.arange(np.prod(var.shape)).reshape(var.shape)
                    expected = reference[file_slices][local_slices]
                    np.testing.assert_array_equal(reference[key].reshape(expected.shape), expected)
        comm.Barrier()

    def test_save_netcdf_scalar(self):
        """A scalar has no shard axis, even with multiple ranks."""
        folder, tmpdir = self.get_tmpdir()
        path = os.path.join(folder, "scalar.nc")
        ht.save_netcdf(ht.array(7), path, "value")
        with nc.Dataset(path) as handle:
            self.assertEqual(handle["value"].shape, ())
            self.assertEqual(handle["value"][...].item(), 7)
        ht.MPI_WORLD.Barrier()

    def test_parallel_unlimited_write_has_one_collective_attempt(self):
        """All ranks set collective mode before an unlimited write, with no local retry."""
        comm = ht.MPI_WORLD
        var, dim = MagicMock(), MagicMock()
        dim.isunlimited.return_value = True
        var.get_dims.return_value = (dim,)
        if comm.rank == comm.size - 1:
            var.__setitem__.side_effect = RuntimeError("parallel write failed")
        with (
            patch.object(netcdf, "netcdf_has_parallel", return_value=True),
            patch.object(nc, "Dataset"),
            patch.object(netcdf, "_get_or_create_variable", return_value=var),
            patch.object(netcdf, "_merge_slices", side_effect=lambda *args: args[3]),
        ):
            with self.assertRaisesRegex(RuntimeError, "parallel write failed"):
                ht.save_netcdf(ht.arange(2 * comm.size), "parallel.nc", "value")
        self.assertEqual(var.mock_calls[1], call.set_collective(True))
        var.__setitem__.assert_called_once()
        self.assertEqual(var.__setitem__.call_args.args[1].shape, (2,))

    def test_reverse_selection_with_empty_shard(self):
        """An empty shard in a reverse slice must not select the entire variable."""
        folder, tmpdir = self.get_tmpdir()
        path = os.path.join(folder, "reverse.nc")
        ht.save_netcdf(ht.arange(3), path, "value")
        ht.save_netcdf(
            ht.arange(3, split=0) + 4, path, "value", mode="r+", file_slices=slice(None, None, -1)
        )
        with nc.Dataset(path) as handle:
            np.testing.assert_array_equal(handle["value"][:], [6, 5, 4])
        ht.MPI_WORLD.Barrier()

    def test_save_netcdf_exception(self):
        # netcdf support is optional

        # dummy data
        data = ht.arange(1)

        with self.assertRaises(TypeError):
            ht.save_netcdf(1, self.NETCDF_OUT_PATH, self.NETCDF_VARIABLE)
        with self.assertRaises(TypeError):
            ht.save_netcdf(data, 1, self.NETCDF_VARIABLE)
        with self.assertRaises(TypeError):
            ht.save_netcdf(data, self.NETCDF_OUT_PATH, 1)
        with self.assertRaises(TypeError):
            ht.save_netcdf(data, self.NETCDF_OUT_PATH, self.NETCDF_VARIABLE, dimension_names=1)
        with self.assertRaises(ValueError):
            ht.save_netcdf(data, self.NETCDF_OUT_PATH, self.NETCDF_VARIABLE, dimension_names=["a", "b"])

    # def test_remove_folder(self):
    # ht.MPI_WORLD.Barrier()
    # try:
    #     os.rmdir(os.getcwd() + '/tmp/')
    # except OSError:
    #     pass
