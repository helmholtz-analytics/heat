"""Tests for ``heat.core.io.zarr`` behaviour that is specific to this module."""

import contextlib
import os
import shutil
import unittest
from typing import Iterable
from unittest.mock import MagicMock, patch

import numpy as np
import torch

import heat as ht
from heat.testing.basic_test import TestCase

from ._base import IOTestCase


@unittest.skipUnless(ht.io.supports("zarr"), "Requires zarr")
class TestZarr(TestCase):
    """Tests for the zarr loader's split handling."""

    SHAPE = (20, 10)

    def setUp(self):
        self.path = os.path.join(os.getcwd(), "test_zarr_split.zarr")
        self.data = np.arange(self.SHAPE[0] * self.SHAPE[1], dtype=np.float32).reshape(self.SHAPE)
        if ht.MPI_WORLD.rank == 0:
            import zarr

            try:
                array = zarr.create_array(self.path, shape=self.SHAPE, dtype=np.float32)
            except AttributeError:
                array = zarr.create(store=self.path, shape=self.SHAPE, dtype=np.float32)
            array[:] = self.data
        ht.MPI_WORLD.Barrier()

    def tearDown(self):
        ht.MPI_WORLD.Barrier()
        if ht.MPI_WORLD.rank == 0:
            import shutil

            shutil.rmtree(self.path, ignore_errors=True)
        ht.MPI_WORLD.Barrier()

    def test_split_defaults_to_none(self):
        """`load_zarr` used to default to split=0, unlike every other loader."""
        loaded = ht.load_zarr(self.path)
        self.assertIsNone(loaded.split)
        self.assertTrue(np.array_equal(loaded.numpy(), self.data))

    def test_failure_on_one_rank_raises_on_every_rank(self):
        """A rank that cannot open the store must not leave the others waiting."""
        import zarr

        comm = ht.MPI_WORLD
        fail = patch.object(zarr, "open_array", side_effect=OSError("cannot open on last rank"))
        if comm.rank == comm.size - 1:
            fail.start()
        try:
            with self.assertRaisesRegex(OSError, "cannot open on last rank"):
                ht.load_zarr(self.path, split=0)
        finally:
            if comm.rank == comm.size - 1:
                fail.stop()

    def test_explicit_split_is_honoured(self):
        for split in (0, 1):
            with self.subTest(split=split):
                loaded = ht.load_zarr(self.path, split=split)
                self.assertEqual(loaded.split, split)
                self.assertTrue(np.array_equal(loaded.numpy(), self.data))

    def test_slices_with_default_split(self):
        expected = self.data[2:9, 1:6]
        loaded = ht.load_zarr(self.path, slices=iter((slice(2, 9), slice(1, 6))))
        self.assertIsNone(loaded.split)
        self.assertEqual(loaded.lshape, expected.shape)
        np.testing.assert_array_equal(loaded.numpy(), expected)

    def test_slices_generator_with_explicit_split(self):
        """A generator of slices is consumed once and still selects the requested rows."""
        loaded = ht.load_zarr(self.path, slices=(s for s in [slice(2, 4)]), split=0)
        _, lshape, _ = ht.MPI_WORLD.chunk((2, self.SHAPE[1]), 0)
        self.assertEqual(loaded.split, 0)
        self.assertEqual(loaded.shape, (2, self.SHAPE[1]))
        self.assertEqual(loaded.lshape, lshape)
        np.testing.assert_array_equal(loaded.numpy(), self.data[2:4])

    def test_more_slices_than_dimensions_is_rejected(self):
        """Slicing more axes than the stored array has is an error."""
        with self.assertRaisesRegex(ValueError, "more arguments than the length"):
            ht.load_zarr(self.path, slices=(slice(None),) * 3)

    def test_dtype_is_applied(self):
        """``dtype`` casts the data, given positionally after ``slices`` or by keyword."""
        expected = self.data[2:8].astype(np.int64)
        for split in (None, 0, 1):
            with self.subTest(split=split):
                loaded = ht.load_zarr(self.path, None, split, None, None, slice(2, 8), ht.int64)
                _, lshape, _ = ht.MPI_WORLD.chunk(expected.shape, split)
                self.assertEqual(loaded.dtype, ht.int64)
                self.assertEqual(loaded.split, split)
                self.assertEqual(loaded.lshape, lshape)
                np.testing.assert_array_equal(loaded.numpy(), expected)

        loaded = ht.load(self.path, split=0, dtype=ht.int32)
        _, lshape, _ = ht.MPI_WORLD.chunk(self.SHAPE, 0)
        self.assertEqual(loaded.dtype, ht.int32)
        self.assertEqual(loaded.split, 0)
        self.assertEqual(loaded.lshape, lshape)
        np.testing.assert_array_equal(loaded.numpy(), self.data.astype(np.int32))

    def test_wildcard_without_split_is_rejected(self):
        """Concatenating across files needs an axis, so the None default is an error."""
        with self.assertRaises(ValueError):
            ht.load_zarr(self.path, variable="RECEIVER_*/DATA")



@unittest.skipUnless(ht.io.supports("zarr"), "Requires zarr")
class TestZarrFormat(IOTestCase):
    """Tests moved from the former monolithic tests/core/test_io.py."""

    def test_load_zarr(self):

        import zarr

        test_data = np.arange(self.ZARR_SHAPE[0] * self.ZARR_SHAPE[1]).reshape(self.ZARR_SHAPE)
        dtype = np.float32
        if ht.MPI_WORLD.rank == 0:
            try:
                arr = zarr.create_array(
                    self.ZARR_TEMP_PATH, shape=self.ZARR_SHAPE, dtype=dtype
                )
            except AttributeError:
                arr = zarr.create(
                    store=self.ZARR_TEMP_PATH, shape=self.ZARR_SHAPE, dtype=dtype
                )
            arr[:] = test_data

        ht.MPI_WORLD.handle.Barrier()

        dndarray = ht.load_zarr(self.ZARR_TEMP_PATH)
        dndnumpy = dndarray.numpy()

        if ht.MPI_WORLD.rank == 0:
            self.assertTrue((dndnumpy == test_data).all())

        ht.MPI_WORLD.Barrier()

    def test_load_zarr_group(self):

        import zarr

        ht.MPI_WORLD.Barrier()

        # Write out a nested Zarr store
        original_data = np.arange(np.prod(self.ZARR_SHAPE)).reshape(self.ZARR_SHAPE)
        nested_group_name = "MAIN_0"
        array_name = "DATA"
        variable_path = f"{nested_group_name}/{array_name}"

        if ht.MPI_WORLD.rank == 0:
            root = zarr.open_group(self.ZARR_NESTED_PATH, mode="w")
            main_0 = root.create_group(nested_group_name)
            array = main_0.create_array(
                array_name, shape=original_data.shape, dtype=original_data.dtype
            )
            array[:] = original_data

        ht.MPI_WORLD.Barrier()

        # Test loading using both positional and keyword arguments for different splits
        for split in [None, 0, 1]:
            # Test with positional argument
            with self.subTest(split=split, arg_type="positional"):
                ht_tensor_pos = ht.load(self.ZARR_NESTED_PATH, variable_path, split=split)
                self.assertIsInstance(ht_tensor_pos, ht.DNDarray)
                self.assertEqual(ht_tensor_pos.gshape, original_data.shape)
                self.assertTrue(np.array_equal(ht_tensor_pos.numpy(), original_data))

            # Test with keyword argument
            with self.subTest(split=split, arg_type="keyword"):
                ht_tensor_kw = ht.load(
                    self.ZARR_NESTED_PATH, variable=variable_path, split=split
                )
                self.assertIsInstance(ht_tensor_kw, ht.DNDarray)
                self.assertEqual(ht_tensor_kw.gshape, original_data.shape)
                self.assertTrue(np.array_equal(ht_tensor_kw.numpy(), original_data))

        ht.MPI_WORLD.Barrier()
        # test loading with wildcard
        num_chunks = self.comm.size * 2 + 1
        if self.comm.size > 3:
            # test empty ranks
            num_chunks = self.comm.size - 1

        np_testing_types = [np.int32, np.int64, np.float32, np.complex64]
        if not self.is_mps:
            np_testing_types.extend([np.float64, np.complex128])

        ht.MPI_WORLD.Barrier()
        for dtype in np_testing_types:
            global_data_shape = (num_chunks * 10, num_chunks * 5, 7)
            global_data = np.arange(np.prod(global_data_shape), dtype=dtype).reshape(global_data_shape)
            if self.comm.rank == 0:
                # create zarr store for split=0 and split=1
                chunk_shape_split0 = (10, global_data_shape[1], global_data_shape[2])
                chunk_shape_split1 = (global_data_shape[0], 5, global_data_shape[2])

                root_zarr = zarr.open_group(self.ZARR_OUT_PATH, mode="w")

                for i in range(num_chunks):
                    chunk_data_split0 = global_data[i * chunk_shape_split0[0] : (i + 1) * chunk_shape_split0[0], :, :]
                    chunk_group_split0 = root_zarr.create_group(f"CHUNK_{i}_SPLIT0")
                    array = chunk_group_split0.create_array(
                        "DATA", shape=chunk_data_split0.shape, dtype=chunk_data_split0.dtype
                    )
                    array[:] = chunk_data_split0

                    chunk_data_split1 = global_data[:, i * chunk_shape_split1[1] : (i + 1) * chunk_shape_split1[1], :]
                    chunk_group_split1 = root_zarr.create_group(f"CHUNK_{i}_SPLIT1")
                    array = chunk_group_split1.create_array(
                        "DATA", shape=chunk_data_split1.shape, dtype=chunk_data_split1.dtype
                    )
                    array[:] = chunk_data_split1
            ht.MPI_WORLD.Barrier()

            # test wildcard loading for split=0
            with self.subTest(dtype=dtype, split=0):
                ht_array_split0 = ht.load(self.ZARR_OUT_PATH, variable="CHUNK_*_SPLIT0/DATA", split=0, device=self.device)
                self.assertIsInstance(ht_array_split0, ht.DNDarray)
                self.assertEqual(ht_array_split0.gshape, global_data_shape)
                ht_array_split0.balance_()
                self.assertTrue((ht_array_split0.numpy() == global_data).all())
                self.assertTrue(ht_array_split0.dtype == ht.types.canonical_heat_type(dtype))

            # test wildcard loading for split=1
            with self.subTest(dtype=dtype, split=1):
                ht_array_split1 = ht.load(self.ZARR_OUT_PATH, variable="CHUNK_*_SPLIT1/DATA", split=1, device=self.device)
                self.assertIsInstance(ht_array_split1, ht.DNDarray)
                self.assertEqual(ht_array_split1.gshape, global_data_shape)
                self.assertTrue((ht_array_split1.numpy() == global_data).all())
                self.assertTrue(ht_array_split1.dtype == ht.types.canonical_heat_type(dtype))

            # test wildcard loading with dtype conversion
            with self.subTest(dtype=dtype, split="dtype_conversion"):
                # only for non-complex dtypes
                if not np.issubdtype(dtype, np.complexfloating):
                    ht_array_split0 = ht.load(self.ZARR_OUT_PATH, variable="CHUNK_*_SPLIT0/DATA", split=0, device=self.device, dtype=ht.float32)
                    self.assertIsInstance(ht_array_split0, ht.DNDarray)
                    self.assertEqual(ht_array_split0.gshape, global_data_shape)
                    self.assertTrue((ht_array_split0.numpy() == global_data).all())
                    self.assertTrue(ht_array_split0.dtype == ht.float32)

            ht.MPI_WORLD.Barrier()

            # Test data misconstruction when using the wrong split axis
            with self.subTest(split="split_mismatch_0", dtype=dtype):
                with self.assertRaises(ValueError):
                    test = ht.load(self.ZARR_OUT_PATH, variable="CHUNK_*_SPLIT1/DATA", split=0, device=self.device)
                    self.assertTrue((test.numpy() == global_data).all())

            with self.subTest(split="split_mismatch_1", dtype=dtype):
                with self.assertRaises(ValueError):
                    test = ht.load(self.ZARR_OUT_PATH, variable="CHUNK_*_SPLIT0/DATA", split=1, device=self.device)
                    self.assertFalse((test.numpy() == global_data).all())

            # test exceptions
            with self.subTest(split="split_exception", dtype=dtype):
                with self.assertRaises(ValueError):
                    test = ht.load(self.ZARR_OUT_PATH, variable="CHUNK_*_SPLIT0/DATA", split=3)
            with self.assertRaises(NotImplementedError):
                test = ht.load(self.ZARR_OUT_PATH, variable="CHUNK_*_SPLIT0/DATA", slices=slice(0,10))
            with self.assertRaises(FileNotFoundError):
                test = ht.load(self.ZARR_OUT_PATH, variable="NONEXSISTENT_CHUNK_*_SPLIT0/DATA", split=0)

            ht.MPI_WORLD.Barrier()

    def _write_parts(self, n_parts):
        """Writes ``n_parts`` arrays ``PART_<i>/DATA`` of shape (3, 4), returns them concatenated."""
        import zarr

        parts = np.arange(12 * n_parts, dtype=np.int32).reshape((n_parts, 3, 4))
        if ht.MPI_WORLD.rank == 0:
            root = zarr.open_group(self.ZARR_NESTED_PATH, mode="w")
            for i, part in enumerate(parts):
                group = root.create_group(f"PART_{i:02d}")
                array = group.create_array("DATA", shape=part.shape, dtype=part.dtype)
                array[:] = part
        ht.MPI_WORLD.Barrier()
        return parts.reshape((-1, 4))

    def test_load_zarr_wildcard_dtype(self):
        """A wildcard load casts to ``dtype``, also on processes that read no array."""
        expected = self._write_parts(max(1, ht.MPI_WORLD.size - 1))
        loaded = ht.load_zarr(self.ZARR_NESTED_PATH, "PART_*/DATA", 0, dtype=ht.float32)
        _, lshape, _ = ht.MPI_WORLD.chunk(expected.shape, 0)
        self.assertEqual(loaded.dtype, ht.float32)
        self.assertEqual(loaded.split, 0)
        self.assertEqual(loaded.lshape, lshape)
        np.testing.assert_array_equal(loaded.numpy(), expected.astype(np.float32))

    def test_load_zarr_wildcard_unreadable_array_raises_on_every_rank(self):
        """An array that the last process cannot read raises on all of them, without a hang."""
        n_parts = ht.MPI_WORLD.size
        self._write_parts(n_parts)
        if ht.MPI_WORLD.rank == 0:
            os.remove(os.path.join(self.ZARR_NESTED_PATH, f"PART_{n_parts - 1:02d}", "DATA", "zarr.json"))
        ht.MPI_WORLD.Barrier()
        with self.assertRaises(KeyError):
            ht.load_zarr(self.ZARR_NESTED_PATH, "PART_*/DATA", split=0)

    def test_load_zarr_slice(self):

        import zarr

        test_data = np.arange(25).reshape(5, 5)

        if ht.MPI_WORLD.rank == 0:
            try:
                arr = zarr.create_array(
                    self.ZARR_TEMP_PATH, shape=test_data.shape, dtype=test_data.dtype
                )
            except AttributeError:
                arr = zarr.create(
                    store=self.ZARR_TEMP_PATH, shape=test_data.shape, dtype=test_data.dtype
                )
            arr[:] = test_data

        ht.MPI_WORLD.Barrier()

        slices_to_test = [
            None,
            slice(None),
            slice(1, -1),
            [None],
            [None, slice(None)],
            [None, slice(1, -1)],
            [slice(1, -1)],
            [slice(1, -1), None],
        ]

        for slices in slices_to_test:
            with self.subTest(silces=slices):
                dndarray = ht.load_zarr(self.ZARR_TEMP_PATH, slices=slices)
                dndnumpy = dndarray.numpy()

                if not isinstance(slices, Iterable):
                    slices = [slices]

                slices = tuple(
                    slice(elem) if not isinstance(elem, slice) else elem for elem in slices
                )

                if ht.MPI_WORLD.rank == 0:
                    self.assertTrue((dndnumpy == test_data[slices]).all())

                ht.MPI_WORLD.Barrier()

    def test_save_zarr_scalar(self):
        """Ellipsis assignment also writes a zero-dimensional store."""
        import zarr

        folder, tmpdir = self.get_tmpdir()
        path = os.path.join(folder, "scalar.zarr")
        ht.save_zarr(ht.array(7), path)
        stored = zarr.open_array(path, mode="r")
        self.assertEqual(stored.shape, ())
        self.assertEqual(stored[...].item(), 7)
        ht.MPI_WORLD.Barrier()

    def test_save_zarr_2d_split0(self):

        import zarr

        for type in self.testing_types:
            for dims in [(i, self.ZARR_SHAPE[1]) for i in range(1, max(10, ht.MPI_WORLD.size + 1))]:
                with self.subTest(type=type, dims=dims):
                    n = dims[0] * dims[1]
                    dndarray = ht.arange(0, n, dtype=type, split=0).reshape(dims)
                    ht.save_zarr(dndarray, self.ZARR_OUT_PATH, overwrite=True)
                    dndnumpy = dndarray.numpy()
                    zarr_array = zarr.open_array(self.ZARR_OUT_PATH)

                    if ht.MPI_WORLD.rank == 0:
                        self.assertTrue((dndnumpy == zarr_array).all())

                    ht.MPI_WORLD.handle.Barrier()

    def test_save_zarr_2d_split1(self):

        import zarr

        for type in self.testing_types:
            for dims in [(self.ZARR_SHAPE[0], i) for i in range(1, max(10, ht.MPI_WORLD.size + 1))]:
                with self.subTest(type=type, dims=dims):
                    n = dims[0] * dims[1]
                    dndarray = ht.arange(0, n, dtype=type).reshape(dims).resplit(axis=1)
                    ht.save_zarr(dndarray, self.ZARR_OUT_PATH, overwrite=True)
                    dndnumpy = dndarray.numpy()
                    zarr_array = zarr.open_array(self.ZARR_OUT_PATH)

                    if ht.MPI_WORLD.rank == 0:
                        self.assertTrue((dndnumpy == zarr_array).all())

                    ht.MPI_WORLD.handle.Barrier()

    def test_save_zarr_split_none(self):

        import zarr

        for type in self.testing_types:
            for n in [10, 100, 1000]:
                with self.subTest(type=type, n=n):
                    dndarray = ht.arange(n, dtype=type, split=None)
                    ht.save_zarr(dndarray, self.ZARR_OUT_PATH, overwrite=True)
                    arr = zarr.open_array(self.ZARR_OUT_PATH)
                    dndnumpy = dndarray.numpy()
                    if ht.MPI_WORLD.rank == 0:
                        self.assertTrue((dndnumpy == arr).all())

                    ht.MPI_WORLD.handle.Barrier()

    def test_save_zarr_1d_split_0(self):

        import zarr

        for type in self.testing_types:
            for n in [10, 100, 1000]:
                with self.subTest(type=type, n=n):
                    dndarray = ht.arange(n, dtype=type, split=0)
                    ht.save_zarr(dndarray, self.ZARR_OUT_PATH, overwrite=True)
                    arr = zarr.open_array(self.ZARR_OUT_PATH)
                    dndnumpy = dndarray.numpy()
                    if ht.MPI_WORLD.rank == 0:
                        self.assertTrue((dndnumpy == arr).all())

                    ht.MPI_WORLD.handle.Barrier()

    def test_save_zarr_unbalanced(self):
        """Save a sliced array without shifting elements between ranks."""
        size = ht.MPI_WORLD.size
        data = ht.arange(4 * size, split=0)[1:]
        data.save_zarr(self.ZARR_OUT_PATH)
        loaded = ht.load_zarr(self.ZARR_OUT_PATH, split=0)
        expected = np.arange(1, 4 * size)
        _, lshape, _ = ht.MPI_WORLD.chunk(expected.shape, 0)
        self.assertEqual(loaded.split, 0)
        self.assertEqual(loaded.lshape, lshape)
        np.testing.assert_array_equal(loaded.numpy(), expected)

    def test_save_zarr_creation_error(self):
        """A store creation failure on rank 0 raises on every rank, without a hang (#2713)."""
        data = ht.arange(8, split=0)
        with (
            patch("zarr.create", side_effect=OSError("cannot create store"))
            if ht.MPI_WORLD.rank == 0
            else contextlib.nullcontext()
        ):
            with self.assertRaisesRegex(OSError, "cannot create store"):
                data.save_zarr(self.ZARR_OUT_PATH)

    def test_save_zarr_local_write_errors(self):
        """All ranks see an open or assignment failure on the last rank."""
        import zarr

        data = ht.arange(2 * ht.MPI_WORLD.size, split=0)
        for operation in ("open", "assignment"):
            with self.subTest(operation=operation):
                with patch("zarr.open", wraps=zarr.open) as open_store:
                    if data.comm.rank == data.comm.size - 1:
                        error = OSError(f"{operation} failed")
                        if operation == "open":
                            open_store.side_effect = error
                        else:
                            open_store.return_value = MagicMock()
                            open_store.return_value.__setitem__.side_effect = error
                    with self.assertRaisesRegex(OSError, f"{operation} failed"):
                        data.save_zarr(self.ZARR_OUT_PATH, overwrite=True)

    def test_save_zarr_existing_store_raises_on_every_rank(self):
        """Without ``overwrite``, an existing store is reported on all ranks."""
        data = ht.arange(8, split=0)
        data.save_zarr(self.ZARR_OUT_PATH)
        with self.assertRaisesRegex(RuntimeError, "Given Path already exists."):
            data.save_zarr(self.ZARR_OUT_PATH)

    def test_save_zarr_after_single_process_resplit(self):
        """A single-process ``resplit_`` refreshes the counts used to write the store."""
        folder, tmpdir = self.get_tmpdir()
        path = os.path.join(folder, f"rank_{ht.MPI_WORLD.rank}.zarr")
        expected = np.arange(6).reshape((2, 3))
        data = ht.array(expected, split=0, comm=ht.MPI_SELF)
        data.save_zarr(path)
        data.resplit_(1)
        data.save_zarr(path, overwrite=True)
        loaded = ht.load_zarr(path, comm=ht.MPI_SELF)
        self.assertIsNone(loaded.split)
        self.assertEqual(loaded.lshape, expected.shape)
        np.testing.assert_array_equal(loaded.numpy(), expected)
        ht.MPI_WORLD.Barrier()

    def test_zarr_path_without_extension(self):
        """The direct Zarr API does not require a ``.zarr`` extension."""
        folder, tmpdir = self.get_tmpdir()
        expected = np.arange(12, dtype=np.float32).reshape((4, 3))
        for suffix in ("", ".bin"):
            for split in (None, 0):
                with self.subTest(suffix=suffix, split=split):
                    path = os.path.join(folder, f"data_{split}{suffix}")
                    ht.save_zarr(ht.array(expected, split=split), path)
                    loaded = ht.load_zarr(path, split=split)
                    _, lshape, _ = ht.MPI_WORLD.chunk(expected.shape, split)
                    self.assertEqual(loaded.split, split)
                    self.assertEqual(loaded.lshape, lshape)
                    np.testing.assert_array_equal(loaded.numpy(), expected)
        ht.MPI_WORLD.Barrier()

    def test_save_zarr_chunks_align_with_rank_boundaries(self):
        """Every rank's slab along the split axis starts and ends on a chunk boundary."""
        import zarr

        comm = ht.MPI_WORLD
        if comm.size == 1:
            self.skipTest("Requires at least 2 processes")
        local = torch.full((2 * (comm.rank + 1), 3), comm.rank)
        data = ht.array(local, is_split=0)
        data.save_zarr(self.ZARR_OUT_PATH)
        counts, offsets = data.counts_displs()
        chunk = zarr.open_array(self.ZARR_OUT_PATH).chunks
        self.assertEqual(chunk, (2, 3))
        for count, offset in zip(counts, offsets):
            self.assertEqual(count % chunk[0], 0)
            self.assertEqual(offset % chunk[0], 0)
        loaded = ht.load_zarr(self.ZARR_OUT_PATH, split=0)
        _, lshape, _ = comm.chunk(data.shape, 0)
        self.assertEqual(loaded.split, 0)
        self.assertEqual(loaded.lshape, lshape)
        np.testing.assert_array_equal(loaded.numpy(), data.numpy())

    def test_load_zarr_arguments(self):

        with self.assertRaises(TypeError):
            ht.load_zarr(None)
        with self.assertRaises(TypeError):
            ht.load_zarr("", split="0")
        with self.assertRaises(ValueError):
            ht.load_zarr("", device=1)
        with self.assertRaises(TypeError):
            ht.load_zarr("", slices=0)
        with self.assertRaises(TypeError):
            ht.load_zarr("", slices=[0])

    def test_save_zarr_arguments(self):

        import zarr

        with self.assertRaises(TypeError):
            ht.save_zarr(None, None)
        with self.assertRaises(TypeError):
            ht.save_zarr(None, self.ZARR_TEMP_PATH)
        with self.assertRaises(TypeError):
            ht.save_zarr(ht.arange(3), 1)

        comm = ht.MPI_WORLD
        if comm.rank == 0:
            zarr.create(
                store=self.ZARR_TEMP_PATH,
                shape=(4, 4),
                dtype=ht.types.int.char(),
                overwrite=True,
            )
        comm.Barrier()

        with self.assertRaises(RuntimeError):
            ht.save_zarr(ht.arange(16).reshape((4, 4)), self.ZARR_TEMP_PATH)


if __name__ == "__main__":
    unittest.main()
