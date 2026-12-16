"""Tests for the helpers shared by the file-format modules of ``heat.core.io``."""

import itertools
import os
import unittest

import numpy as np

import heat as ht
from heat.core.io import utils
from heat.testing.basic_test import TestCase


class TwoArgumentError(Exception):
    """Pickles by reference, but unpickling calls ``__init__`` with one argument."""

    def __init__(self, message, detail):
        super().__init__(message)
        self.detail = detail


class TestIOUtils(TestCase):
    """Tests for :mod:`heat.core.io.utils`."""

    def test_size_from_slice(self):
        test_cases = [
            (1000, slice(500), 500, 0),
            (10, slice(0, 10, 2), 5, 0),
            (100, slice(10, 50, 3), 14, 10),
            (1000, slice(0), 0, 0),
            (0, slice(0), 0, 0),
        ]
        for size, slice_obj, expected_new_size, expected_offset in test_cases:
            with self.subTest(size=size, slice=slice_obj):
                new_size, offset = utils.size_from_slice(size, slice_obj)
                self.assertEqual(new_size, expected_new_size)
                self.assertEqual(offset, expected_offset)

    def test_compose_slices(self):
        """`x[compose(outer, inner)]` must equal `x[outer][inner]` for any slices.

        `load_zarr` relies on this to read only its own chunk from disk instead of
        materializing the whole requested slice on every process.
        """
        bounds = [None, 0, 1, 3, 7, 11, 12, 13, -1, -4, -13]
        for length in (0, 1, 5, 12):
            data = np.arange(length)
            for start, stop, step in itertools.product(bounds, bounds, [None, 1, 2, -1, -2]):
                outer = slice(start, stop, step)
                for i_start, i_stop, i_step in itertools.product(
                    bounds, bounds, [None, 1, -1]
                ):
                    inner = slice(i_start, i_stop, i_step)
                    composed = utils.compose_slices(outer, inner, length)
                    if not np.array_equal(data[outer][inner], data[composed]):
                        self.fail(
                            f"length={length} {outer} then {inner}: "
                            f"{data[outer][inner]} != {data[composed]} via {composed}"
                        )

    def test_sanitize_path(self):
        self.assertEqual(utils.sanitize_path("some/path"), "some/path")
        with self.assertRaises(TypeError):
            utils.sanitize_path(1)
        with self.assertRaises(TypeError):
            utils.sanitize_path(None)

    def test_extension_of(self):
        self.assertEqual(utils.extension_of("data.h5"), ".h5")
        self.assertEqual(utils.extension_of("a/b/DATA.HDF5"), ".hdf5")
        self.assertEqual(utils.extension_of("data.nc "), ".nc")
        self.assertEqual(utils.extension_of("noextension"), "")

    def test_sanitize_extension(self):
        self.assertEqual(utils.sanitize_extension("d.h5", {".h5", ".hdf5"}, "HDF5"), "d.h5")
        self.assertEqual(utils.sanitize_extension("path/to/store.zarr", {".zarr"}, "Zarr"), "path/to/store.zarr")
        self.assertEqual(utils.sanitize_extension("path/to/store.zarr/", {".zarr"}, "Zarr"), "path/to/store.zarr/")
        with self.assertRaises(ValueError):
            utils.sanitize_extension("d.nc", {".h5", ".hdf5"}, "HDF5")

    def test_sanitize_write_mode(self):
        for mode in ("w", "a", "r+"):
            self.assertEqual(utils.sanitize_write_mode(mode), mode)
        with self.assertRaises(ValueError):
            utils.sanitize_write_mode("x")

    def test_split_file_indices(self):
        for n_files in range(1, 12):
            for size in range(1, min(n_files, 5) + 1):
                with self.subTest(n_files=n_files, size=size):
                    covered = []
                    for rank in range(size):
                        idx, count = utils.split_file_indices(n_files, rank, size)
                        covered.extend(range(idx, idx + count))
                    # every file is read exactly once, and the load is balanced
                    self.assertEqual(covered, list(range(n_files)))

    def test_serialized_write_orders_processes(self):
        comm = ht.MPI_WORLD
        path = os.path.join(os.getcwd(), "test_serialized_write.txt")

        def write_root():
            with open(path, "w") as handle:
                handle.write(f"{comm.rank}\n")

        def write_other():
            with open(path, "a") as handle:
                handle.write(f"{comm.rank}\n")

        utils.serialized_write(comm, True, write_root, write_other)
        comm.Barrier()
        with open(path) as handle:
            ranks = [int(line) for line in handle if line.strip()]
        self.assertEqual(ranks, list(range(comm.size)))
        comm.Barrier()
        if comm.rank == 0:
            os.remove(path)
        comm.Barrier()

    def test_serialized_write_skips_others_when_not_split(self):
        comm = ht.MPI_WORLD
        called = []
        utils.serialized_write(
            comm, False, lambda: called.append("root"), lambda: called.append("other")
        )
        self.assertEqual(called, ["root"] if comm.rank == 0 else [])

    def test_serialized_write_propagates_unpicklable_error(self):
        """The reporting rank keeps its error and peers receive its diagnostic."""
        comm = ht.MPI_WORLD

        class LocalError(Exception):
            pass

        def write():
            if comm.rank == comm.size - 1:
                raise LocalError("write failed")

        if comm.rank == comm.size - 1:
            expected, message = LocalError, "write failed"
        else:
            expected, message = RuntimeError, f"rank {comm.size - 1}: LocalError: write failed"
        with self.assertRaisesRegex(expected, message):
            utils.serialized_write(comm, True, write, write)

    def test_serialized_write_propagates_root_error(self):
        comm = ht.MPI_WORLD

        def boom():
            raise ValueError("boom on root")

        # every process must see the failure, not just the one that raised it
        with self.assertRaises(ValueError):
            utils.serialized_write(comm, True, boom, lambda: None)

    def test_serialized_write_propagates_non_root_error(self):
        """A failure on a rank other than 0 must not deadlock the ring."""
        comm = ht.MPI_WORLD
        if comm.size < 2:
            self.skipTest("Requires at least 2 processes")
        failing_rank = comm.size - 1

        def write_other():
            if comm.rank == failing_rank:
                raise ValueError("boom on a non-root rank")

        with self.assertRaises(ValueError):
            utils.serialized_write(comm, True, lambda: None, write_other)

    def test_propagate_failure_with_unprintable_error(self):
        """Peers get the type name when the error can neither be printed nor pickled."""
        comm = ht.MPI_WORLD
        root = comm.size - 1

        class UnprintableError(Exception):
            def __str__(self):
                raise TypeError("cannot print")

        if comm.rank == root:
            error = UnprintableError()
            with self.assertRaises(UnprintableError) as caught:
                utils.propagate_failure(comm, root + 1, error)
            self.assertIs(caught.exception, error)
        else:
            with self.assertRaises(RuntimeError) as caught:
                utils.propagate_failure(comm, 0)
            self.assertEqual(
                str(caught.exception), f"raised by process rank {root}: UnprintableError"
            )

    def test_propagate_failure_with_error_that_cannot_be_unpickled(self):
        """Peers fall back to the diagnostic when the pickled error cannot be rebuilt."""
        comm = ht.MPI_WORLD
        root = comm.size - 1
        if comm.rank == root:
            error = TwoArgumentError("write failed", "detail")
            with self.assertRaises(TwoArgumentError) as caught:
                utils.propagate_failure(comm, root + 1, error)
            self.assertIs(caught.exception, error)
        else:
            with self.assertRaises(RuntimeError) as caught:
                utils.propagate_failure(comm, 0)
            self.assertEqual(
                str(caught.exception),
                f"raised by process rank {root}: TwoArgumentError: write failed",
            )


if __name__ == "__main__":
    unittest.main()
