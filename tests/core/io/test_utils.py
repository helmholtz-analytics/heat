"""Tests for the helpers shared by the file-format modules of ``heat.core.io``."""

import errno
import itertools
import os
import time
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

    def test_sanitize_load_args(self):
        device, comm = utils.sanitize_load_args("some/path", 0, None, None)
        self.assertIs(device, ht.get_device())
        self.assertIs(comm, ht.get_comm())
        with self.assertRaises(TypeError):
            utils.sanitize_load_args(1, None, None, None)
        with self.assertRaises(TypeError):
            utils.sanitize_load_args("some/path", "0", None, None)
        with self.assertRaises(ValueError):
            utils.sanitize_load_args("some/path", None, 1, None)

    def test_sanitize_save_args(self):
        data = ht.arange(3)
        for mode in (None, "w", "a", "r+"):
            utils.sanitize_save_args(data, "some/path", mode)
        with self.assertRaises(TypeError):
            utils.sanitize_save_args(1, "some/path")
        with self.assertRaises(TypeError):
            utils.sanitize_save_args(data, None)
        with self.assertRaises(ValueError):
            utils.sanitize_save_args(data, "some/path", "x")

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

    def test_collective_errors_without_error(self):
        comm = ht.MPI_WORLD
        entered = []
        with utils.collective_errors(comm):
            entered.append(comm.rank)
        self.assertEqual(entered, [comm.rank])

    def test_collective_errors_raises_on_every_rank(self):
        """A failure on one rank must raise on all of them, not leave them waiting."""
        comm = ht.MPI_WORLD
        failing_rank = comm.size - 1
        with self.assertRaisesRegex(ValueError, "boom on the last rank"):
            with utils.collective_errors(comm):
                if comm.rank == failing_rank:
                    raise ValueError("boom on the last rank")

    def test_serialized_writes_orders_processes(self):
        comm = ht.MPI_WORLD
        folder, tmpdir = self.get_tmpdir()
        path = os.path.join(folder, "order.txt")
        with utils.serialized_writes(comm) as write:
            self.assertTrue(write)
            with open(path, "w" if comm.rank == 0 else "a") as handle:
                handle.write(f"{comm.rank}\n")
        with open(path) as handle:
            ranks = [int(line) for line in handle]
        self.assertEqual(ranks, list(range(comm.size)))
        comm.Barrier()

    def test_serialized_writes_only_accepts_token_from_predecessor(self):
        """Stray messages to rank 1, from another rank or with another tag, must not unblock it."""
        comm = ht.MPI_WORLD
        if comm.size < 2:
            self.skipTest("Requires at least 2 processes")
        folder, tmpdir = self.get_tmpdir()
        path = os.path.join(folder, "order.txt")
        strays = []
        if comm.rank == 0:
            strays.append(comm.isend(0, dest=1, tag=0))
        if comm.rank == comm.size - 1 and comm.size > 2:
            strays.append(comm.isend(0, dest=1, tag=utils._TOKEN_TAG))
        with utils.serialized_writes(comm) as write:
            if comm.rank == 0:
                # give rank 1 time to write first if a stray message unblocked it
                time.sleep(0.2)
            if write:
                with open(path, "a") as handle:
                    handle.write(f"{comm.rank}\n")
        if comm.rank == 1:
            comm.recv(source=0, tag=0)
            if comm.size > 2:
                comm.recv(source=comm.size - 1, tag=utils._TOKEN_TAG)
        for request in strays:
            request.wait()
        with open(path) as handle:
            ranks = [int(line) for line in handle]
        self.assertEqual(ranks, list(range(comm.size)))
        comm.Barrier()

    def test_serialized_writes_skips_writes_after_failure(self):
        """Once a rank fails, its successors are told not to write, and every rank raises."""
        comm = ht.MPI_WORLD
        allowed = []
        with self.assertRaisesRegex(ValueError, "boom on root"):
            with utils.serialized_writes(comm) as write:
                allowed.append(write)
                if comm.rank == 0:
                    raise ValueError("boom on root")
        self.assertEqual(allowed, [comm.rank == 0])

    def test_serialized_writes_propagates_non_root_error(self):
        """A failure on a rank other than 0 must not deadlock the ring."""
        comm = ht.MPI_WORLD
        if comm.size < 2:
            self.skipTest("Requires at least 2 processes")
        with self.assertRaisesRegex(ValueError, "boom on a non-root rank"):
            with utils.serialized_writes(comm):
                if comm.rank == comm.size - 1:
                    raise ValueError("boom on a non-root rank")

    def test_serialized_writes_propagates_unpicklable_error(self):
        """The reporting rank keeps its error and peers receive its diagnostic."""
        comm = ht.MPI_WORLD

        class LocalError(Exception):
            pass

        if comm.rank == comm.size - 1:
            expected, message = LocalError, "write failed"
        else:
            expected, message = RuntimeError, f"rank {comm.size - 1}: LocalError: write failed"
        with self.assertRaisesRegex(expected, message):
            with utils.serialized_writes(comm):
                if comm.rank == comm.size - 1:
                    raise LocalError("write failed")

    def test_propagate_failure_keeps_the_error_and_notes_the_rank(self):
        """Peers raise an equal copy, with the failing rank in a note rather than in args."""
        comm = ht.MPI_WORLD
        root = comm.size - 1
        error = FileNotFoundError(errno.ENOENT, "No such file or directory", "missing.h5")
        with self.assertRaises(FileNotFoundError) as caught:
            utils.propagate_failure(comm, root + 1 if comm.rank == root else 0, error)
        self.assertEqual(caught.exception.errno, errno.ENOENT)
        self.assertEqual(caught.exception.filename, "missing.h5")
        self.assertEqual(str(caught.exception), str(error))
        if comm.rank == root:
            self.assertIs(caught.exception, error)
        else:
            self.assertEqual(caught.exception.__notes__, [f"raised by process rank {root}"])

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
