"""Tests for reading and writing CSV files."""

import contextlib
import fnmatch
import itertools
import os
import random
import shutil
import tempfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable
from unittest.mock import patch

import numpy as np
import torch

import heat as ht

from heat.testing.basic_test import TestCase

from ._base import IOTestCase


class TestCSV(IOTestCase):
    """Tests for reading and writing CSV files."""

    def test_load_csv(self):
        csv_file_length = 150
        csv_file_cols = 4
        first_value = torch.tensor(
            [5.1, 3.5, 1.4, 0.2], dtype=torch.float32, device=self.device.torch_device
        )
        tenth_value = torch.tensor(
            [4.9, 3.1, 1.5, 0.1], dtype=torch.float32, device=self.device.torch_device
        )

        a = ht.load_csv(self.CSV_PATH, sep=";")
        self.assertEqual(len(a), csv_file_length)
        self.assertEqual(a.shape, (csv_file_length, csv_file_cols))
        self.assertTrue(torch.equal(a.larray[0], first_value))
        self.assertTrue(torch.equal(a.larray[9], tenth_value))

        a = ht.load_csv(self.CSV_PATH, sep=";", split=0)
        rank = a.comm.Get_rank()
        expected_gshape = (csv_file_length, csv_file_cols)
        self.assertEqual(a.gshape, expected_gshape)

        counts, _, _ = a.comm.counts_displs_shape(expected_gshape, 0)
        expected_lshape = (counts[rank], csv_file_cols)
        self.assertEqual(a.lshape, expected_lshape)

        if rank == 0:
            self.assertTrue(torch.equal(a.larray[0], first_value))

        a = ht.load_csv(self.CSV_PATH, sep=";", header_lines=9, dtype=ht.float32, split=0)
        expected_gshape = (csv_file_length - 9, csv_file_cols)
        counts, _, _ = a.comm.counts_displs_shape(expected_gshape, 0)
        expected_lshape = (counts[rank], csv_file_cols)

        self.assertEqual(a.gshape, expected_gshape)
        self.assertEqual(a.lshape, expected_lshape)
        self.assertEqual(a.dtype, ht.float32)
        if rank == 0:
            self.assertTrue(torch.equal(a.larray[0], tenth_value))

        a = ht.load_csv(self.CSV_PATH, sep=";", split=1)
        self.assertEqual(a.shape, (csv_file_length, csv_file_cols))
        self.assertEqual(a.lshape[0], csv_file_length)

        a = ht.load_csv(self.CSV_PATH, sep=";", split=0)
        b = ht.load(self.CSV_PATH, sep=";", split=0)
        self.assertTrue(ht.equal(a, b))

        # Test for csv where header is longer then the first process`s share of lines
        a = ht.load_csv(self.CSV_PATH, sep=";", header_lines=100, split=0)
        self.assertEqual(a.shape, (50, 4))

        with self.assertRaises(TypeError):
            ht.load_csv(12314)
        with self.assertRaises(TypeError):
            ht.load_csv(self.CSV_PATH, sep=11)
        with self.assertRaises(TypeError):
            ht.load_csv(self.CSV_PATH, header_lines="3", sep=";", split=0)

    def test_load_csv_rejects_invalid_split(self):
        """Only ``None``, 0 and 1 are valid split axes for CSV files."""
        with self.assertRaisesRegex(ValueError, "split must be in"):
            ht.load_csv(self.CSV_PATH, sep=";", split=2)

    def test_load_csv_rejects_negative_header_lines(self):
        """A negative number of header lines is an error for every split."""
        for split in (None, 0, 1):
            with self.subTest(split=split):
                with self.assertRaisesRegex(ValueError, "header_lines must not be negative"):
                    ht.load_csv(self.CSV_PATH, sep=";", header_lines=-1, split=split)

    def test_load_csv_split_1_skips_header_lines(self):
        """Column-wise loading starts after the header lines."""
        expected = self.IRIS[9:].cpu().numpy()
        loaded = ht.load_csv(self.CSV_PATH, sep=";", header_lines=9, split=1)
        _, lshape, _ = ht.MPI_WORLD.chunk(expected.shape, 1)
        self.assertEqual(loaded.split, 1)
        self.assertEqual(loaded.lshape, lshape)
        np.testing.assert_array_equal(loaded.numpy(), expected)

    def test_load_csv_line_terminators_on_single_process(self):
        """The byte-range reader of ``split=0`` handles ``\\r\\n`` and bare ``\\r`` endings."""
        folder, tmpdir = self.get_tmpdir()
        expected = np.arange(12, dtype=np.float32).reshape((4, 3)) - 5.5
        lines = ["# header", *(",".join(str(value) for value in row) for row in expected)]
        for name, ending in (("crlf", "\r\n"), ("cr", "\r")):
            with self.subTest(ending=name):
                path = os.path.join(folder, f"{name}_{ht.MPI_WORLD.rank}.csv")
                with open(path, "w", newline="") as handle:
                    handle.write(ending.join(lines) + ending)
                loaded = ht.load_csv(path, header_lines=1, split=0, comm=ht.MPI_SELF)
                self.assertEqual(loaded.split, 0)
                self.assertEqual(loaded.lshape, expected.shape)
                np.testing.assert_array_equal(loaded.numpy(), expected)
        ht.MPI_WORLD.Barrier()

    def test_load_csv_matches_loadtxt(self):
        """Every split agrees with ``np.loadtxt`` for any line ending and file length.

        Covers ``\\r\\n`` on several processes (#2756), files with fewer lines than
        processes (#2755), header lines spanning several byte ranges, and empty lines.
        """
        folder, tmpdir = self.get_tmpdir()
        comm = ht.MPI_WORLD
        endings = {"lf": ("\n",), "crlf": ("\r\n",), "cr": ("\r",), "mixed": ("\r\n", "\n", "\r")}
        cases = itertools.product(endings, (1, 2, 3, 8), (0, 2), (False, True))
        for name, n_rows, header_lines, blank in cases:
            expected = np.arange(3 * n_rows, dtype=np.float32).reshape((n_rows, 3)) / 4 - 1
            lines = [f"header line {i}, " * 4 for i in range(header_lines)]
            for row in expected:
                lines.append(",".join(str(value) for value in row))
                if blank:
                    lines.append("")
            ends = endings[name]
            path = os.path.join(folder, f"{name}_{n_rows}_{header_lines}_{blank}.csv")
            if comm.rank == 0:
                with open(path, "w", newline="") as handle:
                    handle.write("".join(line + ends[i % len(ends)] for i, line in enumerate(lines)))
            comm.Barrier()
            reference = np.loadtxt(path, delimiter=",", skiprows=header_lines, ndmin=2)

            for split in (None, 0, 1):
                with self.subTest(ending=name, rows=n_rows, header=header_lines, blank=blank, split=split):
                    loaded = ht.load_csv(path, header_lines=header_lines, split=split)
                    _, lshape, _ = comm.chunk(reference.shape, split)
                    self.assertEqual(loaded.split, split)
                    self.assertEqual(loaded.shape, reference.shape)
                    self.assertEqual(loaded.lshape, lshape)
                    np.testing.assert_array_equal(loaded.numpy(), reference.astype(np.float32))
        comm.Barrier()

    def test_load_csv_encoding(self):
        """Every split decodes with ``encoding``, here a latin-1 header and separator."""
        folder, tmpdir = self.get_tmpdir()
        comm = ht.MPI_WORLD
        path = os.path.join(folder, "latin1.csv")
        expected = np.arange(4 * comm.size + 2, dtype=np.float32).reshape((-1, 2))
        if comm.rank == 0:
            with open(path, "w", encoding="latin-1", newline="") as handle:
                handle.write("größe§breite\r\n")
                handle.writelines(f"{a}§{b}\r\n" for a, b in expected)
        comm.Barrier()
        reference = np.loadtxt(path, delimiter="§", skiprows=1, encoding="latin-1", ndmin=2)
        np.testing.assert_array_equal(reference, expected)
        for split in (None, 0, 1):
            with self.subTest(split=split):
                loaded = ht.load_csv(path, header_lines=1, sep="§", encoding="latin-1", split=split)
                _, lshape, _ = comm.chunk(expected.shape, split)
                self.assertEqual(loaded.split, split)
                self.assertEqual(loaded.lshape, lshape)
                np.testing.assert_array_equal(loaded.numpy(), expected)
                with self.assertRaises(ValueError):
                    ht.load_csv(path, header_lines=1, sep="§", split=split)
        comm.Barrier()

    def test_load_csv_skips_undecodable_header_for_every_split(self):
        """Header lines are skipped without being decoded strictly, whatever the split."""
        folder, tmpdir = self.get_tmpdir()
        comm = ht.MPI_WORLD
        path = os.path.join(folder, "latin1_header.csv")
        expected = np.arange(4 * comm.size + 2, dtype=np.float32).reshape((-1, 2))
        if comm.rank == 0:
            with open(path, "wb") as handle:
                handle.write("größe,breite\n".encode("latin-1"))
                handle.writelines(f"{a},{b}\n".encode() for a, b in expected)
        comm.Barrier()
        for split in (None, 0, 1):
            with self.subTest(split=split):
                loaded = ht.load_csv(path, header_lines=1, split=split)
                _, lshape, _ = comm.chunk(expected.shape, split)
                self.assertEqual(loaded.split, split)
                self.assertEqual(loaded.lshape, lshape)
                np.testing.assert_array_equal(loaded.numpy(), expected)
                # an undecodable byte in the data is not a number, for every split
                with self.assertRaisesRegex(ValueError, "could not convert"):
                    ht.load_csv(path, header_lines=0, split=split)
        comm.Barrier()

    def test_load_csv_batches_parse_the_same_values(self):
        """Parsing in small batches gives the same array as parsing all lines at once."""
        folder, tmpdir = self.get_tmpdir()
        comm = ht.MPI_WORLD
        path = os.path.join(folder, "batches.csv")
        expected = np.arange(11 * comm.size * 3, dtype=np.float32).reshape((-1, 3))
        if comm.rank == 0:
            np.savetxt(path, expected, delimiter=",", fmt="%g")
        comm.Barrier()
        with patch.object(ht.core.io.csv, "_BATCH_ROWS", 2):
            for split in (None, 0, 1):
                with self.subTest(split=split):
                    loaded = ht.load_csv(path, split=split)
                    _, lshape, _ = comm.chunk(expected.shape, split)
                    self.assertEqual(loaded.split, split)
                    self.assertEqual(loaded.lshape, lshape)
                    np.testing.assert_array_equal(loaded.numpy(), expected)
        comm.Barrier()

    def test_save_csv_batches_write_the_same_bytes(self):
        """Writing in small batches gives the same file as writing all rows at once."""
        folder, tmpdir = self.get_tmpdir()
        comm = ht.MPI_WORLD
        rng = np.random.default_rng(3)
        cases = {
            "negative": rng.uniform(-5, 5, (7 * comm.size + 3, 3)).astype(np.float32),
            "integer": rng.integers(-1000, 1000, (5 * comm.size + 1, 4)),
            "narrow": rng.uniform(-0.05, 0.05, (6 * comm.size + 1, 2)).astype(
                np.float32 if self.is_mps else np.float64
            ),
        }
        for name, values in cases.items():
            for split in (None, 0, 1):
                with self.subTest(case=name, split=split):
                    data = ht.array(values, split=split)
                    whole = os.path.join(folder, f"{name}_{split}_whole.csv")
                    batched = os.path.join(folder, f"{name}_{split}_batched.csv")
                    ht.save_csv(data, whole, header_lines=["# header"])
                    with patch.object(ht.core.io.csv, "_BATCH_ROWS", 2):
                        ht.save_csv(data, batched, header_lines=["# header"])
                    with open(whole, "rb") as one, open(batched, "rb") as other:
                        self.assertEqual(one.read(), other.read())
        comm.Barrier()

    def test_save_csv_rows_have_a_fixed_width(self):
        """Values below 0.1, all zeros or no decimals still give rows of one width.

        Values below 0.1 used to be counted without their leading 0, so that rows overlapped.
        """
        folder, tmpdir = self.get_tmpdir()
        comm = ht.MPI_WORLD
        rng = np.random.default_rng(4)
        shape = (5 * comm.size + 2, 3)
        cases = [
            (name, dtype, values, decimals)
            for dtype in ((np.float32,) if self.is_mps else (np.float32, np.float64))
            for name, values, decimals in (
                ("positive", rng.uniform(0, 0.1, shape), -1),
                ("negative", rng.uniform(-0.1, 0, shape), -1),
                ("mixed", rng.uniform(-0.1, 0.1, shape), -1),
                ("no_decimals", rng.uniform(-50, 50, shape), 0),
            )
        ] + [("zeros", np.int64, np.zeros(shape), -1)]
        for name, dtype, values, decimals in cases:
            values = values.astype(dtype)
            places = {np.float32: 7, np.float64: 15, np.int64: 0}[dtype] if decimals < 0 else 0
            for split in (None, 0, 1):
                with self.subTest(case=name, dtype=dtype.__name__, split=split):
                    path = os.path.join(folder, f"{name}_{dtype.__name__}_{split}.csv")
                    ht.save_csv(ht.array(values, split=split), path, decimals=decimals)
                    with open(path) as handle:
                        widths = {len(line) for line in handle}
                    self.assertEqual(len(widths), 1, widths)
                    np.testing.assert_allclose(
                        np.loadtxt(path, delimiter=",", ndmin=2), values, rtol=0, atol=10**-places
                    )
                    loaded = ht.load_csv(path, split=split, dtype=ht.float32 if self.is_mps else ht.float64)
                    _, lshape, _ = comm.chunk(shape, split)
                    self.assertEqual(loaded.split, split)
                    self.assertEqual(loaded.lshape, lshape)
                    np.testing.assert_allclose(loaded.numpy(), values, rtol=0, atol=10**-places)
        comm.Barrier()

    def test_save_csv_negative_zero_and_nonfinite(self):
        """Reserve space for signed zero and nonfinite fields at zero precision."""
        folder, tmpdir = self.get_tmpdir()
        path = os.path.join(folder, "special.csv")
        values = np.array([[-0.0, 0.0], [np.nan, -np.inf]], dtype=np.float32)
        for expected in (values[:1].repeat(2, axis=0), values):
            for split in (None, 0, 1):
                ht.save_csv(ht.array(expected, split=split), path, decimals=0)
                with open(path) as handle:
                    widths = [len(line) for line in handle]
                self.assertEqual(len(widths), 2)
                self.assertEqual(widths[0], widths[1])
                loaded = np.loadtxt(path, delimiter=",")
                np.testing.assert_array_equal(loaded, expected)
                self.assertTrue(np.signbit(loaded[0, 0]))
                ht.MPI_WORLD.Barrier()

    def test_load_csv_parse_error_raises_on_every_rank(self):
        """A value that cannot be parsed on one process raises on all of them, for any split."""
        folder, tmpdir = self.get_tmpdir()
        comm = ht.MPI_WORLD
        path = os.path.join(folder, "broken.csv")
        if comm.rank == 0:
            with open(path, "w") as handle:
                handle.write("1,2,3,4,5\n" * 4 * comm.size + "1,2,3,4,x\n")
        comm.Barrier()
        for split in (None, 0, 1):
            with self.subTest(split=split):
                with self.assertRaisesRegex(ValueError, "could not convert"):
                    ht.load_csv(path, split=split)
        comm.Barrier()

    def test_load_csv_read_error_on_one_rank_raises_on_every_rank(self):
        """A file that only the last process cannot read raises on all of them, without a hang."""
        comm = ht.MPI_WORLD
        failing = comm.rank == comm.size - 1
        for target, split in (("builtins.open", None), ("builtins.open", 0), ("builtins.open", 1), ("os.stat", 0)):
            with self.subTest(target=target, split=split):
                with (
                    patch(target, side_effect=OSError("cannot read")) if failing else contextlib.nullcontext()
                ):
                    with self.assertRaisesRegex(OSError, "cannot read"):
                        ht.load_csv(self.CSV_PATH, sep=";", split=split)
        comm.Barrier()

    def test_load_csv_ragged_lines_are_rejected(self):
        """Lines with differing numbers of values raise on every process, for any split."""
        folder, tmpdir = self.get_tmpdir()
        comm = ht.MPI_WORLD
        path = os.path.join(folder, "ragged.csv")
        if comm.rank == 0:
            with open(path, "w") as handle:
                handle.write("1,2,3,4,5\n" * 2 + "1,2,3,4,5,6\n")
        comm.Barrier()
        for split in (None, 0, 1):
            with self.subTest(split=split):
                # on several processes, split=0 finds the mismatch when assembling the shards
                with self.assertRaisesRegex(ValueError, "values|inconsistent shapes"):
                    ht.load_csv(path, split=split)
        comm.Barrier()

    def test_load_csv_split_0_without_final_line_break(self):
        """The last line is read up to the end of the file."""
        folder, tmpdir = self.get_tmpdir()
        comm = ht.MPI_WORLD
        path = os.path.join(folder, "unterminated.csv")
        if comm.rank == 0:
            with open(path, "w", newline="") as handle:
                handle.write("1,2\r\n3,4\r\n5,6")
        comm.Barrier()
        loaded = ht.load_csv(path, split=0)
        expected = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
        _, lshape, _ = comm.chunk(expected.shape, 0)
        self.assertEqual(loaded.split, 0)
        self.assertEqual(loaded.lshape, lshape)
        np.testing.assert_array_equal(loaded.numpy(), expected)
        comm.Barrier()

    def test_save_csv_comm_keeps_its_position(self):
        """``comm`` stays between ``encoding`` and ``truncate`` in the positional order."""
        folder, tmpdir = self.get_tmpdir()
        path = os.path.join(folder, "positional.csv")
        ht.save_csv(ht.arange(20, split=0), path)
        ht.save_csv(ht.arange(3, split=0), path, None, ",", -1, "utf-8", None)
        with open(path) as handle:
            self.assertEqual(handle.read(), "0\n1\n2\n")

        path = os.path.join(folder, "keyword.csv")
        ht.save(ht.arange(3, split=0), path, comm=None)
        loaded = ht.load(path)
        self.assertIsNone(loaded.split)
        self.assertEqual(loaded.lshape, (3, 1))
        np.testing.assert_array_equal(loaded.numpy(), [[0], [1], [2]])
        ht.MPI_WORLD.Barrier()

    def test_save_csv_header_lines_with_newline(self):
        """Header lines that already end in a newline are not given a second one."""
        folder, tmpdir = self.get_tmpdir()
        path = os.path.join(folder, "header.csv")
        ht.save_csv(ht.arange(3, split=0), path, header_lines=["a\n", "b"])
        with open(path) as handle:
            self.assertEqual(handle.read(), "a\nb\n0\n1\n2\n")
        ht.MPI_WORLD.Barrier()

    def test_save_csv_float_decimals(self):
        """Floats get 7 or 15 decimals by default, or the number requested."""
        folder, tmpdir = self.get_tmpdir()
        values = np.array([[1.5, -2.25], [0.75, 3.0]])
        cases = [(ht.float32, -1, 7), (ht.float32, 2, 2)]
        if not self.is_mps:
            cases.append((ht.float64, -1, 15))
        for dtype, decimals, digits in cases:
            with self.subTest(dtype=dtype, decimals=decimals):
                path = os.path.join(folder, f"{dtype.__name__}_{decimals}.csv")
                ht.save_csv(ht.array(values, dtype=dtype, split=0), path, decimals=decimals)
                with open(path) as handle:
                    fields = [field.strip() for line in handle for field in line.split(",")]
                self.assertEqual([len(field.split(".")[1]) for field in fields], [digits] * 4)
                np.testing.assert_array_equal([float(field) for field in fields], values.ravel())
        ht.MPI_WORLD.Barrier()

    def test_save_csv_local_format_error_raises_on_every_rank(self):
        """A formatting failure on the last process raises on all of them, without a hang."""
        folder, tmpdir = self.get_tmpdir()
        comm = ht.MPI_WORLD
        path = os.path.join(folder, "failing.csv")
        data = ht.arange(4 * comm.size, split=0)
        # cached now, so that the patch below can only hit the formatting of the rows
        data.counts_displs()
        failing = comm.rank == comm.size - 1
        with (
            patch.object(torch.Tensor, "tolist", side_effect=RuntimeError("format failed"))
            if failing
            else contextlib.nullcontext()
        ):
            with self.assertRaisesRegex(RuntimeError, "format failed"):
                ht.save_csv(data, path)
        comm.Barrier()

    def test_save_csv_exception(self):
        """Invalid argument types and split axes are rejected before writing."""
        data = ht.arange(4)
        with self.assertRaises(TypeError):
            ht.save_csv(data, 1)
        with self.assertRaises(TypeError):
            ht.save_csv(data, self.CSV_OUT_PATH, sep=1)
        with self.assertRaises(TypeError):
            ht.save_csv(data, self.CSV_OUT_PATH, header_lines=1)
        with self.assertRaisesRegex(ValueError, "split must be in"):
            ht.save_csv(ht.zeros((2, 2, 2), split=2), self.CSV_OUT_PATH)

    @unittest.skipIf(
        len(TestCase.get_hostnames()) > 1 and not os.environ.get("TMPDIR"),
        "Requires the environment variable 'TMPDIR' to point to a globally accessible path. Otherwise the test will be skiped on multi-node setups.",
    )

    def test_save_csv(self):
        # Test for different random types
        # include float64 only if device is not MPS
        data = None
        if self.is_mps:
            rnd_types = [
                (ht.random.randint, ht.types.int32),
                (ht.random.randint, ht.types.int64),
                (ht.random.rand, ht.types.float32),
            ]
        else:
            rnd_types = [
                (ht.random.randint, ht.types.int32),
                (ht.random.randint, ht.types.int64),
                (ht.random.rand, ht.types.float32),
                (ht.random.rand, ht.types.float64),
            ]
        for rnd_type in rnd_types:
            for separator in [",", ";", "|"]:
                for split in [None, 0, 1]:
                    for headers in [None, ["# This", "# is a", "# test."]]:
                        for shape in [(1, 1), (10, 10), (20, 1), (1, 20), (25, 4), (4, 25)]:
                            if rnd_type[0] == ht.random.randint:
                                data: ht.DNDarray = rnd_type[0](
                                    -1000, 1000, size=shape, dtype=rnd_type[1], split=split
                                )
                            else:
                                data: ht.DNDarray = rnd_type[0](
                                    shape[0],
                                    shape[1],
                                    split=split,
                                    dtype=rnd_type[1],
                                )

                            if data.comm.rank == 0:
                                tmpfile = tempfile.NamedTemporaryFile(
                                    prefix="test_io_", suffix=".csv", delete=False
                                )
                                tmpfile.close()
                                filename = tmpfile.name
                            else:
                                filename = None
                            filename = data.comm.handle.bcast(filename, root=0)

                            data.save(
                                filename,
                                header_lines=headers,
                                sep=separator,
                            )
                            comparison = ht.load_csv(
                                filename,
                                # split=split,
                                header_lines=0 if headers is None else len(headers),
                                sep=separator,
                            ).reshape(shape)
                            resid = data - comparison
                            self.assertTrue(
                                ht.max(resid).item() < 0.00001 and ht.min(resid).item() > -0.00001
                            )
                            data.comm.handle.Barrier()
                            if data.comm.rank == 0:
                                os.unlink(filename)

        # Test vector
        data = ht.random.randint(0, 100, size=(150,))
        if data.comm.rank == 0:
            tmpfile = tempfile.NamedTemporaryFile(prefix="test_io_", suffix=".csv", delete=False)
            tmpfile.close()
            filename = tmpfile.name
        else:
            filename = None
        filename = data.comm.handle.bcast(filename, root=0)
        data.save(filename)
        comparison = ht.load(filename).reshape((150,))
        self.assertTrue((data == comparison).all())
        data.comm.handle.Barrier()
        if data.comm.rank == 0:
            os.unlink(filename)

        # Test 0 matrix
        data = ht.zeros((10, 10))
        if data.comm.rank == 0:
            tmpfile = tempfile.NamedTemporaryFile(prefix="test_io_", suffix=".csv", delete=False)
            tmpfile.close()
            filename = tmpfile.name
        else:
            filename = None
        filename = data.comm.handle.bcast(filename, root=0)
        data.save(filename)
        comparison = ht.load(filename)
        self.assertTrue((data == comparison).all())
        data.comm.handle.Barrier()
        if data.comm.rank == 0:
            os.unlink(filename)

        # Test negative float values
        data = ht.random.rand(100, 100)
        data = data - 500
        if data.comm.rank == 0:
            tmpfile = tempfile.NamedTemporaryFile(prefix="test_io_", suffix=".csv", delete=False)
            tmpfile.close()
            filename = tmpfile.name
        else:
            filename = None
        filename = data.comm.handle.bcast(filename, root=0)
        data.save(filename)
        comparison = ht.load(filename)
        self.assertTrue((data == comparison).all())
        data.comm.handle.Barrier()
        if data.comm.rank == 0:
            os.unlink(filename)
