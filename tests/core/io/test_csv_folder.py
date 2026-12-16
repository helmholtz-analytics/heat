"""Tests for loading a folder of CSV files via pandas."""

import fnmatch
import os
import random
import shutil
import tempfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable

import numpy as np
import torch

import heat as ht
from heat.core.io.utils import split_file_indices

from ._base import IOTestCase


@unittest.skipUnless(ht.io.supports("pandas"), "Requires pandas")
class TestCSVFolder(IOTestCase):
    """Tests for loading a folder of CSV files via pandas."""

    def test_load_multiple_csv(self):

        import pandas as pd

        csv_path, tmpdir = self.get_tmpdir()
        comm = ht.MPI_WORLD
        # every rank generates the same files, so that each can check the result
        rng = np.random.default_rng(42)
        arrays = [rng.integers(100, size=(5, 3)) for _ in range(comm.size * 5 + 1)]
        if comm.rank == 0:
            for i, x in enumerate(arrays):
                pd.DataFrame(x, columns=["A", "B", "C"]).to_csv(
                    os.path.join(csv_path, f"csv_test_{i:06d}.csv"), index=False
                )
        comm.Barrier()

        def delete_first_col(dataf):
            dataf.drop(dataf.columns[0], axis=1, inplace=True)
            return dataf

        load_array = ht.load_csv_from_folder(csv_path, dtype=ht.int32, split=0)
        load_func_array = ht.load_csv_from_folder(
            csv_path, dtype=ht.int32, split=0, func=delete_first_col
        )
        load_array_float = ht.load_csv_from_folder(csv_path, dtype=ht.float32, split=0)

        idx, count = split_file_indices(len(arrays), comm.rank, comm.size)
        expected = np.concatenate(arrays)
        cases = (
            (load_array, ht.int32, expected),
            (load_func_array, ht.int32, expected[:, 1:]),
            (load_array_float, ht.float32, expected),
        )
        for loaded, dtype, values in cases:
            self.assertIsInstance(loaded, ht.DNDarray)
            self.assertEqual(loaded.dtype, dtype)
            self.assertEqual(loaded.split, 0)
            self.assertEqual(loaded.lshape, (5 * count, values.shape[1]))
            np.testing.assert_array_equal(loaded.numpy(), values)
        comm.Barrier()

    def test_load_multiple_csv_exception(self):

        import pandas as pd

        with self.assertRaises(TypeError):
            ht.load_csv_from_folder(path=1, split=0)
        with self.assertRaises(TypeError):
            ht.load_csv_from_folder("heat/datasets", split="ABC")
        with self.assertRaises(TypeError):
            ht.load_csv_from_folder(path="heat/datasets", func=1)
        with self.assertRaises(ValueError):
            ht.load_csv_from_folder(path="heat", dtype=ht.int64, split=0)
        if ht.MPI_WORLD.size > 1:
            path, tmpdir = self.get_tmpdir()
            if ht.MPI_WORLD.rank == 0:
                df = pd.DataFrame({"A": [0, 0, 0]})  # noqa F821
                df.to_csv(
                    (os.path.join(os.getcwd(), path, "fail.csv")),
                    index=False,
                )
            ht.MPI_WORLD.Barrier()

            with self.assertRaises(RuntimeError):
                ht.load_csv_from_folder(path, dtype=ht.int64, split=0)
            ht.MPI_WORLD.Barrier()

    def test_load_csv_from_folder_split_none(self):
        """``split=None`` flattens in file order on one process and is rejected on several."""
        import pandas as pd

        folder, tmpdir = self.get_tmpdir()
        path = os.path.join(folder, str(ht.MPI_WORLD.rank))
        os.mkdir(path)
        arrays = [np.arange(4).reshape((2, 2)) + 10 * i for i in range(3)]
        for i in (2, 0, 1):
            pd.DataFrame(arrays[i], columns=["A", "B"]).to_csv(
                os.path.join(path, f"{i}.csv"), index=False
            )
        loaded = ht.load_csv_from_folder(path, split=None, comm=ht.MPI_SELF)
        self.assertIsNone(loaded.split)
        self.assertEqual(loaded.lshape, (12,))
        np.testing.assert_array_equal(loaded.numpy(), np.concatenate(arrays, None))
        if ht.MPI_WORLD.size > 1:
            with self.assertRaisesRegex(ValueError, "split=None"):
                ht.load_csv_from_folder(path, split=None)
        ht.MPI_WORLD.Barrier()

    def test_load_csv_from_folder_bad_shard(self):
        """An unreadable file stops every rank before array assembly."""
        import pandas as pd

        path, tmpdir = self.get_tmpdir()
        comm = ht.MPI_WORLD
        if comm.rank == 0:
            for i in range(comm.size):
                pd.DataFrame({"A": [i]}).to_csv(os.path.join(path, f"{i:06d}.csv"), index=False)
            open(os.path.join(path, f"{comm.size - 1:06d}.csv"), "w").close()
        comm.Barrier()

        with self.assertRaises(pd.errors.EmptyDataError):
            ht.load_csv_from_folder(path, split=0)
        comm.Barrier()
