import numpy as np
import torch

import heat as ht

from pathlib import Path
from heat.testing.basic_test import TestCase


class TestDNDarray(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        N = ht.MPI_WORLD.size
        cls.reference_tensor = ht.zeros((N, N + 1, 2 * N))

        # for n in range(N):
        #     for m in range(N + 1):
        #         cls.reference_tensor[n, m, :] = ht.arange(0, 2 * N) + m * 10 + n * 100

    def test_and(self):
        int16_tensor = ht.array([[1, 1], [2, 2]], dtype=ht.int16)
        int16_vector = ht.array([[3, 4]], dtype=ht.int16)

        self.assertTrue(
            ht.equal(int16_tensor & int16_vector, ht.bitwise_and(int16_tensor, int16_vector))
        )

    def test_gethalo_split1(self):
        """Test get_halo with data split along axis 1."""
        for dtype in [np.int32, np.int64, np.float32, np.float64]:
            with self.subTest(dtype=dtype):
                rows, cols = 4, 6 * max(ht.MPI_WORLD.size, 2)
                data_np = np.arange(rows * cols).reshape((rows, cols)).astype(dtype)
                data = ht.array(data_np, split=1)

                if not data.is_distributed():
                    self.skipTest("Need data to be distributed")

                halo_size = min(2, data.lshape[1])
                data.get_halo(halo_size)

                rank = data.comm.rank
                displacements = data.counts_displs()[1]

                # Compute expected halos from the full numpy array
                if rank != 0:
                    prev_start = displacements[rank] - halo_size
                    expected_prev = torch.tensor(
                        data_np[:, prev_start : displacements[rank]], device=data.device.torch_device
                    )
                    self.assertTrue(torch.all(data.halo_prev == expected_prev))
                else:
                    self.assertIsNone(data.halo_prev)

                if rank != data.comm.size - 1:
                    next_end = displacements[rank + 1] + halo_size
                    expected_next = torch.tensor(
                        data_np[:, displacements[rank + 1] : next_end], device=data.device.torch_device
                    )
                    self.assertTrue(torch.all(data.halo_next == expected_next))
                else:
                    self.assertIsNone(data.halo_next)

                # Verify array_with_halos shape
                expected_cols = data.lshape[1]
                if data.halo_prev is not None:
                    expected_cols += halo_size
                if data.halo_next is not None:
                    expected_cols += halo_size
                self.assertEqual(data.array_with_halos.shape, (rows, expected_cols))

    def test_gethalo_split0(self):
        """Test get_halo with data split along axis 0."""
        for dtype in [np.int32, np.int64, np.float32, np.float64]:
            with self.subTest(dtype=dtype):
                rows, cols = 6 * max(ht.MPI_WORLD.size, 2), 4
                data_np = np.arange(rows * cols).reshape((rows, cols)).astype(dtype)
                data = ht.array(data_np, split=0)

                if not data.is_distributed():
                    self.skipTest("Need data to be distributed")

                halo_size = min(2, data.lshape[0])

                data.get_halo(halo_size)
                rank = data.comm.rank
                displacements = data.counts_displs()[1]

                if rank != 0:
                    prev_start = displacements[rank] - halo_size
                    expected_prev = torch.tensor(
                        data_np[prev_start : displacements[rank], :], device=data.device.torch_device
                    )
                    self.assertTrue(torch.all(data.halo_prev == expected_prev))
                else:
                    self.assertIsNone(data.halo_prev)

                if rank != data.comm.size - 1:
                    next_end = displacements[rank + 1] + halo_size
                    expected_next = torch.tensor(
                        data_np[displacements[rank + 1] : next_end, :], device=data.device.torch_device
                    )
                    self.assertTrue(torch.all(data.halo_next == expected_next))
                else:
                    self.assertIsNone(data.halo_next)

                expected_rows = data.lshape[0]
                if data.halo_prev is not None:
                    expected_rows += halo_size
                if data.halo_next is not None:
                    expected_rows += halo_size
                self.assertEqual(data.array_with_halos.shape, (expected_rows, cols))


    def test_gethalo_no_data_on_process(self):
        """Test get_halo when some processes have no local data."""
        if ht.MPI_WORLD.size < 3:
            self.skipTest("Need at least 3 processes")

        data_np = np.arange(2 * 12).reshape(2, 12)
        data = ht.array(data_np, split=0)
        data.get_halo(1)

        data_with_halos = data.array_with_halos

        if data.comm.rank == 0:
            self.assertIsNone(data.halo_prev)
            self.assertIsNotNone(data.halo_next)
            self.assertEqual(data_with_halos.shape, (2, 12))
        if data.comm.rank == 1:
            self.assertIsNotNone(data.halo_prev)
            self.assertIsNone(data.halo_next)
            self.assertEqual(data_with_halos.shape, (2, 12))
        if data.comm.rank == 2:
            self.assertIsNone(data.halo_prev)
            self.assertIsNone(data.halo_next)
            self.assertEqual(data_with_halos.shape, (0, 12))

        # Also test with split=1 via reshape
        data = ht.array(data_np, split=0).reshape((12, 2), new_split=1)
        data.get_halo(1)

        data_with_halos = data.array_with_halos

        if data.comm.rank == 0:
            self.assertIsNone(data.halo_prev)
            self.assertIsNotNone(data.halo_next)
            self.assertEqual(data_with_halos.shape, (12, 2))
        if data.comm.rank == 1:
            self.assertIsNotNone(data.halo_prev)
            self.assertIsNone(data.halo_next)
            self.assertEqual(data_with_halos.shape, (12, 2))
        if data.comm.rank == 2:
            self.assertIsNone(data.halo_prev)
            self.assertIsNone(data.halo_next)
            self.assertEqual(data_with_halos.shape, (12, 0))

    def test_gethalo_imbalanced(self):
        """Test get_halo with imbalanced data distribution across processes."""
        if ht.MPI_WORLD.size < 3:
            self.skipTest("Need at least 3 processes")

        device = ht.get_device()
        rank = ht.MPI_WORLD.rank
        size = ht.MPI_WORLD.size

        # test for split=0
        t_data = torch.arange(
            5 * rank, dtype=torch.float64, device=device.torch_device
        ).reshape(rank, 5)
        if rank > 0:
            prev_data = torch.arange(
                5 * (rank - 1), dtype=torch.float64, device=device.torch_device
            ).reshape(rank - 1, 5)
        if rank < size - 1:
            next_data = torch.arange(
                5 * (rank + 1), dtype=torch.float64, device=device.torch_device
            ).reshape(rank + 1, 5)
        data = ht.array(t_data, is_split=0)
        data.get_halo(1)
        data_with_halos = data.array_with_halos
        if rank == 0:
            prev_halo = None
            next_halo = None
            new_split_size = 0
        elif rank == 1:
            prev_halo = None
            next_halo = next_data[0]
            new_split_size = data.larray.shape[0] + 1
        elif rank == size - 1:
            prev_halo = prev_data[-1]
            next_halo = None
            new_split_size = data.larray.shape[0] + 1
        else:
            prev_halo = prev_data[-1]
            next_halo = next_data[0]
            new_split_size = data.larray.shape[0] + 2
        self.assertEqual(data_with_halos.shape, (new_split_size, 5))
        self.assertTrue(data.halo_prev is prev_halo or (data.halo_prev == prev_halo).all())
        self.assertTrue(data.halo_next is next_halo or (data.halo_next == next_halo).all())

        # test for split=1
        t_data = torch.arange(
            5 * rank, dtype=torch.float64, device=device.torch_device
        ).reshape(5, -1)
        if rank > 0:
            prev_data = torch.arange(
                5 * (rank - 1), dtype=torch.float64, device=device.torch_device
            ).reshape(5, -1)
        if rank < size - 1:
            next_data = torch.arange(
                5 * (rank + 1), dtype=torch.float64, device=device.torch_device
            ).reshape(5, -1)
        data = ht.array(t_data, is_split=1)
        data.get_halo(1)
        data_with_halos = data.array_with_halos
        if rank == 0:
            prev_halo = None
            next_halo = None
            new_split_size = 0
        elif rank == 1:
            prev_halo = None
            next_halo = next_data[:, 0].unsqueeze_(1)
            new_split_size = data.larray.shape[1] + 1
        elif rank == size - 1:
            prev_halo = prev_data[:, -1].unsqueeze_(1)
            next_halo = None
            new_split_size = data.larray.shape[1] + 1
        else:
            prev_halo = prev_data[:, -1].unsqueeze_(1)
            next_halo = next_data[:, 0].unsqueeze_(1)
            new_split_size = data.larray.shape[1] + 2
        self.assertEqual(data_with_halos.shape, (5, new_split_size))
        self.assertTrue(data.halo_prev is prev_halo or (data.halo_prev == prev_halo).all())
        self.assertTrue(data.halo_next is next_halo or (data.halo_next == next_halo).all())

    def test_gethalo_errors(self):
        """Test that get_halo raises proper exceptions for invalid arguments."""
        data = ht.random.rand(4, 12, split=1)

        # exception on wrong argument type
        with self.assertRaises(TypeError):
            data.get_halo("wrong_type")
        # exception on negative halo size
        with self.assertRaises(ValueError):
            data.get_halo(-99)
        # exception for halo larger than local chunk size
        if data.is_distributed():
            with self.assertRaises(ValueError):
                data.get_halo(data.lshape[1] + 1)

    def test_gethalo_large_array(self):
        """Test get_halo with very large arrays and large halo sizes."""
        size = ht.MPI_WORLD.size
        if size < 2:
            self.skipTest("Need at least 2 processes for this test")


        # Large split=0 array
        rows, cols = 1000 * size, 500
        data_np = np.arange(rows * cols, dtype=np.int32).reshape(rows, cols)
        data = ht.array(data_np, split=0)

        halo_size = 50
        data.get_halo(halo_size)
        array_with_halos = data.array_with_halos

        rank = data.comm.rank
        lshape_map = data.lshape_map
        displacements = data.counts_displs()[1]

        if rank != 0:
            expected_prev = torch.tensor(
                data_np[displacements[rank] - halo_size : displacements[rank], :],
                device=data.device.torch_device,
            )
            self.assertTrue(torch.all(array_with_halos[:halo_size, :] == expected_prev))
        else:
            self.assertIsNone(data.halo_prev)

        if rank != data.comm.size - 1:
            expected_next = torch.tensor(
                data_np[displacements[rank + 1] : displacements[rank + 1] + halo_size, :],
                device=data.device.torch_device,
            )
            self.assertTrue(torch.all(array_with_halos[-halo_size:, :] == expected_next))
        else:
            self.assertIsNone(data.halo_next)

        expected_rows = data.lshape[0]
        if data.halo_prev is not None:
            expected_rows += halo_size
        if data.halo_next is not None:
            expected_rows += halo_size
        self.assertEqual(array_with_halos.shape, (expected_rows, cols))

        # Large split=1 array
        rows, cols = 500, 1000 * size
        data_np = np.arange(rows * cols, dtype=np.int32).reshape(rows, cols)
        data = ht.array(data_np, split=1)

        halo_size = 100
        data.get_halo(halo_size)
        array_with_halos = data.array_with_halos

        rank = data.comm.rank
        lshape_map = data.lshape_map
        displacements = data.counts_displs()[1]

        if rank != 0:
            expected_prev = torch.tensor(
                data_np[:, displacements[rank] - halo_size : displacements[rank]],
                device=data.device.torch_device,
            )
            self.assertTrue(torch.all(array_with_halos[:, :halo_size] == expected_prev))
        else:
            self.assertIsNone(data.halo_prev)

        if rank != data.comm.size - 1:
            expected_next = torch.tensor(
                data_np[:, displacements[rank + 1] : displacements[rank + 1] + halo_size],
                device=data.device.torch_device,
            )
            self.assertTrue(torch.all(array_with_halos[:, -halo_size:] == expected_next))
        else:
            self.assertIsNone(data.halo_next)

        expected_cols = data.lshape[1]
        if data.halo_prev is not None:
            expected_cols += halo_size
        if data.halo_next is not None:
            expected_cols += halo_size
        self.assertEqual(array_with_halos.shape, (rows, expected_cols))

    def test_array(self):
        # undistributed case
        x = ht.arange(6 * 7 * 8, dtype=ht.int32).reshape((6, 7, 8))
        x_np = np.arange(6 * 7 * 8, dtype=np.int32).reshape((6, 7, 8))

        self.assertTrue((x.__array__() == x_np).all())
        self.assertIsInstance(x.__array__(), np.ndarray)
        self.assertEqual(x.__array__().dtype, x_np.dtype)
        self.assertEqual(x.__array__().shape, x.gshape)

        # distributed case
        if self.is_mps:
            dtype = ht.float32
            np_dtype = np.float32
        else:
            dtype = ht.float64
            np_dtype = np.float64
        x = ht.arange(6 * 7 * 8, dtype=dtype, split=0).reshape((6, 7, 8))
        x_np = np.arange(6 * 7 * 8, dtype=np_dtype).reshape((6, 7, 8))

        self.assertTrue((x.__array__() == x.larray.cpu().numpy()).all())
        self.assertIsInstance(x.__array__(), np.ndarray)
        self.assertEqual(x.__array__().dtype, x_np.dtype)
        self.assertEqual(x.__array__().shape, x.lshape)

    def test_array_ufunc(self):
        arr = ht.array([1, 2, 3, 4])
        self.assertIsInstance(np.multiply(arr, 3), ht.DNDarray)
        self.assertIsInstance(np.add(arr, 3), ht.DNDarray)
        self.assertIsInstance(np.sin(arr), ht.DNDarray)

        with self.assertRaises(TypeError):
            np.multiply.reduce(arr)
        with self.assertRaises(TypeError):
            np.heaviside(arr, 5)

    def test_array_function(self):
        arr = ht.array([1, 2, 3, 4])
        self.assertIsInstance(np.concatenate([arr, arr]), ht.DNDarray)
        self.assertIsInstance(np.sum(arr, axis=0), ht.DNDarray)

        with self.assertRaises(TypeError):
            np.array_equiv(arr, arr)

    def test_larray(self):
        # undistributed case
        x = ht.arange(6 * 7 * 8).reshape((6, 7, 8))

        self.assertTrue((x.larray == x.larray).all())
        self.assertIsInstance(x.larray, torch.Tensor)
        self.assertEqual(x.larray.shape, x.lshape)

        x.larray = torch.randn(6, 7, 8)

        self.assertTrue((x.larray == x.larray).all())
        self.assertTrue(x.gshape, (6, 7, 8))
        self.assertIsInstance(x.larray, torch.Tensor)
        self.assertEqual(x.larray.shape, x.lshape)

        # Exceptions
        with self.assertRaises(ValueError):
            x.larray = torch.arange(42)
        with self.assertRaises(TypeError):
            x.larray = ht.array([1, 2, 3])
        with self.assertRaises(TypeError):
            x.larray = np.array([1, 2, 3])
        with self.assertRaises(TypeError):
            x.larray = [1, 2, 3]
        with self.assertRaises(TypeError):
            x.larray = "[1, 2, 3]"

        # distributed case
        x = ht.arange(6 * 7 * 8, split=0).reshape((6, 7, 8))

        self.assertTrue((x.larray == x.larray).all())
        self.assertIsInstance(x.larray, torch.Tensor)
        self.assertEqual(x.larray.shape, x.lshape)

        if x.comm.rank == 0:
            x.larray = torch.randn(4, 7, 8)

        self.assertTrue((x.larray == x.larray).all())
        # self.assertTrue(x.gshape, (42,))
        self.assertIsInstance(x.larray, torch.Tensor)
        self.assertEqual(x.larray.shape, x.lshape)
        self.assertEqual(x.split, 0)

        # Exceptions
        with self.assertRaises(ValueError):
            x.larray = torch.arange(42)
        with self.assertRaises(TypeError):
            x.larray = ht.array([1, 2, 3])
        with self.assertRaises(TypeError):
            x.larray = np.array([1, 2, 3])
        with self.assertRaises(TypeError):
            x.larray = [1, 2, 3]
        with self.assertRaises(TypeError):
            x.larray = "[1, 2, 3]"

    def test_astype(self):
        def array_type_check(array, dtype):
            self.assertIsInstance(array, ht.DNDarray)
            self.assertEqual(array.dtype, dtype)
            self.assertEqual(array.larray.dtype, dtype.torch_type())

        data = ht.float32([[1, 2, 3], [4, 5, 6]])

        # check starting invariant
        self.assertEqual(data.dtype, ht.float32)

        # check the copy case for uint8
        as_uint8 = data.astype(ht.uint8)
        array_type_check(as_uint8, ht.uint8)
        self.assertIsNot(as_uint8, data)

        # check the copy case for float64
        if not self.is_mps:
            as_float64 = data.astype(ht.float64, copy=False)
            array_type_check(as_float64, ht.float64)
            self.assertIs(as_float64, data)

        # check device case for complex
        as_complex64 = data.astype(ht.complex64, device=ht.cpu)
        array_type_check(as_complex64, ht.complex64)
        self.assertEqual(as_complex64.device, ht.cpu)

    def test_balance_and_lshape_map(self):
        data = ht.zeros((70, 20), split=0)
        data = data[:50]
        data.lshape_map
        lshape_map = data.create_lshape_map(force_check=False)  # tests the property
        self.assertEqual(sum(lshape_map[..., 0]), 50)
        if sum(data.lshape) == 0:
            self.assertTrue(all(lshape_map[data.comm.rank] == 0))
        data.balance_()
        self.assertTrue(data.is_balanced())

        data = ht.zeros((4, 120), split=1)
        data = data[:, 40:70]
        lshape_map = data.create_lshape_map()
        self.assertEqual(sum(lshape_map[..., 1]), 30)
        if sum(data.lshape) == 0:
            self.assertTrue(all(lshape_map[data.comm.rank] == 0))
        data.balance_()
        self.assertTrue(data.is_balanced())

        if not self.is_mps:
            data = ht.zeros((70, 20), split=0, dtype=ht.float64)
            data = ht.balance(data[:50], copy=True)
            self.assertTrue(data.is_balanced())

        data = ht.zeros((4, 120), split=1, dtype=ht.int64)
        data = data[:, 40:70].balance()
        self.assertTrue(data.is_balanced())

        data = np.loadtxt(str(Path(ht.__file__).parent / "datasets" / "iris.csv"), delimiter=";")
        htdata = ht.load(str(Path(ht.__file__).parent / "datasets" / "iris.csv"), sep=";", split=0)
        self.assertTrue(
            ht.equal(htdata, ht.array(data.astype(np.float32), split=0, dtype=ht.float))
        )

        if ht.MPI_WORLD.size > 4:
            rank = ht.MPI_WORLD.rank
            if rank == 2:
                arr = torch.tensor([0, 1], device=htdata.device.torch_device)
            elif rank == 3:
                arr = torch.tensor([2, 3, 4, 5], device=htdata.device.torch_device)
            elif rank == 4:
                arr = torch.tensor([6, 7, 8, 9], device=htdata.device.torch_device)
            else:
                arr = torch.empty([0], dtype=torch.int64, device=htdata.device.torch_device)
            a = ht.array(arr, is_split=0)
            a.balance_()
            comp = ht.arange(10, split=0)

            self.assertTrue(ht.equal(a, comp))

    def test_bool_cast(self):
        # simple scalar tensor
        a = ht.ones(1)
        casted_a = bool(a)
        self.assertEqual(casted_a, True)
        self.assertIsInstance(casted_a, bool)

        # multi-dimensional scalar tensor
        b = ht.zeros((1, 1, 1, 1))
        casted_b = bool(b)
        self.assertEqual(casted_b, False)
        self.assertIsInstance(casted_b, bool)

        # split scalar tensor
        c = ht.full((1,), 5, split=0)
        casted_c = bool(c)
        self.assertEqual(casted_c, True)
        self.assertIsInstance(casted_c, bool)

        # exception on non-scalar tensor
        with self.assertRaises(TypeError):
            bool(ht.empty(1, 2, 1, 1))
        # exception on empty tensor
        with self.assertRaises(TypeError):
            bool(ht.empty((0, 1, 2)))
        # exception on split tensor, where each chunk has size 1
        if ht.MPI_WORLD.size > 1:
            with self.assertRaises(TypeError):
                bool(ht.full((ht.MPI_WORLD.size,), 2, split=0))

    def test_collect(self):
        st = ht.zeros((50,), split=0)
        if st.comm.size >= 3:
            st.collect_()
            if st.comm.rank == 0:
                self.assertEqual(st.lshape, (50,))
            else:
                self.assertEqual(st.lshape, (0,))

            st = ht.zeros((50, 50), split=1)
            st.collect_(2)
            if st.comm.rank == 2:
                self.assertEqual(st.lshape, (50, 50))
            else:
                self.assertEqual(st.lshape, (50, 0))
            st.collect_(1)
            if st.comm.rank == 1:
                self.assertEqual(st.lshape, (50, 50))
            else:
                self.assertEqual(st.lshape, (50, 0))

            st = ht.zeros((50, 81, 67), split=2)
            st.collect_(1)
            if st.comm.rank == 1:
                self.assertEqual(st.lshape, (50, 81, 67))
            else:
                self.assertEqual(st.lshape, (50, 81, 0))

            st = ht.zeros((5, 8, 31), split=None)  # nothing should happen
            st.collect_()
            self.assertEqual(st.lshape, st.gshape)

        st = ht.zeros((50, 81, 67), split=0)
        with self.assertRaises(TypeError):
            st.collect_("st.comm.size + 1")
        with self.assertRaises(TypeError):
            st.collect_(1.0)
        with self.assertRaises(TypeError):
            st.collect_((1, 3))
        with self.assertRaises(ValueError):
            st.collect_(st.comm.size + 1)

    def test_complex_cast(self):
        # simple scalar tensor
        a = ht.ones(1)
        casted_a = complex(a)
        self.assertEqual(casted_a, 1 + 0j)
        self.assertIsInstance(casted_a, complex)

        # multi-dimensional scalar tensor
        b = ht.zeros((1, 1, 1, 1))
        casted_b = complex(b)
        self.assertEqual(casted_b, 0 + 0j)
        self.assertIsInstance(casted_b, complex)

        # split scalar tensor
        c = ht.full((1,), 5, split=0)
        casted_c = complex(c)
        self.assertEqual(casted_c, 5 + 0j)
        self.assertIsInstance(casted_c, complex)

        # exception on non-scalar tensor
        with self.assertRaises(TypeError):
            complex(ht.empty(1, 2, 1, 1))
        # exception on empty tensor
        with self.assertRaises(TypeError):
            complex(ht.empty((0, 1, 2)))
        # exception on split tensor, where each chunk has size 1
        if ht.MPI_WORLD.size > 1:
            with self.assertRaises(TypeError):
                complex(ht.full((ht.MPI_WORLD.size,), 2, split=0))

    def test_counts_displs(self):
        # balanced distributed DNDarray
        a = ht.arange(128, split=0).reshape((8, 8, 2))
        counts, displs = a.counts_displs()
        comm_counts, comm_displs, _ = a.comm.counts_displs_shape(a.gshape, a.split)
        self.assertTrue(counts == comm_counts)
        self.assertTrue(displs == comm_displs)

        # non-balanced distributed DNDarray
        rank = a.comm.rank
        size = a.comm.size
        t_a = torch.ones(8, rank * 2, 2)
        comp_counts = torch.arange(0, size) * 2
        comp_displs = torch.cumsum(comp_counts, dim=0)
        a = ht.array(t_a, is_split=1)
        counts, displs = a.counts_displs()
        self.assertTrue((torch.tensor(counts) == comp_counts).all())
        self.assertTrue((torch.tensor(displs[1:]) == comp_displs[:-1]).all())

        # exception
        a_nosplit = ht.arange(128).reshape((8, 8, 2))
        with self.assertRaises(ValueError):
            a_nosplit.counts_displs()

    def test_flatten(self):
        a = ht.ones((4, 4, 4), split=1)
        result = ht.ones((64,), split=0)
        flat = a.flatten()

        self.assertEqual(flat.shape, result.shape)
        self.assertTrue(ht.equal(flat, result))

    def test_fill_diagonal(self):
        ref = ht.zeros((ht.MPI_WORLD.size * 2, ht.MPI_WORLD.size * 2), dtype=ht.float32, split=0)
        a = ht.eye(ht.MPI_WORLD.size * 2, dtype=ht.float32, split=0)
        a.fill_diagonal(0)
        self.assertTrue(ht.equal(a, ref))

        ref = ht.zeros((ht.MPI_WORLD.size * 2, ht.MPI_WORLD.size * 2), dtype=ht.int32, split=0)
        a = ht.eye(ht.MPI_WORLD.size * 2, dtype=ht.int32, split=0)
        a.fill_diagonal(0)
        self.assertTrue(ht.equal(a, ref))

        ref = ht.zeros((ht.MPI_WORLD.size * 2, ht.MPI_WORLD.size * 2), dtype=ht.float32, split=1)
        a = ht.eye(ht.MPI_WORLD.size * 2, dtype=ht.float32, split=1)
        a.fill_diagonal(0)
        self.assertTrue(ht.equal(a, ref))

        ref = ht.zeros((ht.MPI_WORLD.size * 2, ht.MPI_WORLD.size * 3), dtype=ht.float32, split=0)
        a = ht.eye((ht.MPI_WORLD.size * 2, ht.MPI_WORLD.size * 3), dtype=ht.float32, split=0)
        a.fill_diagonal(0)
        self.assertTrue(ht.equal(a, ref))

        # ToDo: uneven tensor dimensions x and y when bug in factories.eye is fixed
        ref = ht.zeros((ht.MPI_WORLD.size * 3, ht.MPI_WORLD.size * 3), dtype=ht.float32, split=1)
        a = ht.eye((ht.MPI_WORLD.size * 3, ht.MPI_WORLD.size * 3), dtype=ht.float32, split=1)
        a.fill_diagonal(0)
        self.assertTrue(ht.equal(a, ref))

        # ToDo: uneven tensor dimensions x and y when bug in factories.eye is fixed
        ref = ht.zeros((ht.MPI_WORLD.size * 4, ht.MPI_WORLD.size * 4), dtype=ht.float32, split=0)
        a = ht.eye((ht.MPI_WORLD.size * 4, ht.MPI_WORLD.size * 4), dtype=ht.float32, split=0)
        a.fill_diagonal(0)
        self.assertTrue(ht.equal(a, ref))

        a = ht.ones((ht.MPI_WORLD.size * 2,), dtype=ht.float32, split=0)
        with self.assertRaises(ValueError):
            a.fill_diagonal(0)

    def test_float_cast(self):
        # simple scalar tensor
        a = ht.ones(1)
        casted_a = float(a)
        self.assertEqual(casted_a, 1.0)
        self.assertIsInstance(casted_a, float)

        # multi-dimensional scalar tensor
        b = ht.zeros((1, 1, 1, 1))
        casted_b = float(b)
        self.assertEqual(casted_b, 0.0)
        self.assertIsInstance(casted_b, float)

        # split scalar tensor
        c = ht.full((1,), 5, split=0)
        casted_c = float(c)
        self.assertEqual(casted_c, 5.0)
        self.assertIsInstance(casted_c, float)

        # exception on non-scalar tensor
        with self.assertRaises(TypeError):
            float(ht.empty(1, 2, 1, 1))
        # exception on empty tensor
        with self.assertRaises(TypeError):
            float(ht.empty((0, 1, 2)))
        # exception on split tensor, where each chunk has size 1
        if ht.MPI_WORLD.size > 1:
            with self.assertRaises(TypeError):
                float(ht.full((ht.MPI_WORLD.size,), 2, split=0))

    # indexing tests inspired by https://numpy.org/doc/stable/user/basics.indexing.html
    def test_getitem_single_element(self):
        # Single element indexing
        # 1D, local
        x = ht.arange(10)
        self.assertTrue(x[2].item() == 2)
        self.assertTrue(x[-2].item() == 8)
        self.assertTrue(x[2].dtype == ht.int64)
        # 1D, distributed
        x = ht.arange(10, split=0, dtype=ht.float64)
        self.assertTrue(x[2].item() == 2.0)
        self.assertTrue(x[-2].item() == 8.0)
        self.assertTrue(x[2].dtype == ht.float64)
        self.assertTrue(x[2].split is None)
        # 2D, local
        x = ht.arange(10).reshape(2, 5)
        self.assertTrue((x[0] == ht.arange(5)).all().item())
        self.assertTrue(x[0].dtype == ht.int64)
        # 2D, distributed
        x_split0 = ht.array(x, split=0)
        self.assertTrue((x_split0[0] == ht.arange(5, split=None)).all().item())
        x_split1 = ht.array(x, split=1)
        self.assertTrue((x_split1[-2] == ht.arange(5, split=0)).all().item())
        # 3D, local
        x = ht.arange(27, dtype=ht.int32).reshape(3, 3, 3)
        key = -2
        indexed = x[key]
        self.assertTrue((indexed.larray == x.larray[key]).all())
        self.assertTrue(indexed.dtype == ht.int32)
        self.assertTrue(indexed.split is None)
        # 3D, distributed, split = 0
        x_split0 = ht.array(x, dtype=ht.float32, split=0)
        indexed_split0 = x_split0[key]
        self.assertTrue((indexed_split0.larray == x.larray[key]).all())
        self.assertTrue(indexed_split0.dtype == ht.float32)
        self.assertTrue(indexed_split0.split is None)
        # 3D, distributed split, != 0
        x_split2 = ht.array(x, dtype=ht.int64, split=2)
        key = ht.array(2)
        indexed_split2 = x_split2[key]
        self.assertTrue((indexed_split2.numpy() == x.numpy()[key.item()]).all())
        self.assertTrue(indexed_split2.dtype == ht.int64)
        if x_split2.comm.size > 1:
            self.assertTrue(indexed_split2.split == 1)

        # tests for bug 730:
        a = ht.ones((10, 25, 30), split=1)
        if a.comm.size > 1:
            self.assertEqual(a[0].split, 0)
            self.assertEqual(a[:, 0, :].split, None)
            self.assertEqual(a[:, :, 0].split, 1)

    def test_getitem_slicing(self):
        # Slicing and striding
        x = ht.arange(20, split=0)
        x_sliced = x[1:11:3]
        x_np = np.arange(20)
        x_sliced_np = x_np[1:11:3]
        self.assert_array_equal(x_sliced, x_sliced_np)
        if x.comm.size > 1:
            self.assertTrue(x_sliced.split == 0)

        # 1-element slice along split axis
        x = ht.arange(20).reshape(4, 5)
        x.resplit_(axis=1)
        x_sliced = x[:, 2:3]
        x_np = np.arange(20).reshape(4, 5)
        x_sliced_np = x_np[:, 2:3]
        self.assert_array_equal(x_sliced, x_sliced_np)
        if x.comm.size > 1:
            self.assertTrue(x_sliced.split == 1)

        if self.comm.size >= 3:
            # Stride skips intermediate rank chunks completely
            x_dist = ht.arange(30, split=0)
            x_np = np.arange(30)
            res_ht = x_dist[28::-12]
            res_np = x_np[28::-12]
            self.assert_array_equal(res_ht, res_np)

        # test exception
        x = ht.arange(60, split=0).reshape(5, 4, 3)
        with self.assertRaises(ValueError):
            x[slice(1,3,0), :]

    def test_getitem_slicing_negative_step(self):
        # slicing with negative step along split axis 0
        shape = (20, 4, 3)
        x_3d = ht.arange(20 * 4 * 3, split=0).reshape(shape)
        x_3d_sliced = x_3d[17:2:-2, :2, ht.array(1)]
        x_3d_sliced_np = np.arange(20 * 4 * 3).reshape(shape)[17:2:-2, :2, 1]
        self.assert_array_equal(x_3d_sliced, x_3d_sliced_np)
        self.assertTrue(x_3d_sliced.split == 0)

        # slicing with negative step along split 1
        shape = (4, 20, 3)
        x_3d = ht.arange(20 * 4 * 3).reshape(shape)
        x_3d.resplit_(axis=1)
        key = (slice(None, 2), slice(17, 2, -2), 1)
        x_3d_sliced = x_3d[key]
        x_3d_sliced_np = np.arange(20 * 4 * 3).reshape(shape)[:2, 17:2:-2, 1]
        self.assert_array_equal(x_3d_sliced, x_3d_sliced_np)
        self.assertTrue(x_3d_sliced.split == 1)

        # slicing with negative step along split 2 and loss of axis < split
        shape = (4, 3, 20)
        x_3d = ht.arange(20 * 4 * 3).reshape(shape)
        x_3d.resplit_(axis=2)
        key = (slice(None, 2), 1, slice(17, 10, -2))
        x_3d_sliced = x_3d[key]
        x_3d_sliced_np = np.arange(20 * 4 * 3).reshape(shape)[:2, 1, 17:10:-2]
        self.assert_array_equal(x_3d_sliced, x_3d_sliced_np)
        self.assertTrue(x_3d_sliced.split == 1)

        # slicing with negative step along split 2 and loss of all axes but split
        shape = (4, 3, 20)
        x_3d = ht.arange(20 * 4 * 3).reshape(shape)
        x_3d.resplit_(axis=2)
        key = (0, 1, slice(17, 13, -1))
        x_3d_sliced = x_3d[key]
        x_3d_sliced_np = np.arange(20 * 4 * 3).reshape(shape)[0, 1, 17:13:-1]
        self.assert_array_equal(x_3d_sliced, x_3d_sliced_np)
        self.assertTrue(x_3d_sliced.split == 0)

    def test_getitem_dimensional_indexing(self):
        # ellipsis
        x_np = np.array([[[1], [2], [3]], [[4], [5], [6]]])
        x_np_ellipsis = x_np[..., 0]
        x = ht.array([[[1], [2], [3]], [[4], [5], [6]]])

        # local
        x_ellipsis = x[..., 0]
        x_slice = x[:, :, 0]
        self.assert_array_equal(x_ellipsis, x_np_ellipsis)
        self.assert_array_equal(x_slice, x_np_ellipsis)

        # distributed
        x.resplit_(axis=1)
        x_ellipsis = x[..., 0]
        x_slice = x[:, :, 0]
        self.assert_array_equal(x_ellipsis, x_np_ellipsis)
        self.assert_array_equal(x_slice, x_np_ellipsis)
        if x.comm.size > 1:
            self.assertTrue(x_ellipsis.split == 1)

        # plain newaxis
        x = ht.arange(6).reshape((2, 3))
        x_newaxis = x[ht.newaxis]
        self.assertTrue(x_newaxis.shape == (1, 2, 3))

        # newaxis: local
        x = ht.array([[[1], [2], [3]], [[4], [5], [6]]])
        x_np_newaxis = x_np[:, np.newaxis, :2, :]
        x_newaxis = x[:, ht.newaxis, :2, :]
        x_none = x[:, None, :2, :]
        self.assert_array_equal(x_newaxis, x_np_newaxis)
        self.assert_array_equal(x_none, x_np_newaxis)

        # newaxis: distributed
        x.resplit_(axis=1)
        x_newaxis = x[:, ht.newaxis, :2, :]
        x_none = x[:, None, :2, :]
        self.assert_array_equal(x_newaxis, x_np_newaxis)
        self.assert_array_equal(x_none, x_np_newaxis)
        if x_newaxis.comm.size > 1:
            self.assertTrue(x_newaxis.split == 2)
        if x_none.comm.size > 1:
            self.assertTrue(x_none.split == 2)

        x = ht.arange(5, split=0)
        x_np = np.arange(5)
        y = x[:, ht.newaxis] + x[ht.newaxis, :]
        y_np = x_np[:, np.newaxis] + x_np[np.newaxis, :]
        self.assert_array_equal(y, y_np)
        if y.comm.size > 1:
            self.assertTrue(y.split == 0)

        # test with key = boolean scalar
        x = ht.arange(10, split=0).reshape(5,2)
        x_np = np.arange(10).reshape(5,2)
        y = x[:, ht.array(True)]
        y_np = x_np[:, True]
        self.assert_array_equal(y, y_np)

        for split in [None, 0, 1, 2]:
            for new_dim in [0, 1, 2]:
                for add in [ht.newaxis, None]:
                    arr = ht.ones((4, 3, 2), split=split, dtype=ht.int32)
                    check = torch.ones((4, 3, 2), dtype=torch.int32)
                    idx = [slice(None), slice(None), slice(None)]
                    idx[new_dim] = add
                    idx = tuple(idx)
                    arr = arr[idx]
                    check = check[idx]
                    self.assertTrue(arr.shape == check.shape)
                    self.assertTrue(arr.lshape[new_dim] == 1)

        # test multiple ellipses rejection
        a = ht.ones((5, 5), split=0)
        # pytorch erroneously allows multiple ellipses
        # see https://github.com/pytorch/pytorch/issues/59787
        # only testing distr mode for now
        if a.comm.size > 1:
            with self.assertRaises(ValueError):
                a[..., ...]

    def test_getitem_advanced_indexing(self):
        # "x[(1, 2, 3),] is fundamentally different from x[(1, 2, 3)]" cf. numpy docs

        x_np = np.arange(60).reshape(5, 3, 4)
        indexed_x_np = x_np[(1, 2, 3)]
        adv_indexed_x_np = x_np[(1, 2, 3),]
        x = ht.array(x_np, split=0)
        indexed_x = x[(1, 2, 3)]
        self.assertTrue(indexed_x.item() == np.array(indexed_x_np))
        adv_indexed_x = x[(1, 2, 3),]
        self.assert_array_equal(adv_indexed_x, adv_indexed_x_np)

        # 1d
        x = ht.arange(10, 1, -1, split=0)
        x_np = np.arange(10, 1, -1)
        x_adv_ind = x[np.array([3, 3, 1, 8])]
        x_np_adv_ind = x_np[np.array([3, 3, 1, 8])]
        self.assert_array_equal(x_adv_ind, x_np_adv_ind)

        # 1d, split 0, advanced indexing with a local DNDarray
        x = ht.arange(10, 1, -1, split=0)
        x_np = np.arange(10, 1, -1)
        idx_np = np.array([3, 3, 1, 8])
        # local DNDarray index
        idx = ht.array(idx_np, split=None)
        x_adv_ind = x[idx]
        x_np_adv_ind = x_np[idx_np]
        self.assert_array_equal(x_adv_ind, x_np_adv_ind)

        # 3d, split 0, non-unique, non-ordered key along split axis
        x = ht.arange(60, split=0).reshape(5, 3, 4)
        x_np = np.arange(60).reshape(5, 3, 4)
        k1 = np.array([0, 4, 1, 0])
        k2 = np.array([0, 2, 1, 0])
        k3 = np.array([1, 2, 3, 1])
        self.assert_array_equal(
            x[ht.array(k1, split=0), ht.array(k2, split=0), ht.array(k3, split=0)], x_np[k1, k2, k3]
        )
        # advanced indexing on non-consecutive dimensions
        x = ht.arange(60, split=0).reshape(5, 3, 4, new_split=1)
        x_copy = x.copy()
        x_np = np.arange(60).reshape(5, 3, 4)
        k1 = np.array([0, 4, 1, 0])
        k2 = 0
        k3 = np.array([1, 2, 3, 1])
        key = (k1, k2, k3)
        self.assert_array_equal(x[key], x_np[key])
        # check that x is unchanged after internal manipulation
        self.assertTrue(x.shape == x_copy.shape)
        self.assertTrue(x.split == x_copy.split)
        self.assertTrue(x.lshape == x_copy.lshape)
        self.assertTrue((x == x_copy).all().item())

        # broadcasting shapes
        x.resplit_(axis=0)
        self.assert_array_equal(x[ht.array(k1, split=0), ht.array(1), 2], x_np[k1, 1, 2])
        # test exception: broadcasting mismatching shapes
        k2 = np.array([0, 2, 1])
        with self.assertRaises(IndexError):
            x[k1, k2, k3]

        # more broadcasting
        x_np = np.arange(12).reshape(4, 3)
        rows = np.array([0, 3])
        cols = np.array([0, 2])
        x = ht.arange(12).reshape(4, 3)
        x.resplit_(1)
        x_np_indexed = x_np[rows[:, np.newaxis], cols]
        x_indexed = x[ht.array(rows)[:, ht.newaxis], cols]
        self.assert_array_equal(x_indexed, x_np_indexed)
        if x.comm.size > 1:
            self.assertTrue(x_indexed.split == 1)

        # 1d, split 0, advanced indexing with negative indices (fix #824)
        x = ht.arange(10, 1, -1, split=0)
        x_np = np.arange(10, 1, -1)
        idx_np = np.array([3, 3, -3, 8])
        idx = ht.array(idx_np)

        x_adv_ind = x[idx]
        x_np_adv_ind = x_np[idx_np]
        self.assert_array_equal(x_adv_ind, x_np_adv_ind)

        # 2d, split 0, multi-dimensional advanced indexing (fix #824)
        x = ht.arange(10, 1, -1, split=0)
        x_np = np.arange(10, 1, -1)
        idx_np_2d = np.array([[1, 1], [2, 3]])
        idx_2d = ht.array(idx_np_2d)

        x_adv_ind_2d = x[idx_2d]
        x_np_adv_ind_2d = x_np[idx_np_2d]
        self.assert_array_equal(x_adv_ind_2d, x_np_adv_ind_2d)

        # combining advanced and basic indexing
        y_np = np.arange(35).reshape(5, 7)
        y_np_indexed = y_np[np.array([0, 2, 4]), 1:3]
        y = ht.array(y_np, split=1)
        y_indexed = y[ht.array([0, 2, 4]), 1:3]
        self.assert_array_equal(y_indexed, y_np_indexed)
        if y.comm.size > 1:
            self.assertTrue(y_indexed.split == 1)

        x_np = np.arange(10 * 20 * 30).reshape(10, 20, 30)
        x = ht.array(x_np, split=1)
        ind_array = ht.random.randint(0, 20, (2, 3, 4), dtype=ht.int64)
        ind_array_np = ind_array.numpy()
        x_np_indexed = x_np[..., ind_array_np, :]
        x_indexed = x[..., ind_array, :]
        self.assert_array_equal(x_indexed, x_np_indexed)
        if x.comm.size > 1:
            self.assertTrue(x_indexed.split == 3)

        # multi-array advanced indexing (consecutive dimensions)
        arr_np = np.arange(4 * 5 * 6 * 7).reshape((4, 5, 6, 7))
        arr = ht.array(arr_np, split=3)
        a1_np = np.array([1, 2])
        a2_np = np.array([3, 4])

        a1 = ht.array(a1_np)
        a2 = ht.array(a2_np)

        res_consec_np = arr_np[:, a1_np, a2_np, :]
        res_consec = arr[:, a1, a2, :]
        if arr.comm.size > 1:
            self.assertEqual(res_consec.split, 2)
        self.assertEqual(res_consec.gshape, (4, 2, 7))
        self.assert_array_equal(res_consec, res_consec_np)

        # multi-array advanced indexing (non-consecutive dimensions)
        res_nonconsec_np = arr_np[a1_np, :, a2_np, :]
        res_nonconsec = arr[a1, :, a2, :]
        self.assert_array_equal(res_nonconsec, res_nonconsec_np)
        if arr.comm.size > 1:
            self.assertEqual(res_nonconsec.split, 2)
        self.assertEqual(res_nonconsec.gshape, (2, 5, 7))

        # Local DNDarray indexed with a Python list (hits _unwrap_local_key list branch)
        x_local = ht.arange(10)
        x_np = np.arange(10)
        idx_list = [1, 3, 7]
        self.assert_array_equal(x_local[idx_list], x_np[idx_list])

        # Nested/recursive unwrapping with a list containing scalar DNDarrays
        idx_dnd_list = [ht.array(1), ht.array(4)]
        self.assert_array_equal(x_local[idx_dnd_list], x_np[[1, 4]])

        # 2D local array indexed with lists in a tuple
        x_2d_local = ht.arange(12).reshape(4, 3)
        x_2d_np = np.arange(12).reshape(4, 3)
        self.assert_array_equal(x_2d_local[[0, 2], [1, 2]], x_2d_np[[0, 2], [1, 2]])

        # Distributed array indexed with a Python list of integers (hits try block)
        x_dist = ht.arange(10, split=0)
        x_np = np.arange(10)
        idx_list = [1, 3, 7]
        self.assert_array_equal(x_dist[idx_list], x_np[idx_list])

        # Distributed array indexed with list containing non-integers (hits except fallback)
        self.assert_array_equal(x_dist[[slice(2, 6)]], x_np[2:6])

        # Nested singleton container with 0-D scalar DNDarray (hits k[0].ndim == 0)
        x_dist = ht.arange(20, split=0).reshape(5, 4)
        x_np = np.arange(20).reshape(5, 4)
        idx_scalar = ht.array(2)
        idx_scalar_np = np.array(2)

        # Passes (idx_scalar,) as the first coordinate
        self.assert_array_equal(x_dist[(idx_scalar,), :], x_np[(idx_scalar_np,), :])

        # Also works with a 1-element list [idx_scalar]
        self.assert_array_equal(x_dist[[idx_scalar], :], x_np[[idx_scalar_np], :])

        #  Nested singleton container with 1D DNDarray (hits else: normalized.append(k[0]))
        idx_1d = ht.array([1, 3])
        self.assert_array_equal(x_dist[(idx_1d,), :], x_np[[1, 3], :])

        # Sequence of multiple 0-D scalar DNDarrays along an axis
        x_dist = ht.arange(20, split=0).reshape(5, 4)
        x_np = np.arange(20).reshape(5, 4)

        #  As a list of scalar DNDarrays
        idx_scalars_list = [ht.array(1), ht.array(3)]
        self.assert_array_equal(x_dist[idx_scalars_list, :], x_np[[1, 3], :])

        #  As a tuple of scalar DNDarrays
        idx_scalars_tuple = (ht.array(0), ht.array(2), ht.array(4))
        self.assert_array_equal(x_dist[idx_scalars_tuple, :], x_np[[0, 2, 4], :])

        # nested containers holding non-scalar DNDarrays not supported
        x_dist = ht.arange(20, split=0).reshape(5, 4)
        idx0 = ht.array([0, 1])
        idx1 = ht.array([2, 3])

        # Nested list of 1D DNDarrays
        with self.assertRaises(TypeError):
            _ = x_dist[[idx0, idx1], :]

        # Nested tuple of 1D DNDarrays
        with self.assertRaises(TypeError):
            _ = x_dist[(idx0, idx1), :]

        # indices sanitation
        x_dist = ht.arange(20, split=0).reshape(5, 4)
        x_np = np.arange(20).reshape(5, 4)

        # Returning k unsanitized allows PyTorch to reject float indices
        idx_float = ht.array([0.5, 1.5])
        with self.assertRaises(IndexError):
            _ = x_dist[idx_float, :]

        # Advanced indexing with negative coordinates
        idx_neg = ht.array([-1, -3])
        self.assert_array_equal(x_dist[idx_neg, :], x_np[[-1, -3], :])

        # # Advanced indexing with out-of-bounds coordinates
        # idx_oob = ht.array([1, 10])
        # with self.assertRaises(IndexError):
        #     _ = x_dist[idx_oob, :]

        # idx_neg_oob = ht.array([-6, 0])
        # with self.assertRaises(IndexError):
        #     _ = x_dist[idx_neg_oob, :]

        # Array split along axis 0, indexed with an advanced index along axis 0
        x_dist = ht.arange(20, split=0).reshape(5, 4)
        x_np = np.arange(20).reshape(5, 4)
        idx_rows = ht.array([1, 3])

        res_ht = x_dist[idx_rows, :]
        res_np = x_np[[1, 3], :]
        if x_dist.comm.size > 1:
            self.assertEqual(res_ht.split, 0)
        self.assert_array_equal(res_ht, res_np)

        # 3D array split along axis 0, advanced indices on axis 0 and axis 2 separated by a slice
        x_3d_dist = ht.arange(60, split=0).reshape(3, 4, 5)
        x_3d_np = np.arange(60).reshape(3, 4, 5)
        idx0 = ht.array([0, 2])
        idx2 = ht.array([1, 3])

        res_3d_ht = x_3d_dist[idx0, :, idx2]
        res_3d_np = x_3d_np[[0, 2], :, [1, 3]]
        if x_3d_dist.comm.size > 1:
            self.assertEqual(res_3d_ht.split, 0)
        self.assert_array_equal(res_3d_ht, res_3d_np)

        # mismatched distribution of advanced indexing coordinates
        x_dist = ht.zeros((4, 4), split=0)

        idx_undist = ht.array([0, 1], split=None)
        idx_dist = ht.array([0, 1], split=0)

        if x_dist.comm.size > 1:
            with self.assertRaises(IndexError):
                _ = x_dist[idx_undist, idx_dist]

        # boolean / adv indexing mix
        arr_ht = ht.arange(16, split=0).reshape(4, 4)
        arr_np = np.arange(16).reshape(4, 4)

        mask_ht = ht.array([True, False, True, False], split=0)
        mask_np = np.array([True, False, True, False])
        col_ht = ht.array([2], split=None)
        col_np = np.array([2])

        # ordered + mask-like advanced indexing
        res_ht = arr_ht[mask_ht, col_ht]
        res_np = arr_np[mask_np, col_np]
        self.assert_array_equal(res_ht, res_np)

        arr_ht = ht.arange(36, split=0).reshape(6, 6)
        arr_np = np.arange(36).reshape(6, 6)

        # 1D coordinate arrays of identical shape (4,)
        # rows is monotonically increasing -> split_key_is_ordered == 1
        # rows and cols have the same shape -> key_is_mask_like == True
        rows_ht = ht.array([0, 1, 3, 5], split=None)
        cols_ht = ht.array([2, 3, 1, 0], split=None)

        rows_np = np.array([0, 1, 3, 5])
        cols_np = np.array([2, 3, 1, 0])

        res_ht = arr_ht[rows_ht, cols_ht]
        res_np = arr_np[rows_np, cols_np]
        self.assertEqual(res_ht.shape, res_np.shape)
        if arr_ht.comm.size > 1:
            self.assertEqual(res_ht.split, 0)
        self.assert_array_equal(res_ht, res_np)

    def test_advanced_indexing_align_undistributed_key(self):
        # 2D distributed array with max 5 elements per axis
        x_np = np.arange(25).reshape(5, 5)
        x = ht.array(x_np, split=0)

        # Coordinate arrays with identical shape (4,)
        # k0 is distributed along split 0, k1 is replicated (split=None)
        # On 6 processes, ranks 4 and 5 will receive empty local chunks
        k0_np = np.array([3, 1, 2, 0])
        k1_np = np.array([0, 2, 1, 3])

        k0 = ht.array(k0_np, split=0)
        k1 = ht.array(k1_np)  # split is None

        # 1. Test getitem alignment
        res_ht = x[k0, k1]
        res_np = x_np[k0_np, k1_np]
        self.assert_array_equal(res_ht, res_np)

        # 2. Test setitem alignment
        x[k0, k1] = 99.0
        x_np[k0_np, k1_np] = 99.0
        self.assert_array_equal(x, x_np)

    def test_advanced_indexing_conflicting_splits_raises(self):
        if self.comm.size < 2:
            self.skipTest("Distributed split conflict requires at least 2 processes")
        x = ht.zeros((5, 5), split=0)

        # 2D coordinate arrays sharing shape (2, 2)
        # k0 is split along axis 0, k1 is split along axis 1
        k0 = ht.array([[0, 1], [1, 2]], split=0)
        k1 = ht.array([[1, 2], [0, 1]], split=1)

        with self.assertRaises(IndexError):
            _ = x[k0, k1]

    def test_advanced_indexing_split0_multidim_key_preserves_split(self):
        if self.comm.size < 2:
            self.skipTest("Testing distributed split axis recalculation requires at least 2 processes")

        # 2D distributed array with axis 0 of size 4 (within 5-element limit)
        x_np = np.arange(12).reshape(4, 3)
        x = ht.array(x_np, split=0)

        # 1. Key with shape (1, 4): key.numel() == 4 == arr.shape[0] -> new_split becomes 1
        k_row_np = np.array([[3, 0, 2, 1]])
        k_row = torch.as_tensor(k_row_np, device=x.device.torch_device)

        res_row_ht = x[k_row]
        res_row_np = x_np[k_row_np]
        self.assertEqual(res_row_ht.split, 1)
        self.assert_array_equal(res_row_ht, res_row_np)

        # 2. Key with shape (4, 1): key.numel() == 4 == arr.shape[0] -> new_split becomes 0
        k_col_np = np.array([[3], [0], [2], [1]])
        k_col = torch.as_tensor(k_col_np, device=x.device.torch_device)

        res_col_ht = x[k_col]
        res_col_np = x_np[k_col_np]
        self.assertEqual(res_col_ht.split, 0)
        self.assert_array_equal(res_col_ht, res_col_np)

    def test_advanced_indexing_split0_distr_multidim_key(self):
        if self.comm.size < 2:
            self.skipTest(
                "Testing distributed split axis recalculation requires at least 2 processes"
            )

        # 1) 1D array indexed with a 2D distributed key (split=0)
        x_np = np.arange(24)
        x = ht.array(x_np, split=0)

        # 2D key distributed along axis 0
        idx_np = np.array(
            [
                [0, 5],
                [10, 15],
                [2, 7],
                [12, 17],
                [4, 9],
                [14, 19],
            ],
            dtype=np.int64,
        )
        idx = ht.array(idx_np, split=0, dtype=ht.int64)

        res_ht = x[idx]
        res_np = x_np[idx_np]

        # Output must inherit split axis directly from the distributed key
        self.assertEqual(res_ht.split, idx.split)
        self.assertEqual(res_ht.shape, idx_np.shape)
        self.assert_array_equal(res_ht, res_np)

        # 2) 2D array indexed along axis 0 with a 2D distributed key (split=0)
        x_2d_np = np.arange(24).reshape(6, 4)
        x_2d = ht.array(x_2d_np, split=0)

        idx_2d_np = np.array(
            [
                [5, 0],
                [2, 3],
                [1, 4],
                [0, 2],
            ],
            dtype=np.int64,
        )
        idx_2d = ht.array(idx_2d_np, split=0, dtype=ht.int64)

        res_2d_ht = x_2d[idx_2d]
        res_2d_np = x_2d_np[idx_2d_np]

        # Result shape expands axis 0 to key shape: (4, 2) + (4,) -> (4, 2, 4)
        self.assertEqual(res_2d_ht.split, idx_2d.split)
        self.assertEqual(res_2d_ht.shape, (4, 2, 4))
        self.assert_array_equal(res_2d_ht, res_2d_np)


    def test_resolve_indexing_state_nd_torch_key_non_distributed(self):
        from heat.core.dndarray import _resolve_indexing_state

        # 3D array of shape (3, 4, 2) with split=None
        x = ht.zeros((3, 4, 2), split=None)

        # 2D torch.Tensor key of shape (2, 2)
        k = torch.tensor([[0, 2], [1, 0]])

        # Test analyzer directly to bypass the fast path
        _, p = _resolve_indexing_state(x, k)

        # Leading dimension 3 is replaced by key shape (2, 2) -> (2, 2, 4, 2)
        self.assertEqual(p.output_shape, (2, 2, 4, 2))
        self.assertIsNone(p.output_split)
        self.assertTrue(p.out_is_balanced)
        self.assertEqual(p.op_type, "local")

    def test_indexing_single_element_tuple_boolean_mask(self):
        # Distributed 2D array with maximum 5 elements per axis
        x_np = np.arange(20.0).reshape(5, 4)
        x = ht.array(x_np, split=0)

        # Distributed boolean mask matching the array shape and split
        mask_np = x_np > 7.0
        mask = x > 7.0

        # Test getitem with a 1-element tuple: (mask,)
        res_ht = x[(mask,)]
        res_np = x_np[(mask_np,)]
        self.assert_array_equal(res_ht, res_np)

        # Test setitem with a 1-element tuple: (mask,)
        x[(mask,)] = 99.0
        x_np[(mask_np,)] = 99.0
        self.assert_array_equal(x, x_np)

    def test_boolean_indexing_shape_mismatch_raises(self):
        # 2D distributed array with max 5 elements per axis
        x = ht.zeros((5, 4), split=0)

        # 1. 1D boolean mask mismatch: length 3 vs axis 0 length 5
        wrong_mask_1d = torch.tensor([True, False, True], dtype=torch.bool)
        with self.assertRaises(IndexError):
            _ = x[wrong_mask_1d]

        # 2. 2D boolean mask mismatch: shape (5, 2) vs arr shape (5, 4)
        wrong_mask_2d = torch.zeros((5, 2), dtype=torch.bool)
        with self.assertRaises(IndexError):
            _ = x[wrong_mask_2d]

    def test_boolean_indexing_0d_tensor(self):
        # if self.comm.size < 2:
        #     self.skipTest("Testing distributed 0-D boolean mask resolution requires at least 2 processes")

        x_np = np.arange(15).reshape(5, 3)
        x = ht.array(x_np, split=0)

        # 1. Test 0-D True tensor (prepends a dimension of length 1)
        mask_true = torch.tensor(True)
        res_ht = x[mask_true]
        res_np = x_np[np.array(True)]
        self.assert_array_equal(res_ht, res_np)

        # 2. Test 0-D False tensor (prepends an empty dimension of length 0)
        mask_false = torch.tensor(False)
        res_ht_false = x[mask_false]
        res_np_false = x_np[np.array(False)]
        self.assert_array_equal(res_ht_false, res_np_false)

    def test_getitem_boolean_mask(self):
        # boolean mask, local
        arr = ht.arange(3 * 4 * 5).reshape(3, 4, 5)
        np.random.seed(42)
        mask = np.random.randint(0, 2, arr.shape, dtype=bool)
        self.assertTrue((arr[mask].numpy() == arr.numpy()[mask]).all())

        # boolean mask, distributed
        arr_split0 = ht.array(arr, split=0)
        mask_split0 = ht.array(mask, split=0)
        self.assertTrue((arr_split0[mask_split0].numpy() == arr.numpy()[mask]).all())

        arr_split1 = ht.array(arr, split=1)
        mask_split1 = ht.array(mask, split=1)
        self.assert_array_equal(arr_split1[mask_split1], arr.numpy()[mask])

        arr_split2 = ht.array(arr, split=2)
        mask_split2 = ht.array(mask, split=2)
        self.assert_array_equal(arr_split2[mask_split2], arr.numpy()[mask])

        # 0-D arrays indexed by Python booleans or 0-D boolean tensors
        x_np = np.array(42)
        x_ht = ht.array(42)

        self.assert_array_equal(x_ht[False], x_np[False])
        self.assert_array_equal(x_ht[True], x_np[True])
        self.assert_array_equal(x_ht[ht.array(False)], x_np[np.array(False)])
        self.assert_array_equal(x_ht[ht.array(True)], x_np[np.array(True)])

        # boolean edge case
        idx = ht.array([2, 0, 1], split=0)
        mask = ht.array([True, False, True], split=0)
        self.assertTrue((idx[mask] == ht.array([2, 1], dtype=idx.dtype, split=0)).all().item())

        #  boolean mask on split axis within tuple key
        arr = ht.arange(10, dtype=ht.float64, split=0).reshape(5,2)
        mask = ht.array([True, False, True, False, True], split=0)
        self.assertTrue((arr[mask, :] == ht.array([[0, 1], [4, 5], [8, 9]])).all())

        # arr[(mask,)] and arr[mask,] should be equivalent
        arr = ht.arange(12).reshape(3, 4)
        mask = arr > 5
        self.assertTrue((arr[(mask,)] == arr[mask]).all())
        self.assertTrue((arr[mask,] == arr[mask]).all())

    def test_int_cast(self):
        # simple scalar tensor
        a = ht.ones(1)
        casted_a = int(a)
        self.assertEqual(casted_a, 1)
        self.assertIsInstance(casted_a, int)

        # multi-dimensional scalar tensor
        b = ht.zeros((1, 1, 1, 1))
        casted_b = int(b)
        self.assertEqual(casted_b, 0)
        self.assertIsInstance(casted_b, int)

        # split scalar tensor
        c = ht.full((1,), 5, split=0)
        casted_c = int(c)
        self.assertEqual(casted_c, 5)
        self.assertIsInstance(casted_c, int)

        # exception on non-scalar tensor
        with self.assertRaises(TypeError):
            int(ht.empty(1, 2, 1, 1))
        # exception on empty tensor
        with self.assertRaises(TypeError):
            int(ht.empty((0, 1, 2)))
        # exception on split tensor, where each chunk has size 1
        if ht.MPI_WORLD.size > 1:
            with self.assertRaises(TypeError):
                int(ht.full((ht.MPI_WORLD.size,), 2, split=0))

    def test_invert(self):
        int_tensor = ht.array([[0, 1], [2, -2]])
        bool_tensor = ht.array([[False, True], [True, False]])
        float_tensor = ht.array([[0.4, 1.3], [1.3, -2.1]])
        int_result = ht.array([[-1, -2], [-3, 1]])
        bool_result = ht.array([[True, False], [False, True]])

        self.assertTrue(ht.equal(~int_tensor, int_result))
        self.assertTrue(ht.equal(~bool_tensor, bool_result))

        with self.assertRaises(TypeError):
            ~float_tensor

    def test_is_balanced(self):
        data = ht.zeros((70, 20), split=0)
        if data.comm.size != 1:
            data = data[:50]
            self.assertFalse(data.is_balanced())
            data.balance_()
            self.assertTrue(data.is_balanced())

    def test_is_distributed(self):
        data = ht.zeros((5, 5))
        self.assertFalse(data.is_distributed())

        data = ht.zeros((4, 4), split=0)
        self.assertTrue(data.comm.size > 1 and data.is_distributed() or not data.is_distributed())

    def test_item(self):
        x = ht.zeros((1,))
        self.assertEqual(x.item(), 0)
        self.assertEqual(type(x.item()), float)

        x = ht.zeros((1, 2))

        with self.assertRaises(ValueError):
            x.item()

    def test_len(self):
        # vector
        a = ht.zeros((10,))
        a_length = len(a)

        self.assertIsInstance(a_length, int)
        self.assertEqual(a_length, 10)

        # matrix
        b = ht.ones((50, 2))
        b_length = len(b)

        self.assertIsInstance(b_length, int)
        self.assertEqual(b_length, 50)

        # split 5D array
        c = ht.empty((3, 4, 5, 6, 7), split=-1)
        c_length = len(c)

        self.assertIsInstance(c_length, int)
        self.assertEqual(c_length, 3)

    def test_lnbytes(self):
        # undistributed case

        # integer
        x_uint8 = ht.arange(6 * 7 * 8, dtype=ht.uint8).reshape((6, 7, 8))
        x_int8 = ht.arange(6 * 7 * 8, dtype=ht.int8).reshape((6, 7, 8))
        x_int16 = ht.arange(6 * 7 * 8, dtype=ht.int16).reshape((6, 7, 8))
        x_int32 = ht.arange(6 * 7 * 8, dtype=ht.int32).reshape((6, 7, 8))
        x_int64 = ht.arange(6 * 7 * 8, dtype=ht.int64).reshape((6, 7, 8))

        # float
        x_float32 = ht.arange(6 * 7 * 8, dtype=ht.float32).reshape((6, 7, 8))
        if not self.is_mps:
            x_float64 = ht.arange(6 * 7 * 8, dtype=ht.float64).reshape((6, 7, 8))

        # bool
        x_bool = ht.arange(6 * 7 * 8, dtype=ht.bool).reshape((6, 7, 8))

        self.assertEqual(x_uint8.lnbytes, x_uint8.gnbytes)
        self.assertEqual(x_int8.lnbytes, x_int8.gnbytes)
        self.assertEqual(x_int16.lnbytes, x_int16.gnbytes)
        self.assertEqual(x_int32.lnbytes, x_int32.gnbytes)
        self.assertEqual(x_int64.lnbytes, x_int64.gnbytes)

        self.assertEqual(x_float32.lnbytes, x_float32.gnbytes)
        if not self.is_mps:
            self.assertEqual(x_float64.lnbytes, x_float64.gnbytes)

        self.assertEqual(x_bool.lnbytes, x_bool.gnbytes)

        # distributed case

        # integer
        x_uint8_d = ht.arange(6 * 7 * 8, split=0, dtype=ht.uint8)
        x_int8_d = ht.arange(6 * 7 * 8, split=0, dtype=ht.int8)
        x_int16_d = ht.arange(6 * 7 * 8, split=0, dtype=ht.int16)
        x_int32_d = ht.arange(6 * 7 * 8, split=0, dtype=ht.int32)
        x_int64_d = ht.arange(6 * 7 * 8, split=0, dtype=ht.int64)

        # float
        x_float32_d = ht.arange(6 * 7 * 8, split=0, dtype=ht.float32)
        if not self.is_mps:
            x_float64_d = ht.arange(6 * 7 * 8, split=0, dtype=ht.float64)

        # bool
        x_bool_d = ht.arange(6 * 7 * 8, split=0, dtype=ht.bool)

        self.assertEqual(x_uint8_d.lnbytes, x_uint8_d.lnumel * 1)
        self.assertEqual(x_int8_d.lnbytes, x_int8_d.lnumel * 1)
        self.assertEqual(x_int16_d.lnbytes, x_int16_d.lnumel * 2)
        self.assertEqual(x_int32_d.lnbytes, x_int32_d.lnumel * 4)
        self.assertEqual(x_int64_d.lnbytes, x_int64_d.lnumel * 8)

        self.assertEqual(x_float32_d.lnbytes, x_float32_d.lnumel * 4)
        if not self.is_mps:
            self.assertEqual(x_float64_d.lnbytes, x_float64_d.lnumel * 8)

        self.assertEqual(x_bool_d.lnbytes, x_bool_d.lnumel * 1)

    def test_nbytes(self):
        # undistributed case

        # integer
        x_uint8 = ht.arange(6 * 7 * 8, dtype=ht.uint8).reshape((6, 7, 8))
        x_int8 = ht.arange(6 * 7 * 8, dtype=ht.int8).reshape((6, 7, 8))
        x_int16 = ht.arange(6 * 7 * 8, dtype=ht.int16).reshape((6, 7, 8))
        x_int32 = ht.arange(6 * 7 * 8, dtype=ht.int32).reshape((6, 7, 8))
        x_int64 = ht.arange(6 * 7 * 8, dtype=ht.int64).reshape((6, 7, 8))

        # float
        x_float32 = ht.arange(6 * 7 * 8, dtype=ht.float32).reshape((6, 7, 8))
        if not self.is_mps:
            x_float64 = ht.arange(6 * 7 * 8, dtype=ht.float64).reshape((6, 7, 8))

        # bool
        x_bool = ht.arange(6 * 7 * 8, dtype=ht.bool).reshape((6, 7, 8))

        self.assertEqual(x_uint8.nbytes, 336 * 1)
        self.assertEqual(x_int8.nbytes, 336 * 1)
        self.assertEqual(x_int16.nbytes, 336 * 2)
        self.assertEqual(x_int32.nbytes, 336 * 4)
        self.assertEqual(x_int64.nbytes, 336 * 8)

        self.assertEqual(x_float32.nbytes, 336 * 4)
        if not self.is_mps:
            self.assertEqual(x_float64.nbytes, 336 * 8)

        self.assertEqual(x_bool.nbytes, 336 * 1)

        # equivalent function gnbytes
        self.assertEqual(x_uint8.nbytes, x_uint8.gnbytes)
        self.assertEqual(x_int8.nbytes, x_int8.gnbytes)
        self.assertEqual(x_int16.nbytes, x_int16.gnbytes)
        self.assertEqual(x_int32.nbytes, x_int32.gnbytes)
        self.assertEqual(x_int64.nbytes, x_int64.gnbytes)

        self.assertEqual(x_float32.nbytes, x_float32.gnbytes)
        if not self.is_mps:
            self.assertEqual(x_float64.nbytes, x_float64.gnbytes)

        self.assertEqual(x_bool.nbytes, x_bool.gnbytes)

        # distributed case

        # integer
        x_uint8_d = ht.arange(6 * 7 * 8, split=0, dtype=ht.uint8)
        x_int8_d = ht.arange(6 * 7 * 8, split=0, dtype=ht.int8)
        x_int16_d = ht.arange(6 * 7 * 8, split=0, dtype=ht.int16)
        x_int32_d = ht.arange(6 * 7 * 8, split=0, dtype=ht.int32)
        x_int64_d = ht.arange(6 * 7 * 8, split=0, dtype=ht.int64)

        # float
        x_float32_d = ht.arange(6 * 7 * 8, split=0, dtype=ht.float32)
        if not self.is_mps:
            x_float64_d = ht.arange(6 * 7 * 8, split=0, dtype=ht.float64)

        # bool
        x_bool_d = ht.arange(6 * 7 * 8, split=0, dtype=ht.bool)

        self.assertEqual(x_uint8_d.nbytes, 336 * 1)
        self.assertEqual(x_int8_d.nbytes, 336 * 1)
        self.assertEqual(x_int16_d.nbytes, 336 * 2)
        self.assertEqual(x_int32_d.nbytes, 336 * 4)
        self.assertEqual(x_int64_d.nbytes, 336 * 8)

        self.assertEqual(x_float32_d.nbytes, 336 * 4)
        if not self.is_mps:
            self.assertEqual(x_float64_d.nbytes, 336 * 8)

        self.assertEqual(x_bool_d.nbytes, 336 * 1)

        # equivalent function gnbytes
        self.assertEqual(x_uint8_d.nbytes, x_uint8_d.gnbytes)
        self.assertEqual(x_int8_d.nbytes, x_int8_d.gnbytes)
        self.assertEqual(x_int16_d.nbytes, x_int16_d.gnbytes)
        self.assertEqual(x_int32_d.nbytes, x_int32_d.gnbytes)
        self.assertEqual(x_int64_d.nbytes, x_int64_d.gnbytes)

        self.assertEqual(x_float32_d.nbytes, x_float32_d.gnbytes)
        if not self.is_mps:
            self.assertEqual(x_float64_d.nbytes, x_float64_d.gnbytes)

        self.assertEqual(x_bool_d.nbytes, x_bool_d.gnbytes)

    def test_ndim(self):
        a = ht.empty([2, 3, 3, 2])
        self.assertEqual(a.ndim, 4)

    def test_numpy(self):
        # ToDo: numpy does not work for distributed tensors due to issue#
        # Add additional tests if the issue is solved
        if not self.is_mps:
            a = np.random.randn(10, 8)
            b = ht.array(a)
            self.assertIsInstance(b.numpy(), np.ndarray)
            self.assertEqual(b.numpy().shape, a.shape)
            self.assertEqual(b.numpy().tolist(), b.larray.cpu().numpy().tolist())

        a = ht.ones((10, 8), dtype=ht.float32)
        b = np.ones((2, 2)).astype("float32")
        self.assertEqual(a.numpy().dtype, b.dtype)

        if not self.is_mps:
            a = ht.ones((10, 8), dtype=ht.float64)
            b = np.ones((2, 2)).astype("float64")
            self.assertEqual(a.numpy().dtype, b.dtype)

        a = ht.ones((10, 8), dtype=ht.int32)
        b = np.ones((2, 2)).astype("int32")
        self.assertEqual(a.numpy().dtype, b.dtype)

        a = ht.ones((10, 8), dtype=ht.int64)
        b = np.ones((2, 2)).astype("int64")
        self.assertEqual(a.numpy().dtype, b.dtype)

    def test_or(self):
        int16_tensor = ht.array([[1, 1], [2, 2]], dtype=ht.int16)
        int16_vector = ht.array([[3, 4]], dtype=ht.int16)

        self.assertTrue(
            ht.equal(int16_tensor | int16_vector, ht.bitwise_or(int16_tensor, int16_vector))
        )

    def test_partitioned(self):
        if not self.is_mps:
            a = ht.zeros((120, 120), split=0)
            parted = a.__partitioned__
            self.assertEqual(parted["shape"], (120, 120))
            self.assertEqual(parted["partition_tiling"], (a.comm.size, 1))
            self.assertEqual(parted["partitions"][(0, 0)]["start"], (0, 0))

            a.resplit_(None)
            self.assertIsNone(a.__partitions_dict__)
            parted = a.__partitioned__
            self.assertEqual(parted["shape"], (120, 120))
            self.assertEqual(parted["partition_tiling"], (1, 1))
            self.assertEqual(parted["partitions"][(0, 0)]["start"], (0, 0))

    def test_redistribute(self):
        # need to test with 1, 2, 3, and 4 dims
        st = ht.zeros((50,), split=0)
        if st.comm.size >= 3:
            target_map = torch.zeros(
                (st.comm.size, 1), dtype=torch.int, device=self.device.torch_device
            )
            target_map[1] = 30
            target_map[2] = 20
            st.redistribute_(target_map=target_map)
            if st.comm.rank == 1:
                self.assertEqual(st.lshape, (30,))
            elif st.comm.rank == 2:
                self.assertEqual(st.lshape, (20,))
            else:
                self.assertEqual(st.lshape, (0,))

            st = ht.zeros((50, 50), split=1)
            target_map = torch.zeros(
                (st.comm.size, 2), dtype=torch.int, device=self.device.torch_device
            )
            target_map[0, 1] = 13
            target_map[2, 1] = 50 - 13
            st.redistribute_(target_map=target_map)
            if st.comm.rank == 0:
                self.assertEqual(st.lshape, (50, 13))
            elif st.comm.rank == 2:
                self.assertEqual(st.lshape, (50, 50 - 13))
            else:
                self.assertEqual(st.lshape, (50, 0))

            st = ht.zeros((50, 81, 67), split=2)
            target_map = torch.zeros(
                (st.comm.size, 3), dtype=torch.int, device=self.device.torch_device
            )
            target_map[0, 2] = 67
            st.redistribute_(target_map=target_map)
            if st.comm.rank == 0:
                self.assertEqual(st.lshape, (50, 81, 67))
            else:
                self.assertEqual(st.lshape, (50, 81, 0))

            st = ht.zeros((8, 8, 8), split=None)
            target_map = torch.zeros(
                (st.comm.size, 3), dtype=torch.int, device=self.device.torch_device
            )
            # this will do nothing!
            st.redistribute_(target_map=target_map)
            self.assertTrue(st.lshape, st.gshape)

            st = ht.zeros((50, 81, 67), split=0)
            with self.assertRaises(ValueError):
                target_map *= 0
                st.redistribute_(target_map=target_map)

            with self.assertRaises(TypeError):
                st.redistribute_(target_map="sdfibn")
            with self.assertRaises(TypeError):
                st.redistribute_(lshape_map="sdfibn")
            with self.assertRaises(ValueError):
                st.redistribute_(lshape_map=torch.zeros(2))
            with self.assertRaises(ValueError):
                st.redistribute_(target_map=torch.zeros((2, 4)))

    def test_resplit_single_rank_invalidates_counts(self):
        """Changing axes on one rank refreshes the counts, even via an unsplit state."""
        data = ht.array(np.arange(6).reshape((2, 3)), split=0, comm=ht.MPI_SELF)
        self.assertEqual(data.counts_displs(), ((2,), (0,)))
        for intermediate in (1, None):
            data.resplit_(intermediate)
            if intermediate is None:
                with self.assertRaises(ValueError):
                    data.counts_displs()
            else:
                self.assertEqual(data.counts_displs(), ((3,), (0,)))
            data.resplit_(0)
            self.assertEqual(data.counts_displs(), ((2,), (0,)))
        self.assertEqual(data.split, 0)
        self.assertEqual(data.lshape, (2, 3))
        np.testing.assert_array_equal(data.numpy(), np.arange(6).reshape((2, 3)))

    def test_resplit(self):
        # MPS tests are always 1 process only
        if not self.is_mps:
            # resplitting with same axis, should leave everything unchanged
            shape = (ht.MPI_WORLD.size, ht.MPI_WORLD.size)
            data = ht.zeros(shape, split=None)
            data.resplit_(None)

            self.assertIsInstance(data, ht.DNDarray)
            self.assertEqual(data.shape, shape)
            self.assertEqual(data.lshape, shape)
            self.assertEqual(data.split, None)

            # resplitting with same axis, should leave everything unchanged
            shape = (ht.MPI_WORLD.size, ht.MPI_WORLD.size)
            data = ht.zeros(shape, split=1)
            data.resplit_(1)

            self.assertIsInstance(data, ht.DNDarray)
            self.assertEqual(data.shape, shape)
            self.assertEqual(data.lshape, (data.comm.size, 1))
            self.assertEqual(data.split, 1)

            # splitting an unsplit tensor should result in slicing the tensor locally
            shape = (ht.MPI_WORLD.size, ht.MPI_WORLD.size)
            data = ht.zeros(shape)
            data.resplit_(-1)

            self.assertIsInstance(data, ht.DNDarray)
            self.assertEqual(data.shape, shape)
            self.assertEqual(data.lshape, (data.comm.size, 1))
            self.assertEqual(data.split, 1)

            # unsplitting, aka gathering a tensor
            shape = (ht.MPI_WORLD.size + 1, ht.MPI_WORLD.size)
            data = ht.ones(shape, split=0)
            data.resplit_(None)

            self.assertIsInstance(data, ht.DNDarray)
            self.assertEqual(data.shape, shape)
            self.assertEqual(data.lshape, shape)
            self.assertEqual(data.split, None)

            # assign and entirely new split axis
            shape = (ht.MPI_WORLD.size + 2, ht.MPI_WORLD.size + 1)
            data = ht.ones(shape, split=0)
            data.resplit_(1)

            self.assertIsInstance(data, ht.DNDarray)
            self.assertEqual(data.shape, shape)
            self.assertEqual(data.lshape[0], ht.MPI_WORLD.size + 2)
            self.assertTrue(data.lshape[1] == 1 or data.lshape[1] == 2)
            self.assertEqual(data.split, 1)

            # test sorting order of resplit
            a_tensor = self.reference_tensor.copy()
            N = ht.MPI_WORLD.size

            # split along axis = 0
            a_tensor.resplit_(axis=0)
            local_shape = (1, N + 1, 2 * N)
            local_tensor = self.reference_tensor[ht.MPI_WORLD.rank, :, :]
            self.assertEqual(a_tensor.lshape, local_shape)
            self.assertTrue((a_tensor.larray == local_tensor.larray).all())

            # unsplit
            a_tensor.resplit_(axis=None)
            self.assertTrue((a_tensor.larray == self.reference_tensor.larray).all())

            # split along axis = 1
            a_tensor.resplit_(axis=1)
            if ht.MPI_WORLD.rank == 0:
                local_shape = (N, 2, 2 * N)
                local_tensor = self.reference_tensor[:, 0:2, :]
            else:
                local_shape = (N, 1, 2 * N)
                local_tensor = self.reference_tensor[
                    :, ht.MPI_WORLD.rank + 1 : ht.MPI_WORLD.rank + 2, :
                ]

            self.assertEqual(a_tensor.lshape, local_shape)
            self.assertTrue((a_tensor.larray == local_tensor.larray).all())

            # unsplit
            a_tensor.resplit_(axis=None)
            self.assertTrue((a_tensor.larray == self.reference_tensor.larray).all())

            # split along axis = 2
            a_tensor.resplit_(axis=2)
            local_shape = (N, N + 1, 2)
            local_tensor = self.reference_tensor[
                :, :, 2 * ht.MPI_WORLD.rank : 2 * ht.MPI_WORLD.rank + 2
            ]

            self.assertEqual(a_tensor.lshape, local_shape)
            self.assertTrue((a_tensor.larray == local_tensor.larray).all())

            expected = torch.ones(
                (ht.MPI_WORLD.size, 100), dtype=torch.int64, device=self.device.torch_device
            )
            data = ht.array(expected, split=1)
            data.resplit_(None)

            self.assertTrue(torch.equal(data.larray, expected))
            self.assertFalse(data.is_distributed())
            self.assertIsNone(data.split)
            self.assertEqual(data.dtype, ht.int64)
            self.assertEqual(data.larray.dtype, expected.dtype)

            expected = torch.zeros(
                (100, ht.MPI_WORLD.size), dtype=torch.uint8, device=self.device.torch_device
            )
            data = ht.array(expected, split=0)
            data.resplit_(None)

            self.assertTrue(torch.equal(data.larray, expected))
            self.assertFalse(data.is_distributed())
            self.assertIsNone(data.split)
            self.assertEqual(data.dtype, ht.uint8)
            self.assertEqual(data.larray.dtype, expected.dtype)

            # "in place"
            length = torch.tensor([i + 20 for i in range(2)], device=self.device.torch_device)
            test = torch.arange(
                torch.prod(length), dtype=torch.float64, device=self.device.torch_device
            ).reshape([i + 20 for i in range(2)])
            a = ht.array(test, split=1)
            a.resplit_(axis=0)
            self.assertTrue(ht.equal(a, ht.array(test, split=0)))
            self.assertEqual(a.split, 0)
            self.assertEqual(a.dtype, ht.float64)
            del a

            test = torch.arange(torch.prod(length), device=self.device.torch_device)
            a = ht.array(test, split=0)
            a.resplit_(axis=None)
            self.assertTrue(ht.equal(a, ht.array(test, split=None)))
            self.assertEqual(a.split, None)
            self.assertEqual(a.dtype, ht.int64)
            del a

            a = ht.array(test, split=None)
            a.resplit_(axis=0)
            self.assertTrue(ht.equal(a, ht.array(test, split=0)))
            self.assertEqual(a.split, 0)
            self.assertEqual(a.dtype, ht.int64)
            del a

            a = ht.array(test, split=0)
            resplit_a = ht.manipulations.resplit(a, axis=None)
            self.assertTrue(ht.equal(resplit_a, ht.array(test, split=None)))
            self.assertEqual(resplit_a.split, None)
            self.assertEqual(resplit_a.dtype, ht.int64)
            del a

            a = ht.array(test, split=None)
            resplit_a = ht.manipulations.resplit(a, axis=0)
            self.assertTrue(ht.equal(resplit_a, ht.array(test, split=0)))
            self.assertEqual(resplit_a.split, 0)
            self.assertEqual(resplit_a.dtype, ht.int64)
            del a

            # 1D non-contiguous resplit testing
            t1 = ht.arange(10 * 10, split=0).reshape((10, 10))
            t1_sub = t1[:, 1]  # .expand_dims(0)
            res = ht.array([1, 11, 21, 31, 41, 51, 61, 71, 81, 91])
            t1_sub.resplit_(axis=None)
            self.assertTrue(ht.all(t1_sub == res))
            self.assertEqual(t1_sub.split, None)

            # 3D non-contiguous resplit testing (Column major ordering)
            torch_array = torch.arange(100, device=self.device.torch_device).reshape((10, 5, 2))
            heat_array = ht.array(torch_array, split=2, order="F")
            heat_array.resplit_(axis=1)
            res = np.arange(100).reshape(10, 5, 2)
            self.assertTrue(ht.array(res).device == heat_array.device)
            self.assertTrue(ht.all(heat_array == ht.array(res)))
            self.assertEqual(heat_array.split, 1)

            # 4D non-contiguous resplit testing (from transpose
            torch_array = torch.arange(5 * 4 * 3 * 6, device=self.device.torch_device).reshape(5, 4, 3, 6)
            res = torch_array.cpu().numpy().transpose((3, 1, 2, 0))
            heat_array = ht.array(torch_array, split=2).transpose((3, 1, 2, 0))
            heat_array.resplit_(axis=1)
            self.assertTrue(ht.array(res).device == heat_array.device)
            self.assertTrue(ht.all(heat_array == ht.array(res)))
            self.assertEqual(heat_array.split, 1)


    def test_setitem_single_element(self):
        # Single element indexing
        # 1D, local
        x = ht.zeros(10)
        x[2] = 2
        x[-2] = 8
        self.assertTrue(x[2].item() == 2)
        self.assertTrue(x[-2].item() == 8)
        self.assertTrue(x[2].dtype == ht.float32)
        # 1D, distributed
        x = ht.zeros(10, split=0, dtype=ht.float64)
        x[2] = 2
        x[-2] = 8
        self.assertTrue(x[2].item() == 2.0)
        self.assertTrue(x[-2].item() == 8.0)
        self.assertTrue(x[2].dtype == ht.float64)
        self.assertTrue(x.split == 0)
        # 2D, local
        x = ht.zeros(10).reshape(2, 5)
        x[0] = ht.arange(5)
        self.assertTrue((x[0] == ht.arange(5)).all().item())
        self.assertTrue(x[0].dtype == ht.float32)
        # 2D, distributed
        x_split0 = ht.zeros(10, split=0).reshape(2, 5)
        x_split0[0] = ht.arange(5)
        self.assertTrue((x_split0[0] == ht.arange(5, split=None)).all().item())
        x_split1 = ht.zeros(10, split=0).reshape(2, 5, new_split=1)
        x_split1[-2] = ht.arange(5)
        self.assertTrue((x_split1[-2] == ht.arange(5, split=0)).all().item())
        # 3D, distributed, split = 0
        x_split0 = ht.zeros(27, split=0).reshape(3, 3, 3)
        key = -2
        x_split0[key] = ht.arange(3)
        self.assertTrue((x_split0[key] == ht.arange(3, device=x_split0.device)).all().item())
        self.assertTrue(x_split0[key].dtype == ht.float32)
        self.assertTrue(x_split0.split == 0)
        # 3D, distributed split, != 0
        x_split2 = ht.zeros(27, dtype=ht.int64, split=0).reshape(3, 3, 3, new_split=2)
        key = ht.array(2)
        x_split2[key] = [6, 7, 8]
        indexed_split2 = x_split2[key]
        self.assertTrue((indexed_split2.numpy()[0] == np.array([6, 7, 8])).all())
        self.assertTrue(indexed_split2.dtype == ht.int64)
        self.assertTrue(x_split2.split == 2)

    def test_setitem_slicing(self):
        # Slicing and striding
        x = ht.arange(20, split=0)
        x[1:11:3] = ht.array([10, 40, 70, 100])
        x_np = np.arange(20)
        x_np[1:11:3] = np.array([10, 40, 70, 100])
        self.assert_array_equal(x, x_np)
        self.assertTrue(x.split == 0)

        # 1-element slice along split axis
        x = ht.arange(20).reshape(4, 5)
        x.resplit_(axis=1)
        x[:, 2:3] = ht.array([10, 40, 70, 100]).reshape(4, 1)
        x_np = np.arange(20).reshape(4, 5)
        x_np[:, 2:3] = np.array([10, 40, 70, 100]).reshape(4, 1)
        self.assert_array_equal(x, x_np)
        self.assertTrue(x.split == 1)
        with self.assertRaises(ValueError):
            x[:, 2:3] = ht.array([10, 40, 70, 100])

        # tests for bug #825
        a = ht.ones((102, 102), split=0)
        setting = ht.zeros((100, 100), split=0)
        a[1:-1, 1:-1] = setting
        self.assertTrue(ht.all(a[1:-1, 1:-1] == 0).item())

        a = ht.ones((102, 102), split=1)
        setting = ht.zeros((30, 100), split=1)
        a[-30:, 1:-1] = setting
        self.assertTrue(ht.all(a[-30:, 1:-1] == 0).item())

        a = ht.ones((102, 102), split=1)
        setting = ht.zeros((100, 100), split=1)
        a[1:-1, 1:-1] = setting
        self.assertTrue(ht.all(a[1:-1, 1:-1] == 0).item())

        a = ht.ones((102, 102), split=1)
        setting = ht.zeros((100, 20), split=1)
        a[1:-1, :20] = setting
        self.assertTrue(ht.all(a[1:-1, :20] == 0).item())

        if a.comm.size > 1:
            with self.assertRaises(RuntimeError):
                x = ht.ones((10, 10), split=0)
                setting = ht.zeros((8, 8), split=1)
                x[1:-1, 1:-1] = setting

    def test_setitem_slicing_negative_step(self):
        # slicing with negative step along split axis 0
        # assign different dtype
        shape = (20, 4, 3)
        x_3d = ht.arange(20 * 4 * 3, split=0).reshape(shape)
        value = ht.random.randn(8, 2)
        x_3d[17:2:-2, :2, ht.array(1)] = value
        x_3d_sliced = x_3d[17:2:-2, :2, ht.array(1)]
        self.assertTrue(ht.allclose(x_3d_sliced, value.astype(x_3d.dtype)))
        self.assertTrue(x_3d_sliced.dtype == x_3d.dtype)

        # slicing with negative step along split 1
        shape = (4, 20, 3)
        x_3d = ht.arange(20 * 4 * 3, dtype=ht.float32).reshape(shape)
        x_3d.resplit_(axis=1)
        key = (slice(None, 2), slice(17, 2, -2), 1)
        value = ht.random.randn(2, 8)
        x_3d[key] = value
        x_3d_sliced = x_3d[key]
        self.assertTrue(ht.allclose(x_3d_sliced, value.astype(x_3d.dtype)))
        self.assertTrue(x_3d_sliced.dtype == x_3d.dtype)

        # slicing with negative step along split 2 and loss of axis < split
        shape = (4, 3, 20)
        x_3d = ht.arange(20 * 4 * 3, dtype=ht.float64).reshape(shape)
        x_3d.resplit_(axis=2)
        key = (slice(None, 2), 1, slice(17, 10, -2))
        value = ht.random.randn(2, 4)
        x_3d[key] = value
        x_3d_sliced = x_3d[key]
        self.assertTrue(ht.allclose(x_3d_sliced, value.astype(x_3d.dtype)))
        self.assertTrue(x_3d_sliced.dtype == x_3d.dtype)

        # slicing with negative step along split 2 and loss of all axes but split
        shape = (4, 3, 20)
        x_3d = ht.arange(20 * 4 * 3).reshape(shape)
        x_3d.resplit_(axis=2)
        key = (0, 1, slice(17, 13, -1))
        value = ht.random.randint(
            0,
            5,
            (
                1,
                4,
            ),
            split=1,
        )
        x_3d[key] = value
        x_3d_sliced = x_3d[key]
        self.assertTrue(ht.allclose(x_3d_sliced, value.squeeze(0).astype(x_3d.dtype)))
        self.assertTrue(x_3d_sliced.dtype == x_3d.dtype)

        # scalar assignment to negative step along split axis 0
        x_3d = ht.zeros((20, 4, 3), split=0, dtype=ht.float32)
        x_3d[17:2:-2, :2, ht.array(1)] = 42.0
        x_3d_sliced = x_3d[17:2:-2, :2, ht.array(1)]
        self.assertTrue(ht.all(x_3d_sliced == 42.0).item())

        # scalar assignment to 1D negative step along split axis
        x_1d = ht.zeros(20, split=0, dtype=ht.float64)
        x_1d[18:2:-3] = 99.0
        self.assertTrue(ht.all(x_1d[18:2:-3] == 99.0).item())

        # scalar assignment along non-split axis with negative step
        x_3d = ht.zeros((4, 20, 3), split=0, dtype=ht.float32)
        x_3d[:, 15:3:-2, :] = 7.0
        self.assertTrue(ht.all(x_3d[:, 15:3:-2, :] == 7.0).item())

    def test_setitem_dimensional_indexing(self):
        # ellipsis
        x = ht.array([[[1], [2], [3]], [[4], [5], [6]]])
        # local
        value = x.squeeze() + 7
        x[..., 0] = value
        self.assertTrue(ht.all(x[..., 0] == value).item())
        value -= 7
        x[:, :, 0] = value
        self.assertTrue(ht.all(x[:, :, 0] == value).item())

        # distributed
        x.resplit_(axis=1)
        value *= 2
        x[..., 0] = value
        x_ellipsis = x[..., 0]
        self.assertTrue(ht.all(x_ellipsis == value).item())
        value += 2
        x[:, :, 0] = value
        self.assertTrue(ht.all(x[:, :, 0] == value).item())
        if x.comm.size > 1:
            self.assertTrue(x_ellipsis.split == 1)

        # newaxis: local, w. broadcasting and different dtype
        x = ht.array([[[1], [2], [3]], [[4], [5], [6]]])
        value = ht.array([10.0, 20.0]).reshape(2, 1)
        x[:, None, :2, :] = value
        x_newaxis = x[:, None, :2, :]
        self.assertTrue(ht.all(x_newaxis == value).item())
        value += 2
        x[:, None, :2, :] = value
        self.assertTrue(ht.all(x[:, None, :2, :] == value).item())
        self.assertTrue(x[:, None, :2, :].dtype == x.dtype)

        # newaxis: distributed w. broadcasting and different dtype
        x.resplit_(axis=1)
        value = ht.array([30.0, 40.0]).reshape(1, 2, 1)
        x[:, ht.newaxis, :2, :] = value
        x_newaxis = x[:, ht.newaxis, :2, :]
        self.assertTrue(ht.all(x_newaxis == value).item())
        value += 2
        x[:, None, :2, :] = value
        x_none = x[:, None, :2, :]
        self.assertTrue(ht.all(x_none == value).item())
        self.assertTrue(x_none.dtype == x.dtype)

        # distributed value
        x = ht.arange(6).reshape(1, 1, 2, 3)
        x.resplit_(axis=-1)
        value = ht.arange(3).reshape(1, 3)
        value.resplit_(axis=1)
        x[..., 0, :] = value
        self.assertTrue(ht.all(x[..., 0, :] == value).item())

        # test multiple ellipses rejection
        a = ht.ones((5, 5), split=1)
        # pytorch erroneously allows multiple ellipses
        # see https://github.com/pytorch/pytorch/issues/59787
        # only testing distr mode for now
        if a.comm.size > 1:
            with self.assertRaises(ValueError):
                a[..., ...] = 0

    def test_setitem_advanced_indexing(self):
        # "x[(1, 2, 3),] is fundamentally different from x[(1, 2, 3)]", cf. numpy docs

        x = ht.arange(60, split=0).reshape(5, 3, 4)
        value = 99.0
        x[(1, 2, 3)] = value
        indexed_x = x[(1, 2, 3)]
        self.assertTrue((indexed_x == value).item())
        self.assertTrue(indexed_x.dtype == x.dtype)
        x[(1, 2, 3),] = value
        adv_indexed_x = x[(1, 2, 3),]
        self.assertTrue(ht.all(adv_indexed_x == value).item())
        self.assertTrue(adv_indexed_x.dtype == x.dtype)

        # 1d
        x = ht.arange(10, 1, -1, split=0)
        value = ht.arange(4)
        x[ht.array([3, 2, 1, 8])] = value
        x_adv_ind = x[np.array([3, 2, 1, 8])]
        self.assertTrue(ht.all(x_adv_ind == value).item())
        self.assertTrue(x_adv_ind.dtype == x.dtype)

        # 1d, split 0, advanced indexing with a local DNDarray
        x = ht.arange(10, 1, -1, split=0)
        x_np = np.arange(10, 1, -1)
        idx_np = np.array([3, 3, 1, 8])
        idx = ht.array(idx_np, split=None)  # Explicitly local DNDarray
        vals_np = np.arange(4)
        vals = ht.array(vals_np, split=None)
        x[idx] = vals
        x_np[idx_np] = vals_np
        self.assertTrue(ht.all(x == ht.array(x_np, split=0)).item())

        # 2d, split 0, single 1d tensor unordered advanced indexing
        arr = ht.zeros((10, 5), dtype=ht.float32, split=0)
        idx_np = np.array([7, 2, 8, 1])
        idx = ht.array(idx_np, split=0)

        vals_np = np.arange(20, dtype=np.float32).reshape(4, 5)
        vals = ht.array(vals_np, split=0)

        arr[idx] = vals

        arr_np = np.zeros((10, 5), dtype=np.float32)
        arr_np[idx_np] = vals_np
        self.assertTrue((arr == ht.array(arr_np, split=0)).all().item())

        # 3d, split 0, non-unique, non-ordered key along split axis, key mask-like
        x = ht.arange(60, split=0).reshape(5, 3, 4)
        k1 = np.array([0, 4, 1, 0])
        k2 = np.array([0, 2, 1, 0])
        k3 = np.array([1, 2, 3, 1])
        value = ht.array([99, 98, 97, 96], split=0)
        x[k1, k2, k3] = value
        self.assertTrue((x[k1, k2, k3] == ht.array([96, 98, 97, 96], split=0)).all().item())

        # unordered key along split axis, key mask-like, scalar assignment
        arr_ht = ht.zeros((5, 5), split=0)
        arr_np = np.zeros((5, 5))
        rows_ht = ht.array([3, 0, 2, 0])
        cols_ht = ht.array([1, 4, 2, 1])
        rows_np = np.array([3, 0, 2, 0])
        cols_np = np.array([1, 4, 2, 1])

        # Assignment with primitive numeric scalar
        arr_ht[rows_ht, cols_ht] = 42.0
        arr_np[rows_np, cols_np] = 42.0
        self.assert_array_equal(arr_ht, arr_np)

        # Assignment with DNDarray scalar
        val_scalar = ht.array(99.0)
        arr_ht[rows_ht, cols_ht] = val_scalar
        arr_np[rows_np, cols_np] = 99.0
        self.assert_array_equal(arr_ht, arr_np)


        # advanced indexing on non-consecutive dimensions, split dimension will be lost
        x = ht.arange(60, split=0).reshape(5, 3, 4, new_split=1)
        x_copy = x.copy()
        k1 = np.array([0, 4, 1, 2])
        k2 = 0
        k3 = np.array([1, 2, 3, 1])
        key = (k1, k2, k3)
        value = ht.array([99, 98, 97, 96])
        x[key] = value
        self.assertTrue((x[key] == ht.array([99, 98, 97, 96])).all().item())
        # check that x is unchanged after internal manipulation
        self.assertTrue(x.shape == x_copy.shape)
        self.assertTrue(x.split == x_copy.split)
        self.assertTrue(x.lshape == x_copy.lshape)

        # broadcasting shapes
        x.resplit_(axis=0)
        key = (ht.array(k1, split=0), ht.array(1), 2)
        value = ht.array([99, 98, 97, 96], split=0)
        x[key] = value
        self.assertTrue((x[key] == value).all().item())
        # test exception: broadcasting mismatching shapes
        k2 = np.array([0, 2, 1])
        with self.assertRaises(IndexError):
            x[k1, k2, k3] = value

        # more broadcasting
        x = ht.arange(12).reshape(4, 3)
        x.resplit_(1)
        rows = np.array([0, 3])
        cols = np.array([0, 2])
        key = (ht.array(rows)[:, ht.newaxis], cols)
        value = ht.array([[99, 98], [97, 96]], split=1)
        x[key] = value
        self.assertTrue((x[key] == value).all().item())
        if x.comm.size > 1:
            with self.assertRaises(RuntimeError):
                value = ht.array([[99, 98], [97, 96]], split=0)
                x[key] = value

        # test broadcasting exceptions:
        #  mismatching shapes
        arr = ht.zeros((4, 5), split=0)
        val_incompatible = ht.ones((3, 5))
        with self.assertRaises(ValueError):
            arr[:, :] = val_incompatible

        # non-singleton leading dim
        arr = ht.zeros((4, 5), split=0)
        val_incompatible = ht.ones((2, 4, 5))
        with self.assertRaises(ValueError):
            arr[:, :] = val_incompatible

        # 1d, split 0, advanced indexing assignment with negative indices
        x = ht.arange(10, 1, -1, split=0)
        x_np = np.arange(10, 1, -1)
        idx_np = np.array([3, 3, -3, 8])
        idx = ht.array(idx_np)

        vals_np = np.array([100, 101, 102, 103])
        vals = ht.array(vals_np)

        x[idx] = vals
        x_np[idx_np] = vals_np
        self.assert_array_equal(x, x_np)

        # 2d, split 0, multi-dimensional advanced indexing assignment
        x = ht.arange(10, 1, -1, split=0)
        x_np = np.arange(10, 1, -1)
        idx_np_2d = np.array([[1, 1], [2, 3]])
        idx_2d = ht.array(idx_np_2d)

        vals_np_2d = np.array([[200, 201], [202, 203]])
        vals_2d = ht.array(vals_np_2d)

        x[idx_2d] = vals_2d
        x_np[idx_np_2d] = vals_np_2d
        self.assert_array_equal(x, x_np)

        # combining advanced and basic indexing

        y = ht.arange(35).reshape(5, 7)
        y.resplit_(1)
        y_copy = y.copy()
        # assign non-distributed value
        value = ht.arange(6).reshape(3, 2)
        y[ht.array([0, 2, 4]), 1:3] = value
        self.assertTrue((y[ht.array([0, 2, 4]), 1:3] == value).all().item())
        # assign distributed value
        value.resplit_(1)
        y_copy[ht.array([0, 2, 4]), 1:3] = value
        self.assertTrue((y_copy[ht.array([0, 2, 4]), 1:3] == value).all().item())


        x = ht.arange(10 * 20 * 30).reshape(10, 20, 30)
        x.resplit_(1)
        ind_array = ht.array(
            torch.tensor(
                [
                    [[11, 10, 3, 2], [13, 10, 0, 4], [9, 3, 2, 0]],
                    [[6, 10, 3, 8], [16, 10, 12, 9], [10, 18, 6, 15]],
                ]
            ),
            dtype=ht.int64,
        )
        value = ht.ones((1, 2, 3, 4, 1))
        x[..., ind_array, :] = value
        self.assertTrue((x[..., ind_array, :] == value).all().item())

        # Local DNDarray assignment using a Python list
        x_local = ht.zeros(10, dtype=ht.int64)
        x_np = np.zeros(10, dtype=np.int64)
        idx_list = [2, 4, 8]
        x_local[idx_list] = 99
        x_np[idx_list] = 99
        self.assert_array_equal(x_local, x_np)

        # Assignment with list of scalar DNDarrays
        idx_dnd_list = [ht.array(0), ht.array(1)]
        x_local[idx_dnd_list] = 42
        x_np[[0, 1]] = 42
        self.assert_array_equal(x_local, x_np)

        # assignment with raw torch tensor along split axis
        arr_ht = ht.zeros((5, 4), split=0)
        arr_np = np.zeros((5, 4))
        idx_torch = torch.tensor([3, 0, 2])
        idx_np = np.array([3, 0, 2])

        arr_ht[idx_torch, :] = 10.0
        arr_np[idx_np, :] = 10.0
        self.assert_array_equal(arr_ht, arr_np)

        # plain Python list (or np.ndarray) along the split axis
        arr_ht_list = ht.zeros((5, 4), split=0)
        arr_np_list = np.zeros((5, 4))
        idx_list = [3, 0, 2]

        arr_ht_list[idx_list, :] = 20.0
        arr_np_list[idx_list, :] = 20.0
        self.assert_array_equal(arr_ht_list, arr_np_list)

    def test_setitem_advanced_distributed_key_undistributed_val(self):
        if self.comm.size < 2:
            self.skipTest("Testing distributed key validation requires at least 2 processes")

        x = ht.zeros((4, 3), split=0)

        # Distributed coordinate key along axis 0
        key = ht.array([0, 2], split=0)

        # Non-distributed value (split=None) with matching assignment shape (2, 3)
        val = ht.ones((2, 3), split=None)

        with self.assertRaises(ValueError):
            x[key] = val

    def test_setitem_advanced_single_tensor_scalar_value(self):
        if self.comm.size < 2:
            self.skipTest("Testing distributed single-tensor setitem requires at least 2 processes")

        x = ht.zeros((4, 3), split=0)
        k = torch.tensor([0, 3])

        # Triggers key_is_single_tensor and value_is_scalar
        x[k] = 42.0

        expected = np.zeros((4, 3))
        expected[[0, 3], :] = 42.0
        self.assert_array_equal(x, expected)

    def test_setitem_boolean_mask(self):
        # boolean mask, local
        arr = ht.arange(3 * 4 * 5).reshape(3, 4, 5)
        np.random.seed(42)
        mask = np.random.randint(0, 2, arr.shape, dtype=bool)
        value = 99.0
        arr[mask] = value
        self.assertTrue((arr[mask] == value).all().item())
        self.assertTrue(arr[mask].dtype == arr.dtype)
        value = ht.ones_like(arr)
        arr[mask] = value[mask]
        self.assertTrue((arr[mask] == value[mask]).all().item())

        # boolean mask, distributed, non-distributed `value`
        arr_split0 = ht.array(arr, split=0)
        mask_split0 = ht.array(mask, split=0)
        arr_split0[mask_split0] = value[mask]
        indexed_arr = arr_split0[mask_split0]
        indexed_arr.balance_()
        self.assertTrue((indexed_arr == value[mask]).all().item())
        arr_split1 = ht.array(arr, split=1)
        mask_split1 = ht.array(mask, split=1)
        arr_split1[mask_split1] = value[mask]
        self.assertTrue((arr_split1[mask_split1] == value[mask]).all().item())
        arr_split2 = ht.array(arr, split=2)
        mask_split2 = ht.array(mask, split=2)
        arr_split2[mask_split2] = value[mask]
        self.assertTrue((arr_split2[mask_split2] == value[mask]).all().item())

        # ======================= indexing with bools =================================
        split = None
        arr = ht.random.random((20, 20)).resplit(split)
        np_arr = arr.numpy()
        np_key = np_arr < 0.5
        ht_key = ht.array(np_key, split=split)
        arr[ht_key] = 10.0
        np_arr[np_key] = 10.0
        self.assertTrue(np.all(arr.numpy() == np_arr))
        self.assertTrue(ht.all(arr[ht_key] == 10.0))

        split = 0
        arr = ht.random.random((20, 20)).resplit(split)
        np_arr = arr.numpy()
        np_key = (np_arr < 0.5)[0]
        ht_key = ht.array(np_key, split=split)
        arr[ht_key] = 10.0
        np_arr[np_key] = 10.0
        self.assertTrue(np.all(arr.numpy() == np_arr))
        self.assertTrue(ht.all(arr[ht_key] == 10.0))

        # key -> tuple(ht.bool, int)
        split = 0
        arr = ht.random.random((20, 20)).resplit(split)
        np_arr = arr.numpy()
        np_key = (np_arr < 0.5)[0]
        ht_key = ht.array(np_key, split=split)
        arr[ht_key, 4] = 10.0
        np_arr[np_key, 4] = 10.0
        self.assertTrue(np.all(arr.numpy() == np_arr))
        self.assertTrue(ht.all(arr[ht_key, 4] == 10.0))

        # key -> tuple(torch.bool, int)
        split = 0
        arr = ht.random.random((20, 20)).resplit(split)
        np_arr = arr.numpy()
        np_key = (np_arr < 0.5)[0]
        t_key = torch.tensor(np_key, device=arr.larray.device)
        arr[t_key, 4] = 10.0
        np_arr[np_key, 4] = 10.0
        self.assertTrue(np.all(arr.numpy() == np_arr))
        self.assertTrue(ht.all(arr[t_key, 4] == 10.0))

        # key -> torch.bool
        split = 0
        arr = ht.random.random((20, 20)).resplit(split)
        np_arr = arr.numpy()
        np_key = (np_arr < 0.5)[0]
        t_key = torch.tensor(np_key, device=arr.larray.device)
        arr[t_key] = 10.0
        np_arr[np_key] = 10.0
        self.assertTrue(np.all(arr.numpy() == np_arr))
        self.assertTrue(ht.all(arr[t_key] == 10.0))

        split = 1
        arr = ht.random.random((20, 20, 10)).resplit(split)
        np_arr = arr.numpy()
        np_key = np_arr < 0.5
        ht_key = ht.array(np_key, split=split)
        arr[ht_key] = 10.0
        np_arr[np_key] = 10.0
        self.assertTrue(np.all(arr.numpy() == np_arr))
        self.assertTrue(ht.all(arr[ht_key] == 10.0))

        split = 2
        arr = ht.random.random((15, 20, 20)).resplit(split)
        np_arr = arr.numpy()
        np_key = np_arr < 0.5
        ht_key = ht.array(np_key, split=split)
        arr[ht_key] = 10.0
        np_arr[np_key] = 10.0
        self.assertTrue(np.all(arr.numpy() == np_arr))
        self.assertTrue(ht.all(arr[ht_key] == 10.0))

        # a[mask] = a[(mask,)]
        arr1 = ht.zeros((3, 4))
        arr2 = ht.zeros((3, 4))
        mask = ht.ones((3, 4), dtype=ht.bool)
        arr1[mask] = 42.0
        arr2[(mask,)] = 42.0
        self.assertTrue((arr1 == arr2).all())

        # 0-D DNDarray scalar assignment (hits elif hasattr(value, "larray"))
        arr = ht.zeros((10, 4), split=0 if ht.MPI_WORLD.size > 1 else None, dtype=ht.float32)
        mask = ht.ones((10, 4), dtype=ht.bool, split=arr.split)

        val_dnd = ht.array(42.0)
        arr[mask] = val_dnd
        self.assertTrue(ht.all(arr == 42.0).item())

        # Test casting when scalar DNDarray has different dtype
        val_dnd_int = ht.array(7, dtype=ht.int32)
        arr[mask] = val_dnd_int
        self.assertTrue(ht.all(arr == 7.0).item())

        # 0-D torch.Tensor scalar assignment (hits else: torch.as_tensor fallback)
        val_torch = torch.tensor(13.0)
        arr[mask] = val_torch
        self.assertTrue(ht.all(arr == 13.0).item())

        # Distributed DNDarray value assignment and shape mismatch error
        if arr.is_distributed():
            # Matching dtype assignment
            rhs_vals = arr[mask] + 10.0
            arr[mask] = rhs_vals
            self.assertTrue(ht.all(arr[mask] == 23.0).item())

            # Differing dtype assignment (hits rhs = value_torch.type(...))
            rhs_vals_int = (arr[mask] + 5.0).astype(ht.int32)
            arr[mask] = rhs_vals_int
            self.assertTrue(ht.all(arr[mask] == 28.0).item())

            # Shape mismatch (triggers RuntimeError -> raises ValueError)
            mismatch_val = ht.ones((10, 2), split=0)
            with self.assertRaises(ValueError):
                arr[mask] = mismatch_val

    def test_size_gnumel(self):
        a = ht.zeros((10, 10, 10), split=None)
        self.assertEqual(a.size, 10 * 10 * 10)
        self.assertEqual(a.gnumel, 10 * 10 * 10)

        a = ht.zeros((10, 10, 10), split=0)
        self.assertEqual(a.size, 10 * 10 * 10)
        self.assertEqual(a.gnumel, 10 * 10 * 10)

        a = ht.zeros((10, 10, 10), split=1)
        self.assertEqual(a.size, 10 * 10 * 10)
        self.assertEqual(a.gnumel, 10 * 10 * 10)

        a = ht.zeros((10, 10, 10), split=2)
        self.assertEqual(a.size, 10 * 10 * 10)
        self.assertEqual(a.gnumel, 10 * 10 * 10)

        self.assertEqual(ht.array(0).size, 1)

    def test_stride_and_strides(self):
        # Local, int16, row-major memory layout
        torch_int16 = torch.arange(
            6 * 5 * 3 * 4 * 5 * 7, dtype=torch.int16, device=self.device.torch_device
        ).reshape(6, 5, 3, 4, 5, 7)
        heat_int16 = ht.array(torch_int16)
        numpy_int16 = torch_int16.cpu().numpy()
        self.assertEqual(heat_int16.stride(), torch_int16.stride())
        self.assertTrue(
            (np.asarray(heat_int16.strides) * 2 == np.asarray(numpy_int16.strides)).all()
        )

        # Local, float32, row-major memory layout
        torch_float32 = torch.arange(
            6 * 5 * 3 * 4 * 5 * 7, dtype=torch.float32, device=self.device.torch_device
        ).reshape(6, 5, 3, 4, 5, 7)
        heat_float32 = ht.array(torch_float32)
        numpy_float32 = torch_float32.cpu().numpy()
        self.assertEqual(heat_float32.stride(), torch_float32.stride())
        self.assertTrue(
            (np.asarray(heat_float32.strides) * 4 == np.asarray(numpy_float32.strides)).all()
        )

        # Local, float64, column-major memory layout
        if not self.is_mps:
            torch_float64 = torch.arange(
                6 * 5 * 3 * 4 * 5 * 7, dtype=torch.float64, device=self.device.torch_device
            ).reshape(6, 5, 3, 4, 5, 7)
            heat_float64_F = ht.array(torch_float64, order="F")
            numpy_float64_F = np.array(torch_float64.cpu().numpy(), order="F")
            self.assertNotEqual(heat_float64_F.stride(), torch_float64.stride())
            self.assertTrue(
                (
                    np.asarray(heat_float64_F.strides) * 8
                    == np.asarray(numpy_float64_F.strides)
                ).all()
            )

        # Distributed, int16, row-major memory layout
        size = ht.communication.MPI_WORLD.size
        split = 2
        torch_int16 = torch.arange(
            6 * 5 * 3 * size * 4 * 5 * 7, dtype=torch.int16, device=self.device.torch_device
        ).reshape(6, 5, 3 * size, 4, 5, 7)
        heat_int16_split = ht.array(torch_int16, split=split)
        numpy_int16 = torch_int16.cpu().numpy()
        if size > 1:
            self.assertNotEqual(heat_int16_split.stride(), torch_int16.stride())
        numpy_int16_split_strides = (
            tuple(np.array(numpy_int16.strides[:split]) / size) + numpy_int16.strides[split:]
        )
        self.assertTrue(
            (
                np.asarray(heat_int16_split.strides) * 2
                == np.asarray(numpy_int16_split_strides)
            ).all()
        )

        # Distributed, float32, row-major memory layout
        split = -1
        torch_float32 = torch.arange(
            6 * 5 * 3 * 4 * 5 * 7 * size, dtype=torch.float32, device=self.device.torch_device
        ).reshape(6, 5, 3, 4, 5, 7 * size)
        heat_float32_split = ht.array(torch_float32, split=split)
        numpy_float32 = torch_float32.cpu().numpy()
        numpy_float32_split_strides = (
            tuple(np.array(numpy_float32.strides[:split]) / size) + numpy_float32.strides[split:]
        )
        self.assertTrue(
            (
                np.asarray(heat_float32_split.strides) * 4
                == np.asarray(numpy_float32_split_strides)
            ).all()
        )

        # Distributed, float64, column-major memory layout
        if not self.is_mps:
            split = -2
            torch_float64 = torch.arange(
                6 * 5 * 3 * 4 * 5 * size * 7, dtype=torch.float64, device=self.device.torch_device
            ).reshape(6, 5, 3, 4, 5 * size, 7)
            heat_float64_F_split = ht.array(torch_float64, order="F", split=split)
            numpy_float64_F = np.array(torch_float64.cpu().numpy(), order="F")
            numpy_float64_F_split_strides = numpy_float64_F.strides[: split + 1] + tuple(
                np.array(numpy_float64_F.strides[split + 1 :]) / size
            )
            self.assertTrue(
                (
                    np.asarray(heat_float64_F_split.strides) * 8
                    == np.asarray(numpy_float64_F_split_strides)
                ).all()
            )

    def test_tolist(self):
        a = ht.zeros([ht.MPI_WORLD.size, ht.MPI_WORLD.size, ht.MPI_WORLD.size], dtype=ht.int32)
        res = [
            [[0 for z in range(ht.MPI_WORLD.size)] for y in range(ht.MPI_WORLD.size)]
            for x in range(ht.MPI_WORLD.size)
        ]
        self.assertListEqual(a.tolist(), res)

        a = ht.zeros(
            [ht.MPI_WORLD.size, ht.MPI_WORLD.size, ht.MPI_WORLD.size], dtype=ht.int32, split=0
        )
        res = [
            [[0 for z in range(ht.MPI_WORLD.size)] for y in range(ht.MPI_WORLD.size)]
            for x in range(ht.MPI_WORLD.size)
        ]
        self.assertListEqual(a.tolist(), res)

        a = ht.zeros(
            [ht.MPI_WORLD.size, ht.MPI_WORLD.size, ht.MPI_WORLD.size], dtype=ht.float32, split=1
        )
        res = [
            [[0.0 for z in range(ht.MPI_WORLD.size)] for y in [ht.MPI_WORLD.rank]]
            for x in range(ht.MPI_WORLD.size)
        ]
        self.assertListEqual(a.tolist(keepsplit=True), res)

        a = ht.zeros(
            [ht.MPI_WORLD.size, ht.MPI_WORLD.size, ht.MPI_WORLD.size], dtype=ht.bool, split=2
        )
        res = [
            [[False for z in [ht.MPI_WORLD.rank]] for y in range(ht.MPI_WORLD.size)]
            for x in range(ht.MPI_WORLD.size)
        ]
        self.assertListEqual(a.tolist(keepsplit=True), res)

    def test_torch_proxy(self):
        scalar_array = ht.array(1)
        scalar_proxy = scalar_array.__torch_proxy__()
        self.assertTrue(scalar_proxy.ndim == 0)
        self.assertTrue(scalar_proxy.is_meta)
        self.assertEqual(scalar_proxy.data_ptr(), 0)

        dndarray = ht.zeros((4, 7, 6), split=1)
        dndarray_proxy = dndarray.__torch_proxy__()
        self.assertTrue(dndarray_proxy.ndim == dndarray.ndim)
        self.assertTrue(tuple(dndarray_proxy.shape) == dndarray.gshape)
        self.assertTrue(dndarray_proxy.is_meta)
        self.assertEqual(dndarray_proxy.data_ptr(), 0)

    def test_torch_function(self):
        arr = ht.array([1, 2, 3, 4])
        self.assertIsInstance(torch.concatenate([arr, arr]), ht.DNDarray)
        self.assertIsInstance(torch.sum(arr, axis=0), ht.DNDarray)

        with self.assertRaises(TypeError):
            torch.sigmoid(arr)

    def test_xor(self):
        int16_tensor = ht.array([[1, 1], [2, 2]], dtype=ht.int16)
        int16_vector = ht.array([[3, 4]], dtype=ht.int16)

        self.assertTrue(
            ht.equal(int16_tensor ^ int16_vector, ht.bitwise_xor(int16_tensor, int16_vector))
        )

    def test_getitem_boolean_fewer_dims(self):
        # Test case: 2D array, 1D boolean mask (selects rows)
        # NumPy behavior: x_2D[bool_1D] selects entire rows
        arr_np = np.arange(20).reshape((10, 2))
        mask_np = np.array([True, False, True, False, True, False, True, False, True, False])
        result_np = arr_np[mask_np]  # Shape (5, 2)

        # Case 1: split=None (local)
        arr_ht = ht.array(arr_np, split=None)
        mask_ht = ht.array(mask_np, split=None)
        result_ht = arr_ht[mask_ht]
        self.assert_array_equal(result_ht, result_np)
        self.assertEqual(result_ht.split, None)
        self.assertEqual(result_ht.gshape, (5, 2))

        # Case 2: split=0 (split on the indexed dimension)
        arr_ht_s0 = ht.array(arr_np, split=0)
        mask_ht_s0 = ht.array(mask_np, split=0)

        result_ht_s0 = arr_ht_s0[mask_ht_s0]

        self.assert_array_equal(result_ht_s0, result_np)
        if arr_ht_s0.comm.size > 1:
            self.assertEqual(result_ht_s0.split, 0)
        self.assertEqual(result_ht_s0.gshape, (5, 2))

        # Case 3: split=1 (split on a non-indexed dimension)
        arr_ht_s1 = ht.array(arr_np, split=1)
        # Mask can be local or split=0, test local (None) for broadcasting
        mask_ht_sNone = ht.array(mask_np, split=None)
        result_ht_s1 = arr_ht_s1[mask_ht_sNone]
        self.assert_array_equal(result_ht_s1, result_np)
        if arr_ht_s1.comm.size > 1:
            self.assertEqual(result_ht_s1.split, 1)
        self.assertEqual(result_ht_s1.gshape, (5, 2))

        # Case 4: 3D array, 2D boolean mask
        arr_np_3d = np.arange(30).reshape((2, 3, 5))
        mask_np_2d = np.array([[True, True, False], [False, True, True]])
        result_np_3d = arr_np_3d[mask_np_2d]  # Shape (4, 5)

        # Test split=None
        arr_ht_3d = ht.array(arr_np_3d, split=None)
        mask_ht_2d = ht.array(mask_np_2d, split=None)
        result_ht_3d = arr_ht_3d[mask_ht_2d]
        self.assert_array_equal(result_ht_3d, result_np_3d)
        self.assertEqual(result_ht_3d.gshape, (4, 5))

        # Test split=2 (split on the non-indexed dimension)
        arr_ht_3d_s2 = ht.array(arr_np_3d, split=2)
        mask_ht_2d_sNone = ht.array(mask_np_2d, split=None) # Broadcast mask
        result_ht_3d_s2 = arr_ht_3d_s2[mask_ht_2d_sNone]
        self.assert_array_equal(result_ht_3d_s2, result_np_3d)
        self.assertEqual(result_ht_3d_s2.gshape, (4, 5))
        if arr_ht_3d_s2.comm.size > 1:
            self.assertEqual(result_ht_3d_s2.split, 1) # New split axis (originally 2, 2 dims removed)

    def test_setitem_boolean_fewer_dims(self):
        # Test case: 2D array, 1D boolean mask (selects rows)
        arr_np = np.arange(20).reshape((10, 2))
        mask_np = np.array([True, False, True, False, True, False, True, False, True, False])
        value = 99
        arr_np_set = arr_np.copy()
        arr_np_set[mask_np] = value

        # Case 1: split=None (local)
        arr_ht = ht.array(arr_np, split=None)
        mask_ht = ht.array(mask_np, split=None)
        arr_ht[mask_ht] = value
        self.assert_array_equal(arr_ht, arr_np_set)

        # Case 2: split=0 (split on the indexed dimension)
        arr_ht_s0 = ht.array(arr_np, split=0)
        mask_ht_s0 = ht.array(mask_np, split=0)
        arr_ht_s0[mask_ht_s0] = value
        self.assert_array_equal(arr_ht_s0, arr_np_set)

        # Case 3: split=1 (split on a non-indexed dimension)
        arr_ht_s1 = ht.array(arr_np, split=1)
        mask_ht_sNone = ht.array(mask_np, split=None)
        arr_ht_s1[mask_ht_sNone] = value
        self.assert_array_equal(arr_ht_s1, arr_np_set)

        # Row mask assignment with non-distributed vectors
        if ht.MPI_WORLD.size > 1:
            arr_2d = ht.zeros((6, 4), split=0, dtype=ht.float32)
            mask_1d = ht.array([True, False, True, False, False, True], split=0)

            # 1. Non-distributed 1D row vector (shape (4,))
            row_vec_1d = ht.array([10.0, 20.0, 30.0, 40.0])
            arr_2d[mask_1d] = row_vec_1d

            expected_np = np.zeros((6, 4), dtype=np.float32)
            expected_np[[0, 2, 5], :] = [10.0, 20.0, 30.0, 40.0]
            self.assert_array_equal(arr_2d, expected_np)

            # 2. Non-distributed 2D row vector (shape (1, 4))
            row_vec_2d = ht.array([[1.0, 2.0, 3.0, 4.0]])
            arr_2d[mask_1d] = row_vec_2d

            expected_np[[0, 2, 5], :] = [1.0, 2.0, 3.0, 4.0]
            self.assert_array_equal(arr_2d, expected_np)

    def test_getitem_edge_cases(self):
        # Test edge cases from NumPy docs

        # Case 1: 0-D (Scalar) DNDarray
        x_ht_0d = ht.array(10)
        self.assertEqual(x_ht_0d.ndim, 0)
        result_0d = x_ht_0d[()]
        # NumPy returns a scalar, heat returns a 0-D tensor
        self.assertEqual(result_0d.ndim, 0)
        self.assertEqual(result_0d.item(), 10)

        # Case 2: N-D local DNDarray
        arr_np = np.arange(10).reshape((5, 2))
        arr_ht_local = ht.array(arr_np, split=None)

        # Test [...]
        result_ellipsis = arr_ht_local[...]
        self.assert_array_equal(result_ellipsis, arr_np)
        self.assertIs(result_ellipsis.larray, arr_ht_local.larray) # Check for view

        # Test [()]
        result_empty_tuple = arr_ht_local[()]
        self.assert_array_equal(result_empty_tuple, arr_np)
        self.assertIs(result_empty_tuple.larray, arr_ht_local.larray) # Check for view

        # Case 3: N-D split DNDarray
        arr_ht_split = ht.array(arr_np, split=0)

        # Test [...]
        result_split_ellipsis = arr_ht_split[...]
        self.assert_array_equal(result_split_ellipsis, arr_np)
        self.assertEqual(result_split_ellipsis.split, 0)
        self.assertIs(result_split_ellipsis.larray, arr_ht_split.larray) # Check for view

        # Test [()]
        result_split_empty_tuple = arr_ht_split[()]
        self.assert_array_equal(result_split_empty_tuple, arr_np)
        self.assertEqual(result_split_empty_tuple.split, 0)
        self.assertIs(result_split_empty_tuple.larray, arr_ht_split.larray) # Check for view

        # test exception: indexing a 0-D array with a scalar
        x = ht.array(42)
        self.assertEqual(x.ndim, 0)
        with self.assertRaises(IndexError):
            _ = x[0]

    def test_setitem_edge_cases(self):
        # Test edge cases from NumPy docs

        # Case 1: 0-D (Scalar) DNDarray
        x_ht_0d = ht.array(10)
        x_ht_0d[()] = 99
        self.assertEqual(x_ht_0d.item(), 99)

        # Case 2: N-D local DNDarray
        arr_ht_local = ht.ones((5, 2), split=None)

        # Test [...]
        arr_ht_local[...] = 99
        self.assertTrue(ht.all(arr_ht_local == 99).item())

        # Test [()]
        arr_ht_local[()] = 100
        self.assertTrue(ht.all(arr_ht_local == 100).item())

        # Case 3: N-D split DNDarray
        arr_ht_split = ht.ones((5, 2), split=0)

        # Test [...]
        arr_ht_split[...] = 99
        self.assertTrue(ht.all(arr_ht_split == 99).item())

        # Test [()]
        arr_ht_split[()] = 100
        self.assertTrue(ht.all(arr_ht_split == 100).item())
    def test_to_device(self):
        cpu_array = ht.ones([4,4], device='cpu')
        array_cpu = cpu_array.to_device(ht.cpu)
        self.assertIs(array_cpu, cpu_array)

        if hasattr(ht, 'gpu'):
            array_gpu = cpu_array.to_device(ht.gpu)
            self.assertTrue(array_gpu.device, ht.gpu)
            gpu_array = ht.ones([4,4], device='gpu')
            array_gpu = gpu_array.to_device(ht.gpu)
            self.assertIs(array_gpu, gpu_array)
            array_cpu = gpu_array.to_device(ht.cpu)
            self.assertTrue(array_cpu.device, ht.cpu)

        with self.assertRaises(ValueError):
            cpu_array.to_device("cpu", stream=0)

    def test_iter(self):
        arr = ht.array(1)

        with self.assertRaises(TypeError):
            for _ in arr: pass


        arr = ht.random.randn(10, 10, 10, split=0)

        with self.assertRaises(RuntimeError):
            for _ in arr: pass


        arr = ht.random.randn(10, 10, 10, 10)
        arr_torch = ht.resplit(arr, None).larray

        comm = arr.comm
        rank = comm.rank

        for split in range(1, arr.ndim):
            arr = arr.resplit_(split)

            _, _, slices = arr.comm.chunk(arr.shape, split, rank)

            for row, data in enumerate(arr):
                expected_tensor = arr_torch[row][slices[1:]]
                self.assertEqual(expected_tensor.shape, tuple(data.larray.shape))
                self.assertTrue(torch.isclose(expected_tensor, data.larray).all())
