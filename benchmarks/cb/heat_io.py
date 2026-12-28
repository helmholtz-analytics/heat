# flake8: noqa
# NOTE: this module is deliberately not called `io.py`: a local `io` module cannot be imported
# from `main.py`, because Python's standard library `io` module is always already loaded.
import os
import shutil
import tempfile

import heat as ht
from perun import monitor

# The number of rows (10080) is divisible by all common process counts (1-10, 12, 14, 16, ...).
# This keeps the split-axis chunks of `ht.save_zarr` aligned with the local chunks of each process
# (otherwise the zarr chunk size along the split axis falls back to 1).
N_ROWS = 10080
N_COLS = 1000  # binary formats: 10080 x 1000 float32 ~ 40 MB
N_COLS_CSV = 100  # CSV is a text format with per-row writes, use a smaller array

DATASET = "data"


@monitor()
def save_hdf5_split_0(data, path):
    ht.save_hdf5(data, path, DATASET, mode="w")


@monitor()
def load_hdf5_split_0(path):
    a = ht.load_hdf5(path, DATASET, split=0)


@monitor()
def save_netcdf_split_0(data, path):
    ht.save_netcdf(data, path, DATASET, mode="w")


@monitor()
def load_netcdf_split_0(path):
    a = ht.load_netcdf(path, DATASET, split=0)


@monitor()
def save_zarr_split_0(data, path):
    ht.save_zarr(data, path, overwrite=True)


@monitor()
def load_zarr_split_0(path):
    a = ht.load_zarr(path, split=0)


@monitor()
def save_csv_split_0(data, path):
    ht.save_csv(data, path, sep=",")


@monitor()
def load_csv_split_0(path):
    a = ht.load_csv(path, sep=",", split=0)


def _make_shared_tmpdir():
    # All processes must write to / read from the same files (collective parallel I/O), hence one
    # directory is created by rank 0 and shared with all other processes. It is created in the
    # current working directory, which (unlike /tmp) is usually on a file system shared between nodes.
    comm = ht.MPI_WORLD
    path = None
    if comm.rank == 0:
        path = tempfile.mkdtemp(prefix="heat_io_bench_", dir=os.getcwd())
    return comm.bcast(path, root=0)


def _remove_shared_tmpdir(path):
    comm = ht.MPI_WORLD
    comm.Barrier()
    if comm.rank == 0:
        shutil.rmtree(path, ignore_errors=True)
    comm.Barrier()


def run_io_benchmarks():
    comm = ht.MPI_WORLD
    tmpdir = _make_shared_tmpdir()

    try:
        data = ht.random.randn(N_ROWS, N_COLS, split=0, dtype=ht.float32)

        # each backend is only benchmarked if the optional dependency is installed;
        # the `supports_*` checks evaluate identically on all processes
        if ht.io.supports_hdf5():
            path = os.path.join(tmpdir, "data.h5")
            comm.Barrier()
            save_hdf5_split_0(data, path)
            # make sure the file is fully written by all processes before it is read
            comm.Barrier()
            load_hdf5_split_0(path)
        elif comm.rank == 0:
            print("h5py not available, skipping HDF5 benchmarks")

        if ht.io.supports_netcdf():
            path = os.path.join(tmpdir, "data.nc")
            comm.Barrier()
            save_netcdf_split_0(data, path)
            comm.Barrier()
            load_netcdf_split_0(path)
        elif comm.rank == 0:
            print("netCDF4 not available, skipping netCDF benchmarks")

        if ht.io.supports_zarr():
            path = os.path.join(tmpdir, "data.zarr")
            comm.Barrier()
            save_zarr_split_0(data, path)
            comm.Barrier()
            load_zarr_split_0(path)
        elif comm.rank == 0:
            print("zarr not available, skipping Zarr benchmarks")

        del data

        # CSV support has no optional dependency (MPI-IO via mpi4py)
        data = ht.random.randn(N_ROWS, N_COLS_CSV, split=0, dtype=ht.float32)
        path = os.path.join(tmpdir, "data.csv")
        comm.Barrier()
        save_csv_split_0(data, path)
        comm.Barrier()
        load_csv_split_0(path)

        del data
    except BaseException:
        # No collective cleanup on failure: if only some processes raised, the others never reach
        # a matching Barrier and the job would deadlock. Remove the directory without
        # synchronization and let the exception terminate the MPI job. (If only a rank != 0
        # failed, the directory may be left behind.)
        if comm.rank == 0:
            shutil.rmtree(tmpdir, ignore_errors=True)
        raise
    else:
        _remove_shared_tmpdir(tmpdir)
