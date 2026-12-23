# Parallel I/O in Heat

`heat.core.io` reads files into distributed `DNDarray`s and writes them back, one slab per process. This guide is for developers who maintain the package or add a file format. It covers the public functions, how the package is laid out, the format registry, the optional dependencies, the patterns that keep every call collective, and the rules a new format must follow.

Read the *Core design rule* in `ARCHITECTURE.md` first. Heat assumes arrays with 10⁹ or more elements, so a loader or saver must never gather the raw data onto one process.

---

## Public surface

| Name | What it does |
| :--- | :--- |
| `ht.load(path, *args, **kwargs)` | Picks the format from the file extension and calls that format's loader, passing all arguments through unchanged. |
| `ht.save(data, path, *args, **kwargs)`, `DNDarray.save(path, ...)` | Picks the format from the file extension and calls that format's saver. |
| `ht.load_csv`, `ht.save_csv` | CSV. Always available. |
| `ht.load_hdf5`, `ht.save_hdf5` | HDF5. Exported as `ht.*` only when `h5py` is installed. |
| `ht.load_netcdf`, `ht.save_netcdf` | netCDF4. Exported as `ht.*` only when `netCDF4` is installed. |
| `ht.load_zarr`, `ht.save_zarr` | Zarr. Exported as `ht.*` only when `zarr` is installed. |
| `ht.load_npy_from_path` | Loads every `.npy` file in a directory. Always available. |
| `ht.load_csv_from_folder` | Loads every `.csv` file in a directory. Exported only when `pandas` is installed. |
| `ht.load_multiple_hdf5` | Loads every `.h5`/`.hdf5` file in a directory. Exported only when `h5py` is installed. |
| `DNDarray.save_csv`, `save_hdf5`, `save_netcdf`, `save_zarr` | Each is the format's saver itself, bound as a method, so the array is passed as its first argument. A method exists only when the format has no dependency or its dependency is installed. `DNDarray.save is ht.save`. |
| `ht.io.supports(name)` | Takes a format name (`"hdf5"`) or a dependency's import name (`"h5py"`). Returns `True` if the format can be used, or the dependency can be imported. Raises `ValueError` for any other name. |
| `ht.io.available_formats()` | Returns `{format name: supports(name)}` for every registered format. |
| `ht.io.register_format(name, extensions, dependency=None, loader=None, saver=None)` | Registers a format and returns its `FormatSpec`. |
| `ht.io.registered_formats()`, `ht.io.registered_extensions()` | Return a copy of the registry, and the set of extensions it claims. |
| `ht.supports_hdf5()`, `supports_netcdf()`, `supports_zarr()`, `supports_pandas()` | Deprecated. Each emits a `DeprecationWarning` and returns `ht.io.supports("<name>")`, so it returns `False` when the package is installed but fails to import. |

Registry rules:

- Extensions include the leading dot and are matched case-insensitively.
- Before the lookup, a path is normalized with `os.path.normpath`, so a trailing slash is ignored (`"store.zarr/"` resolves to Zarr).
- Registering an extension that another format already claims raises `ValueError`.
- Registering a name again replaces its `FormatSpec`. If the new spec has a saver and its dependency is installed, `DNDarray.save_<name>` is rebound to that saver. Otherwise the method bound by the previous registration is removed.
- A `loader` or `saver` of `None` means the format does not support that direction. It does not mean the dependency is missing.
- The three folder loaders are not registered. They take a directory, so there is no extension to dispatch on.

---

## Package layout

```mermaid
flowchart TD
    core["heat/core/__init__.py"] -->|"from .io import *"| init["io/__init__.py<br/>star-imports each format's __all__"]
    init --> iopy["io/io.py<br/>load, save, DNDarray.save"]
    init --> fmt["format modules<br/>csv.py, hdf5.py, netcdf.py, zarr.py"]
    init --> npy["npy.py<br/>load_npy_from_path"]
    iopy -->|"handler_for_path"| reg["io/_registry.py<br/>FormatSpec, register_format, supports"]
    fmt -->|"register_format at import"| reg
    reg -->|"binds save_name"| dnd["core/dndarray.py<br/>DNDarray"]
    reg --> cfg["core/_config.py<br/>OPTIONAL_DEPENDENCIES, is_installed,<br/>optional_import, require_dependency"]
    fmt --> cfg
    fmt --> utils["io/utils.py<br/>sanitize_load_args, sanitize_save_args,<br/>collective_errors, serialized_writes,<br/>propagate_failure, warn_serial_io,<br/>compose_slices, write_slices,<br/>split_file_indices, load_from_folder"]
    npy --> utils
    fmt --> libs["h5py, netCDF4, zarr, pandas,<br/>MPI.File for CSV"]
```

| Module | Responsibility |
| :--- | :--- |
| `io/__init__.py` | Imports the format modules, star-imports their `__all__`, and re-exports the registry API. Its own `__all__` is the union of the format modules' `__all__`, plus `load`, `save` and `load_npy_from_path`. |
| `io/io.py` | Holds `load` and `save`, which check that `path` is a `str` and dispatch through the registry. Also sets `DNDarray.save = save`. |
| `io/_registry.py` | Holds `FormatSpec`, the registry itself, and the extension lookup (`handler_for_path`). Also `supports`, `available_formats`, and the binding of `DNDarray.save_<name>`. |
| `io/utils.py` | Helpers shared by every format: argument sanitation, the collective error patterns, the serial-I/O warning, slice arithmetic (`compose_slices`, `write_slices`), file distribution (`split_file_indices`) and the generic folder loader. |
| `csv.py`, `hdf5.py`, `netcdf.py`, `zarr.py` | One module per format. Each defines its functions unconditionally, lists them in `__all__` only when `is_installed(<dependency>)` is true, and calls `register_format(...)` at the bottom of the module. |
| `npy.py` | `load_npy_from_path`, a thin wrapper around `utils.load_from_folder`. |
| `core/_config.py` | Holds `OPTIONAL_DEPENDENCIES` (import name mapped to the `pyproject` extra that installs it), the presence and import checks, and the cached capability probes `hdf5_has_mpi()` and `netcdf_has_parallel()`. |

---

## Dispatch: `ht.load` and `ht.save`

```mermaid
sequenceDiagram
    participant C as Caller on every rank
    participant IO as io.load
    participant R as _registry
    participant CFG as _config
    participant F as Format loader
    C->>IO: ht.load(path, ...)
    alt path is not a str
        IO-->>C: TypeError
    end
    IO->>R: handler_for_path(path, load)
    Note over R: normpath, splitext, lower-case
    alt no format claims the extension
        R-->>C: ValueError, unsupported file extension
    end
    R->>CFG: require_dependency(spec.dependency)
    alt dependency missing or fails to import
        CFG-->>C: RuntimeError with pip install hint
    end
    alt spec.loader is None
        R-->>C: ValueError, format does not support loading
    end
    R-->>IO: spec.loader
    IO->>F: loader(path, ...)
    F-->>C: DNDarray
```

`ht.save` and `DNDarray.save` take the same path with `direction="save"` and call `spec.saver(data, path, ...)`. The format functions themselves accept any path. Only `ht.load` and `ht.save` look at the extension, so `ht.save_zarr(x, "out.store")` is valid.

---

## Optional dependencies

```mermaid
flowchart TD
    imp["import heat"] --> mod["format module is imported"]
    mod --> inst{"is_installed(dep)<br/>find_spec only, no import"}
    inst -->|"True"| exp["functions listed in __all__<br/>and star-imported into ht"]
    inst -->|"False"| noexp["functions defined but not exported<br/>ht.load_hdf5 does not exist"]
    mod --> regf["register_format(..., dependency=dep)<br/>always runs"]
    regf --> bind{"saver given and<br/>is_installed(dep)"}
    bind -->|"True"| meth["DNDarray.save_name bound"]
    callf["format function or ht.load/ht.save"] --> req["require_dependency(dep)"]
    req --> cache{"_import_optional(dep)<br/>lru_cache, error captured"}
    cache -->|"module"| run["continue with the module"]
    cache -->|"absent or import error"| rterr["RuntimeError<br/>pip install heat[extra]"]
    sup["ht.io.supports(name)"] --> kind{"registered format?"}
    kind -->|"yes"| sfmt["handler present and<br/>optional_import(dep) is not None"]
    kind -->|"optional dependency"| sdep["optional_import(name) is not None"]
    kind -->|"neither"| verr["ValueError"]
```

- **`is_installed(name)`** is a cheap presence check based on `importlib.util.find_spec`. It is cached and never imports the package, so `import heat` does not pay for h5py, netCDF4, zarr or pandas. It only decides what is exported.
- **`optional_import(name)` and `require_dependency(name)`** import the package on first use and cache the result, either the module or the error message. A broken installation, such as an ABI mismatch, therefore affects only that one format. `require_dependency` raises `RuntimeError`, and its message names the `pyproject` extra from `OPTIONAL_DEPENDENCIES`.
- **A package can be installed but broken.** Then `is_installed` is true, so the functions are exported, but calling one raises `RuntimeError`, and `supports()` returns `False`.
- **Every function that needs a dependency calls `require_dependency` before it touches the library,** so calling it directly, without dispatch, fails with the same `RuntimeError`.

---

## Format support matrix

The columns are the formats and the rows are the features. "Slab" means the part of the array a rank holds: for a load, what `comm.chunk(gshape, split)` assigns to it; for a save, its shard as given by `counts_displs()`, which need not be balanced.

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:63473ee24bf5dd6a2208cb42414063984f983f8f6a94b2b5ea168b9915bf6aea -->

| | CSV | HDF5 | netCDF4 | Zarr | `.npy` folder |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Extensions** | `.csv` | `.h5`, `.hdf5` | `.nc`, `.nc4` | `.zarr` | none (directory, not registered) |
| **Dependency / extra** | none. `pandas` / `heat[pandas]` only for `load_csv_from_folder` | `h5py` / `heat[hdf5]` | `netCDF4` / `heat[netcdf]` | `zarr>=3.0` / `heat[zarr]` | none (NumPy) |
| **Load** | `load_csv` | `load_hdf5` | `load_netcdf` | `load_zarr` | `load_npy_from_path` |
| **Save** | `save_csv` | `save_hdf5` | `save_netcdf` | `save_zarr` | none |
| **Parallel read** | `split=0`: each rank reads its own byte range plus the byte before it, and parses the lines that start there, up to the first line start of the next rank that has one. The result is rebalanced. `split=None` or `1`: every rank parses the whole file; with `1` it keeps only its own columns. | Each rank reads its own slab of the (sliced) dataset. Reads are independent, so no MPI driver is needed. | Collective open with `parallel=True` if netCDF4 was built with parallel support. Otherwise each rank opens the file independently. Either way each rank reads only its own slab. | Single array: each rank reads only its region of the (sliced) array. Wildcard `variable`: whole arrays are distributed over the ranks like files (`split_file_indices`), concatenated along `split`, and the result is rebalanced. | Each rank reads whole files. |
| **Parallel write** | MPI-IO: every rank calls `Write_at` at precomputed byte offsets. Unsplit data: rank 0 writes. | With MPI-enabled h5py (`driver="mpio"`). | With parallel netCDF4 (`parallel=True`). | Split data: every rank writes its slab. Chunks are aligned to rank boundaries, so no two ranks share a chunk. Unsplit data: rank 0 writes. | n/a |
| **Serial fallback** | not needed | Split data: `serialized_writes`. Unsplit data: rank 0 writes inside `collective_errors`. | `serialized_writes`. Unsplit data: only rank 0 writes, inside the ring. | not needed | n/a |
| **`slices`** | no | `slices`: one `slice` or `None` per leading axis, step 1 only. More entries than dimensions raise `ValueError`. | Load: no. Save: `file_slices` chooses the region of the variable that is written. | `slices`: a slice, or one `slice` or `None` per leading axis, positive steps only. More entries than dimensions raise `ValueError`. Not combinable with a wildcard. | no |
| **`dtype` (default)** | Load: `ht.float32`. Save: values are formatted according to `data.dtype` (integer or floating). | Load: `None`, i.e. the dataset's dtype. Save: `None`, i.e. `data.dtype`; also accepts a heat type, a `torch.dtype` or a string, passed to h5py by name. | Load: `ht.float32`. Save: always `data.dtype`. | Load: `None`, i.e. the stored dtype (wildcard: inferred from the arrays read). Save: always `data.dtype`. | `ht.int32` |
| **Default `split`** | `None` | `None` | `None` | `None` | `0` |
| **Supported `split`** | `None`, `0`, `1` (no negative axes). Saving supports only 1-D and 2-D data. | `None` or any axis, including negative ones | `None` or any axis, including negative ones | `None` or any axis, including negative ones. A wildcard needs an `int`. | Any axis. `None` only on one process. |
| **Modes / append** | `truncate=True` overwrites the file. There is no append. | `mode`: `"w"` (default), `"a"` or `"r+"` | `mode`: `"w"` (default), `"a"` or `"r+"`. `is_unlimited` and `file_slices` allow appending along unlimited dimensions. | `overwrite=False`: an existing path raises `RuntimeError`. | n/a |
| **`DNDarray` method** | `save_csv` | `save_hdf5` | `save_netcdf` | `save_zarr` | none |

<!-- /coderabbit-ai-generated:v1 -->

---

## Folder loaders

| | `load_npy_from_path` | `load_csv_from_folder` | `load_multiple_hdf5` |
| :--- | :--- | :--- | :--- |
| **Dependency** | none | `pandas` (`pandas.read_csv`, then an optional `func(frame)`) | `h5py` |
| **Files** | `*.npy` | `*.csv` | suffix `.h5` or `.hdf5`, case-insensitive |
| **Order** | sorted by file name | sorted by file name | `sorted()`, or `sorting_func(list[Path])` |
| **Unit of distribution** | Whole files (`split_file_indices`). Each rank gets a contiguous block of files, and the first `n_files % p` ranks get one extra. | Whole files, distributed the same way | Rows. Each rank takes its balanced row range of the concatenated array (`comm.chunk`) and reads it from the files whose row interval overlaps that range. |
| **`split`** | Default `0`. Any axis to concatenate along. `None` flattens, and only works on one process. | same as `.npy` | Always `0`. There is no `split` parameter. |
| **Shapes** | All files agree on every axis except `split`. | same as `.npy`, after `func` | All files have the same `ndim` and agree on every axis except axis 0. |
| **`dtype` default** | `ht.int32` | `ht.int32` | `None`: the largest item size across the files, with a warning |
| **Process count** | Needs `n_files >= p`, otherwise `RuntimeError`. No matching file raises `ValueError`. | same as `.npy` | Any number of processes. Ranks beyond the number of rows get empty shards. |
| **Result balance** | Not rebalanced: `lshape` follows the file sizes. | Not rebalanced | Balanced |
| **Metadata** | Only the `lshape` exchange of `factories.array`, which is O(p) | same as `.npy` | Every rank opens every file to read its shape and dtype. That is O(files) metadata and no data. |
| **Failure propagation** | Listing, distribution and reading run inside `collective_errors`. | same as `.npy` | The metadata pass (directory check, listing, sorting, the empty-folder check, and every file's shape and dtype) and the reads each run inside `collective_errors`. |

`load_multiple_hdf5` does not use `load_from_folder`, because it distributes rows rather than files. This gives a balanced result whatever the file sizes, and it removes the limit on the number of processes. The cost is that every rank opens every file for its metadata.

---

## Argument conventions

| Argument | Convention |
| :--- | :--- |
| `path` | Loaders take it first. Savers take the array first and `path` second (the array parameter is `data`, except `dndarray` in `save_zarr`). It must be a `str`, otherwise `TypeError`; `load_multiple_hdf5` takes `folder` and also accepts a `pathlib.Path`. Format functions accept any extension. |
| `dataset` / `variable` | The name inside the file. It comes right after `path`, so `ht.load(path, "DATA")` and `ht.save(x, path, "DATA")` work positionally. `load_zarr` takes `variable=None` to mean the store is a single array. |
| `split` | `None` or an `int`, otherwise `TypeError`. Negative axes are normalized by `sanitize_axis`, except in `load_csv`, which only accepts `None`, `0` and `1`. Single-file loaders default to `None`, `load_npy_from_path` and `load_csv_from_folder` to `0`. |
| `device` | `str`, `Device` or `None`, passed through `devices.sanitize_device`. `None` means the global default device. Savers use `data.device`. |
| `comm` | `Communication` or `None`, passed through `sanitize_comm`. `None` means the global default communicator. Savers always use `data.comm`; `save_csv` keeps a `comm` parameter only for compatibility. |
| `dtype` | Anything `types.canonical_heat_type` accepts. The defaults differ by format; see the matrix. In `load_zarr`, `dtype=None` is an explicit keyword after `slices`, so positional calls keep working. |
| `mode` | `"w"`, `"a"` or `"r+"`, checked against `utils.VALID_WRITE_MODES` by `sanitize_save_args`. Anything else raises `ValueError`. |
| `**kwargs` | Passed to the library: `save_hdf5` to `h5py.Group.create_dataset`, `save_netcdf` to `netCDF4.Dataset.createVariable`, `load_zarr` to `zarr.open_array` (single array only), and `save_zarr` to both `zarr.create` and `zarr.open`. `ht.load` and `ht.save` pass `*args` and `**kwargs` through unchanged. |

Loaders validate these arguments with `sanitize_load_args(path, split, device, comm) -> (device, comm)`. The exception is `load_multiple_hdf5`, which accepts a `Path` and calls `sanitize_device` and `sanitize_comm` itself. Savers validate with `sanitize_save_args(data, path, mode=None)`; `save_csv` and `save_zarr` have no `mode` and pass none. Format-specific arguments such as `dataset`, `sep`, `header_lines` or `func` are checked in the function itself.

---

## Errors

| Exception | Raised when |
| :--- | :--- |
| `TypeError` | `path` is not a `str`; `split` is neither `None` nor an `int`; `data` is not a `DNDarray`; `dataset` or `variable` is not a `str`; CSV `sep`, `header_lines` or netCDF `dimension_names` has the wrong type; Zarr `slices` has the wrong type; `func` or `sorting_func` is not callable. |
| `ValueError` | `ht.load` or `ht.save` gets an unknown extension, or a format that does not support that direction. Also: an invalid `mode`; a `split` the format does not support (CSV outside `None`/`0`/`1`, `None` in a folder loader on more than one process, a Zarr wildcard without `split`, an axis out of range); an HDF5 slice with step ≠ 1; more HDF5 or Zarr `slices` than dimensions; a negative CSV `header_lines`, or a CSV line with a different number of values than the others; a folder with no matching files, or a `load_multiple_hdf5` `folder` that is not a directory; a mismatch in netCDF `dimension_names` or in `load_multiple_hdf5` shapes. |
| `RuntimeError` | An optional dependency is missing or fails to import. Also: more processes than files in `load_npy_from_path` or `load_csv_from_folder`; `save_zarr` to an existing path without `overwrite=True`; a peer's exception could not be unpickled (see below). |
| `FileNotFoundError` | A Zarr wildcard matches no array. Otherwise missing or unreadable files surface as the library's `OSError` subclasses, and a missing dataset or variable as the library's own error (`KeyError` from h5py, `IndexError` from netCDF4), on every rank. |
| `NotImplementedError` | Zarr `slices` combined with a wildcard `variable`. |

**Every load and save is collective.** All processes of `comm` (for savers, `data.comm`) must call the function with the same arguments, even when only rank 0 writes. Validating arguments needs no communication, because the arguments are the same on every rank, so every rank raises the same error. A failure in work that can differ between ranks, such as file-system access, parsing or library calls, runs inside `collective_errors` or `serialized_writes` (see below), so it is raised again on every rank. The rank that failed raises its original exception. The other ranks raise an unpickled copy of it, of the same type and with the same `args`, to which the note `"raised by process rank r"` is added (`add_note`). If the exception cannot be pickled, they raise a `RuntimeError` that names the rank and carries the type name and message of the original. When several ranks fail, the highest failing rank's exception is the one raised.

---

## Collective patterns

### Parallel write

This is the pattern for libraries built with MPI-IO (h5py with `mpio`, netCDF4 with `parallel=True`).

```mermaid
sequenceDiagram
    participant R0 as Rank 0
    participant R1 as Rank 1
    participant Rp as Rank p-1
    participant FS as Parallel file system
    Note over R0,Rp: write_slices gives each rank its region, no communication
    R0->>FS: open collectively with comm=data.comm.handle
    R1->>FS: open collectively
    Rp->>FS: open collectively
    Note over R0,FS: create the dataset or variable collectively, metadata only
    par every rank writes only its own slab
        R0->>FS: write larray.cpu().numpy() at slab 0
    and
        R1->>FS: write larray.cpu().numpy() at slab 1
    and
        Rp->>FS: write larray.cpu().numpy() at slab p-1
    end
    R0->>FS: close, collective
    Note over R0,Rp: collective_errors: allreduce of the failure flag
```

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:e034bfe9bb450cd452ccffa8e1d645c97033276320ac73563ce3e69735e3d2a2 -->

Each rank's region comes from `utils.write_slices(data)`. For split data that is the rank's own shard, taken from `counts_displs()`, so unbalanced arrays are written as they are, without rebalancing. For unsplit data every rank holds a full copy and writes only its axis-0 chunk (`comm.chunk(gshape, 0)`), so the write is still spread over the ranks. Parallel `save_hdf5` and `save_netcdf` use it for data with a shard axis, and their serial branches use it for split data; in the serial branches, unsplit data is written whole by rank 0. In parallel `save_hdf5` and `save_netcdf` the whole block, from the open to the close, runs inside `collective_errors`. Zarr and CSV have no collective open. In `save_zarr`, rank 0 creates the store with chunk boundaries aligned to the slabs, inside `collective_errors`. Then every rank opens the store with `"r+"` and writes its slab, again inside `collective_errors`. In `save_csv`, every rank computes the field width and byte offset using local values and shared metadata. Rank 0 then truncates an existing file (if `truncate=True`) inside `collective_errors` before the ranks open the file with the collective `MPI.File.Open`. Inside one `collective_errors` block, rank 0 writes the header, and every rank formats and writes its rows with `Write_at` in batches of `_BATCH_ROWS` rows, so the formatted text never takes more memory than one batch. The file is closed in a `finally`, so every rank reaches the collective `Close` even after a failure.

<!-- /coderabbit-ai-generated:v1 -->

### Serialized writes: `serialized_writes(comm)`

This is the pattern for library builds without parallel I/O. A token travels around the ring, so the processes write one at a time, in rank order.

```mermaid
sequenceDiagram
    participant R0 as Rank 0
    participant R1 as Rank 1
    participant RL as Rank p-1
    Note over R0: enter, no recv, yields True
    R0->>R0: open with the user mode, create, write own slab
    R0->>R1: send token, tag _TOKEN_TAG
    Note over R1: enter, recv from rank 0 only
    R1->>R1: if token ok, open with r+ and write own slab
    R1->>RL: send token, first failure or 0
    Note over RL: enter, recv from rank p-2 only
    RL->>RL: if token ok, open with r+ and write own slab
    RL->>R0: send token, wraps around the ring
    Note over R0: recv from rank p-1 only
    Note over R0,RL: propagate_failure: allreduce MAX of failure flags, bcast from the failing rank, all raise
```

- **Token handling.** Every rank above 0 receives the token with `recv(source=rank - 1, tag=_TOKEN_TAG)`. A message from another rank, or with another tag, is never mistaken for the token. Each `send` is blocking, so no request is left pending.
- **The yielded value.** The context manager yields `True` unless a predecessor failed. The body must then skip its write but still leave the block.
- **Choosing the mode.** The body picks the file mode itself: `mode if comm.rank == 0 else "r+"`. Rank 0 runs first, so it is the one that creates or truncates the file.
- **Catching failures.** An exception in the body is caught and recorded in the token, and the context manager raises it on every rank after the ring has closed.
- **Unsplit data.** HDF5 skips the ring and has rank 0 write inside `collective_errors`. netCDF keeps the ring, but only rank 0 writes.
- **The warning.** Savers that fall back to this pattern call `warn_serial_io(library)`. It is cached and warns once per library, on rank 0 only. Loaders never warn, because each rank reads its own slab independently.

### Error propagation: `collective_errors(comm)`

```mermaid
sequenceDiagram
    participant R0 as Rank 0
    participant R1 as Rank 1
    participant R2 as Rank 2
    R0->>R0: local work succeeds, flag 0
    R1->>R1: local work raises, flag 2 is rank plus 1
    R2->>R2: local work succeeds, flag 0
    Note over R0,R2: allreduce MAX of the flags gives 2, so the root is rank 1
    R1->>R0: bcast pickled exception and diagnostic
    R1->>R2: bcast pickled exception and diagnostic
    R1->>R1: raise the original exception
    R0->>R0: raise the copy, with the note raised by process rank 1
    R2->>R2: raise the copy
    Note over R0,R2: if every flag is 0, the allreduce returns 0 and all ranks continue
```

`collective_errors` is a context manager around `propagate_failure(comm, failed, error)`. If the body raised, it calls `propagate_failure(comm, comm.rank + 1, error)`; otherwise `propagate_failure(comm, 0)`. Either way the call costs one `allreduce`, plus one `bcast` when something failed. Every rank must enter the block. The block cannot rescue a rank that is stuck inside a collective call of the library itself, such as a collective open or dataset creation in which a peer never took part. So keep any check that can differ between ranks out of library collectives, and inside a `collective_errors` block that comes before them.

---

## Invariants for contributors

1. **Every call is collective.** Every public loader and saver, and therefore `ht.load` and `ht.save`, is called by all ranks of the communicator with identical arguments. Ranks that write nothing still take part in error propagation and in the token ring.
2. **No gathering of raw distributed data.** Each rank reads and writes only its own slab: `comm.chunk` for an array that is being loaded, `data.counts_displs()` or `utils.write_slices(data)` for an existing array. Processes exchange only O(p) metadata: failure flags, offsets, shapes and dtypes, column counts, and first-line offsets. Never call `.numpy()`, `resplit(None)` or `Allgather` on the data inside a loader or saver. Two cases are not gathers. A load with `split=None` asks for a replicated result, so every rank reads the whole file. And rebalancing a loaded array with `balance_()` moves data between neighbouring ranks.
3. **Empty and unbalanced shards.** An existing array need not be balanced, so take the local region of `data` from `counts_displs()` or `write_slices(data)`, never from `comm.chunk`, which assumes a balanced distribution. `comm.chunk` gives a rank zero rows when `shape[split] < comm.size`. Allocate `torch.empty(local_shape, ...)` for such a rank instead of reading. Never index the first element of a local list of lines, files or rows. Test with 3 and 5 processes.
4. **Errors are propagated before the next collective.** Wrap all work that can fail differently on different ranks in `collective_errors`, or in `serialized_writes` for token rings. Otherwise the ranks that succeeded wait forever in the next `Bcast`, `Allreduce`, `Barrier` or collective open. Validation that depends only on the arguments can run before that, without communication.
5. **Sanitize comm and device.** Loaders call `sanitize_load_args` (only `load_multiple_hdf5` sanitizes by hand, because it accepts a `Path`) and use the returned `comm` and `device` both for `comm.chunk` and to build the `DNDarray`. They create tensors on `device.torch_device`. Savers use `data.comm` and validate with `sanitize_save_args`.
6. **Write host memory.** Pass `data.larray.cpu().numpy()` to the library. h5py, netCDF4, zarr and `MPI.File` cannot read GPU tensors, and the copy is only the local slab.
7. **Serial fallback semantics.** The cached probes `hdf5_has_mpi()` and `netcdf_has_parallel()` choose between parallel and serialized writes. The serialized result must be identical to the parallel one. Rank 0 opens the file with the user's `mode` and the other ranks with `"r+"`. After a failure no later rank writes, and every rank raises.
8. **No nested helpers.** Shared steps, such as writing the local slab or creating a variable, belong in private module-level functions and not in closures.

---

## Adding a new format

The example adds a format `myformat`, with extension `.myf`, backed by a fictional library `mylib`. Assume `mylib` has an h5py-like API: `mylib.File(path, mode)`, `handle[name]` with NumPy-style slicing, and `handle.create_array(name, shape, dtype, **kwargs)`. Assume also that it has no parallel I/O support.

**1. Create `heat/core/io/myformat.py`.** Define the functions at module level, gate `__all__` on `is_installed`, call `require_dependency` inside every function, and register the format at the bottom of the module.

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:4ce157c426b8bfc554a9668320a949f5339eef1c8b9632b627ac885bcd955f1d -->

```python
"""Reading and writing Heat arrays in the MyFormat format."""

from __future__ import annotations

from types import EllipsisType
from typing import Any, Optional, Type, Union, Tuple

import torch

from .. import types
from .._config import is_installed, require_dependency
from ..communication import Communication
from ..devices import Device
from ..dndarray import DNDarray
from ..stride_tricks import sanitize_axis
from ..types import datatype
from ._registry import register_format
from .utils import (
    collective_errors,
    sanitize_load_args,
    sanitize_save_args,
    serialized_writes,
    warn_serial_io,
    write_slices,
)

__all__ = ["load_myformat", "save_myformat"] if is_installed("mylib") else []

#: File extensions handled by this module.
EXTENSIONS = frozenset([".myf"])


def load_myformat(
    path: str,
    variable: str,
    dtype: Optional[Type[datatype]] = None,
    split: Optional[int] = None,
    device: Optional[Union[str, Device]] = None,
    comm: Optional[Communication] = None,
) -> DNDarray:
    """
    Loads a variable from a MyFormat file.

    Parameters
    ----------
    path : str
        Path to the file to be read.
    variable : str
        Name of the variable to be read.
    dtype : datatype, optional
        Data type of the resulting array, defaults to the stored data type.
    split : int or None, optional
        The axis along which the data is distributed among the processes.
    device : str or Device, optional
        The device id on which to place the data, defaults to globally set default device.
    comm : Communication, optional
        The communication to use for the data distribution, defaults to global default.

    Returns
    -------
    DNDarray
        The data read from the variable.

    Raises
    ------
    TypeError
        If any of the input parameters are not of correct type.
    RuntimeError
        If mylib is not available.
    """
    mylib = require_dependency("mylib")
    device, comm = sanitize_load_args(path, split, device, comm)
    if not isinstance(variable, str):
        raise TypeError(f"variable must be str, not {type(variable)}")

    # file-system work can fail on one rank only: raise it on all of them
    with collective_errors(comm):
        with mylib.File(path, "r") as handle:
            source = handle[variable]
            gshape = tuple(source.shape)
            split = sanitize_axis(gshape, split)
            dtype = types.canonical_heat_type(source.dtype if dtype is None else dtype)
            _, local_shape, local_slices = comm.chunk(gshape, split)
            torch_kwargs = {"dtype": dtype.torch_type(), "device": device.torch_device}
            if split is not None and local_shape[split] == 0:
                # more processes than elements along `split`: nothing to read
                local = torch.empty(local_shape, **torch_kwargs)
            else:
                # read this process' slab only
                local = torch.as_tensor(source[local_slices], **torch_kwargs)

    return DNDarray(local, gshape, dtype, split, device, comm, balanced=True)


def _write_slab(
    mylib: Any, data: DNDarray, path: str, variable: str, mode: str,
    key: Tuple[slice, ...] | EllipsisType, **kwargs: Any
) -> None:
    """
    Writes this process' slab of ``data`` to ``variable``; rank 0 creates the variable.

    Parameters
    ----------
    mylib : module
        The imported mylib package.
    data : DNDarray
        The data to be saved.
    path : str
        Path to the file to be written.
    variable : str
        Name of the variable the data is saved to.
    mode : str
        File access mode used by rank 0; the other ranks open the file with ``"r+"``.
    key : tuple of slice or Ellipsis
        The local shard selection, or the entire array for replicated data.
    **kwargs : Any
        Additional arguments passed to ``mylib.File.create_array``.
    """
    rank = data.comm.rank
    with mylib.File(path, mode if rank == 0 else "r+") as handle:
        if rank == 0:
            target = handle.create_array(variable, data.gshape, data.dtype.char(), **kwargs)
        else:
            target = handle[variable]
        if data.larray.numel() > 0:  # empty shards have nothing to write
            target[key] = data.larray.cpu().numpy()


def save_myformat(
    data: DNDarray, path: str, variable: str, mode: str = "w", **kwargs: Any
) -> None:
    """
    Saves ``data`` to a MyFormat file, one process after another.

    Parameters
    ----------
    data : DNDarray
        The data to be saved on disk.
    path : str
        Path to the file to be written.
    variable : str
        Name of the variable the data is saved to.
    mode : str, optional
        File access mode, one of ``'w'``, ``'a'``, ``'r+'``.
    **kwargs : Any
        Additional arguments passed to ``mylib.File.create_array``.

    Raises
    ------
    TypeError
        If any of the input parameters are not of correct type.
    ValueError
        If the access mode is not understood.
    RuntimeError
        If mylib is not available.
    """
    mylib = require_dependency("mylib")
    sanitize_save_args(data, path, mode)
    if not isinstance(variable, str):
        raise TypeError(f"variable must be str, not {type(variable)}")
    warn_serial_io("mylib")

    if data.split is None:
        # replicated data: rank 0 writes it, and every rank learns about a failure
        with collective_errors(data.comm):
            if data.comm.rank == 0:
                _write_slab(mylib, data, path, variable, mode, Ellipsis, **kwargs)
        return

    # Counts for an unbalanced array may need communication across every rank.
    key = write_slices(data)
    with serialized_writes(data.comm) as should_write:
        if should_write:
            _write_slab(mylib, data, path, variable, mode, key, **kwargs)


register_format(
    "myformat", EXTENSIONS, dependency="mylib", loader=load_myformat, saver=save_myformat
)
```

<!-- /coderabbit-ai-generated:v1 -->

The saver's first parameter must be the array, because `register_format` binds the saver itself as `DNDarray.save_myformat` (when `mylib` is installed), with `self` passed as `data`. If `mylib` supports MPI-IO, add a cached capability probe next to `hdf5_has_mpi()` in `core/_config.py`. On the parallel branch, open the file collectively with `comm=data.comm.handle` inside `collective_errors`, and have every rank write its own slab. Call `warn_serial_io` only on the serial branch.

**2. Declare the dependency** in `OPTIONAL_DEPENDENCIES` in `heat/core/_config.py`. The value is the name of the `pyproject` extra, and `require_dependency` puts it in its install hint:

```python
OPTIONAL_DEPENDENCIES = {
    # ... the existing entries
    "mylib": "myformat",
}
```

**3. Add the extra** to `pyproject.toml` under `## IO Modules`, and add the package to the `dev` extra (so the full test suite runs) and to the `docs` extra:

```toml
myformat = ["mylib>=1.0"]
```

**4. Expose the module** in `heat/core/io/__init__.py`. Importing the module runs `register_format`, and the star import plus the `__all__` extension export the gated names:

```python
from . import csv, hdf5, io, myformat, netcdf, npy, utils, zarr  # noqa: F401
...
from .myformat import *  # noqa: F403
...
for _module in (csv, hdf5, myformat, netcdf, zarr):
    __all__.extend(name for name in _module.__all__ if name not in __all__)
```

**5. Write `tests/core/io/test_myformat.py`** based on `IOTestCase`. Compare values with NumPy on every rank, and assert `split` and `lshape`:

```python
"""Tests for the MyFormat loader and saver."""

import os
import unittest

import numpy as np

import heat as ht

from ._base import IOTestCase


@unittest.skipUnless(ht.io.supports("myformat"), "requires mylib")
class TestMyFormat(IOTestCase):
    """Tests for the MyFormat loader and saver."""

    def test_roundtrip(self):
        """Saved data loads back with the requested split, on any number of processes."""
        folder, tmpdir = self.get_tmpdir()
        path = os.path.join(folder, "data.myf")
        # 7 x 3 is unbalanced on 2 to 5 processes and has empty shards along axis 1 on 4 and 5
        expected = np.arange(21, dtype=np.float32).reshape(7, 3)
        for split in (None, 0, 1, -1):
            ht.save(ht.array(expected, split=split), path, "DATA")
            loaded = ht.load(path, "DATA", split=split)

            _, lshape, slices = loaded.comm.chunk(expected.shape, split)
            self.assertEqual(loaded.split, None if split is None else split % expected.ndim)
            self.assertEqual(loaded.lshape, lshape)
            self.assertEqual(loaded.dtype, ht.float32)
            np.testing.assert_array_equal(loaded.larray.cpu().numpy(), expected[slices])

    def test_failure_raises_on_every_rank(self):
        """A missing variable raises on all processes instead of deadlocking."""
        folder, tmpdir = self.get_tmpdir()
        path = os.path.join(folder, "data.myf")
        ht.save_myformat(ht.zeros((4, 2), split=0), path, "DATA")
        with self.assertRaises(KeyError):  # whatever mylib raises for a missing name
            ht.load_myformat(path, "MISSING", split=0)

    def test_invalid_arguments(self):
        """Invalid arguments are rejected before any I/O."""
        with self.assertRaises(TypeError):
            ht.load_myformat(1, "DATA")
        with self.assertRaises(TypeError):
            ht.load_myformat("data.myf", "DATA", split=1.0)
        with self.assertRaises(ValueError):
            ht.save_myformat(ht.zeros(3), "data.myf", "DATA", mode="x")
```

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:dfd1c606c0b01938aadc7bd112771d1d033eb861e689a6bfe61b8e12872f365a -->

**6. Update and run the I/O tests.** In `tests/core/io/test_io.py`, add `myformat` to the expected `available_formats()` mapping in the optional dependency probe, with the result appropriate to the simulated environment. If MyFormat needs `mylib`, add it to the blocked dependencies and expect `False`. Update the exact export-set test for the new public names, conditional on dependency presence where appropriate. Run the I/O tests on 1 to 5 processes; runs with 3 and 5 processes exercise unbalanced and empty shards:

<!-- /coderabbit-ai-generated:v1 -->

```bash
for n in 1 2 3 4 5; do mpirun -n $n python -m pytest tests/core/io -q; done
# with GPUs available
for n in 1 2 3 4 5; do HEAT_TEST_USE_DEVICE="gpu" mpirun -n $n python -m pytest tests/core/io -q; done
```

**7. Update this document.** Add the format to the support matrix, the argument and error tables, and the known limitations. Then add the new functions to the "See Also" lists in the docstrings of `ht.load` and `ht.save`.

---

## Known limitations and breaking changes

Breaking changes compared with `main`:

- **`load_zarr` now defaults to `split=None`** (it was `0`). Every rank then holds the whole array. A wildcard `variable` concatenates arrays, so it needs an explicit `split`; without one it raises `ValueError`.
- **`load_zarr` has an explicit `dtype=None` keyword after `slices`.** Before, `dtype` was taken from `**kwargs` and ignored when loading a single array. It is now applied on both paths.
- **Format functions no longer check the extension.** `load_zarr` and `save_zarr` accept paths that do not end in `.zarr`. Only `ht.load` and `ht.save` dispatch on the extension.
- **`save_hdf5` is collective, also with serial h5py.** For unsplit data rank 0 writes, but every rank waits for it and raises if it fails. Before, the other ranks returned at once.
- **`load_hdf5` rejects more `slices` than dimensions** with `ValueError`. Before, the extra entries were ignored.
- **`load_csv` changes.** A negative `header_lines` raises `ValueError`. With `split=None` or `1`, empty lines are now skipped instead of failing, and `encoding` is honoured instead of ignored.
- **Failures are raised on every rank.** Where one rank fails, all ranks raise. The ranks that did not fail raise an equal copy of the exception with the note `"raised by process rank N"`, or a `RuntimeError` naming the rank if it cannot be pickled.
- **`save_hdf5` and `save_netcdf` save unbalanced split arrays.** Before, including on `main`, an unbalanced array failed with a broadcast error, because each rank's region was computed with `comm.chunk`.
- **The deprecated `supports_*()` probes need a successful import.** They return `ht.io.supports(...)`, which is `False` for a package that is installed but fails to import.
- **The `heat[zarr]` extra requires `zarr>=3.0`,** with no upper bound.

Limitations:

- **The netCDF and HDF5 `dtype` defaults differ.** `load_netcdf` defaults to `ht.float32`, while `load_hdf5` uses the dataset's dtype. `save_netcdf` and `save_zarr` always store `data.dtype`, while `save_hdf5` takes a `dtype` and passes it to h5py by name.
<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:b31025a869e7008bf19db3a82f36d86c83ee97d1ba3fce28858e11e4a5eb716e -->

- **`load_hdf5` supports only slices with step 1.** `load_zarr` supports only positive steps.

<!-- /coderabbit-ai-generated:v1 -->
- **`load_netcdf` has no `slices` argument.** `save_netcdf` has `file_slices`, which chooses the region that is written.
- **Parallel HDF5 and netCDF writes need MPI builds:** h5py built against parallel HDF5, and netCDF4 built with parallel support. Otherwise writes are serialized through the token ring, which is slower, and `warn_serial_io` emits an `ImportWarning` once per library.
- **`.npy` has no saver,** and `load_npy_from_path` and `load_csv_from_folder` are not rebalanced. They also need at least as many files as processes.
- **CSV parsing is only distributed for `split=0`.** With `split=1` or `None`, every rank parses the whole file, although with `split=1` it keeps only its own columns. All three give the same values: `header_lines` counts every line, empty lines after it are skipped, lines may end in `\n`, `\r\n` or `\r` (also mixed within one file), `encoding` is honoured, and a line with a different number of values raises `ValueError`. Bytes that `encoding` cannot decode are kept as surrogates (`errors="surrogateescape"`), so undecodable header lines are skipped and an undecodable value raises the same `ValueError` for every `split`. Lines are parsed in batches of `_BATCH_ROWS` rows. `save_csv` supports only 1-D and 2-D data and ignores its `comm` argument.
- **Zarr chunking.** For split data on several processes, `save_zarr` makes the chunk length along the split axis the greatest common divisor of the local lengths, so that every rank boundary falls on a chunk boundary. For example, `(3, 2, 2, 2)` gives chunks of 1 row. The chunk is halved while it exceeds the 2 GiB codec limit. Unbalanced distributions can therefore produce small chunks and slow writes. For unsplit data Zarr chooses the chunks itself and only rank 0 writes. If a write fails, the store can be left partly written. See the Notes in `save_zarr`.
- **`collective_errors` cannot recover from a failure inside a library's own collective,** such as an MPI-IO open or a dataset creation. In that case the ranks can hang inside the library.
