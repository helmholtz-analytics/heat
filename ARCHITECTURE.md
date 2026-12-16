# Heat architecture guide

Heat distributes NumPy-, scikit-learn-, and PyTorch-like scientific computing and machine learning pipelines across multi-CPU and multi-GPU systems. Built on PyTorch and MPI (`mpi4py`), every process runs the same Python program in a Single Program, Multiple Data (SPMD) model—executing PyTorch kernels on local tensor shards while coordinating across ranks via MPI.

## Core design rule

Heat is built to process massive datasets whose global memory footprint (`A.nbytes`) exceeds the VRAM of a single GPU. Always design algorithms under the assumption that input arrays have **$10^9+$ elements (tens to hundreds of gigabytes)** and cannot fit in the memory of a single rank.

**Never implement a distributed algorithm by gathering or replicating the raw distributed input operands onto every rank (e.g., via `resplit_(None)`, `Allgather`, or `Gather`) just to call a single-process PyTorch function.**

- **Memory scaling:** Output shards may be sized by the distributed result's local shape (`O(prod(out.lshape))`), while for distributed inputs (`A.split is not None`) input-derived copies and workspace buffers must scale with a single shard (`O(max_r prod(A_r.lshape))`, allowing ring/broadcast buffers on empty-shard ranks), never the global input size (`O(prod(A.shape))`).
- **When gathering is acceptable:** Gathering or replicating (`split=None`) is valid *after* local processing, reduction, or sketching has reduced the data to a provably small size independent of the large distributed dimension (for example, scalars, 1D histograms/bincounts, small sketches, or small `(k, k)` factors such as `R` in tall-skinny QR).
- **Role of PyTorch:** PyTorch (`torch.*`) is used as the single-process compute kernel on local `torch.Tensor` shards (`DNDarray.larray`), never as a shortcut on gathered global inputs.
- **Role of MPI:** MPI (`DNDarray.comm`) exchanges only the minimal data required between shards (reduced partials, halo slices, panel blocks, or ring-passed chunks).

---

## The `DNDarray` data model (`heat/core/dndarray.py`)

A `DNDarray` wraps a process-local `torch.Tensor` (`larray`) together with global distribution metadata (`shape`/`gshape`, `lshape`, `split`, `comm`, `device`, `dtype`, `balanced`, and `lshape_map`—see `heat/core/dndarray.py` for property definitions).

### Critical invariants

1. **Single split axis (1D decomposition):** `split` is a single `int` or `None` (multi-axis or 2D block-cyclic grids are not supported), so non-split dimensions are completely local (`A.lshape[i] == A.shape[i]` for all `i != A.split`).
2. **Unbalanced and empty shards:** When `gshape[split]` is not divisible by `comm.size` (or `< comm.size`), `lshape[split]` varies across ranks and trailing ranks can be empty (`0 in A.lshape`). Do not use `A.is_balanced()` to check for equal shard sizes—a balanced array can still differ by 1 (e.g., `[2, 2, 1, 1]` for 6 elements on 4 ranks). Compare `A.lshape_map` when equal shard sizes are required.
3. **Global vs. local indexing:** Slices and indices from `comm.chunk(...)` or `A.counts_displs()` use **global** coordinates (`0 .. gshape[split]`). Before indexing `A.larray`, subtract the rank's starting offset (from `comm.chunk(...)` only when `A` is balanced; from `A.counts_displs()` displacements when unbalanced or in general).
4. **Batched dimensions:** Routines in `heat.core.linalg` must support leading batch dimensions (`A.ndim > 2`), where `A.split < A.ndim - 2` keeps `A`'s matrix dimensions `(M, N)` local on every rank (inspect the target routine, e.g., `heat/core/linalg/basics.py` for `matmul`, for supported operand batch-split combinations).
5. **Constructing outputs:**
   - `DNDarray(local_tensor, gshape=..., dtype=..., split=..., device=..., comm=..., balanced=...)`: use when `gshape`, `split`, and `balanced` are already known locally (zero MPI).
   - `factories.array(local_tensor, is_split=axis, device=..., comm=...)`: use when `gshape` and `balanced` must be inferred across `comm`.
   - `factories.zeros_like(a)` / `empty_like(a)` ignore `a.comm` and use the default communicator unless `comm` is passed. They always allocate a **balanced** `DNDarray` on that communicator. Pass `comm=a.comm` when the result must match `a`'s communicator. When both arrays use the same communicator and `a.balanced` is `False`, at least one rank has an `lshape` that differs from `a.lshape`.

---

## Communication layer (`heat/core/communication.py`)

`MPICommunication` wraps `mpi4py` and accepts `DNDarray` or `torch.Tensor` buffers directly (inspect `heat/core/communication.py` for axis-aware collectives, strided datatypes, and host staging when `GPU_AWARE_MPI` is `False`):

- **Contiguous reduction/scan buffers:** Reductions and scans require contiguous buffers; for a non-contiguous `out` view, reduce into `out_contig = out.contiguous()` and copy back via `out.copy_(out_contig)`.
- **Communicator and group cleanup:** Explicitly call `.Free()` on any temporary sub-communicators or `MPI.Group` handles (`comm.Split`, `comm.Create_group`, `comm.group.Incl`) before returning so iterative algorithms do not exhaust MPI handles.

---

## Canonical distributed patterns

Before implementing a new operation, inspect the closest reference implementation so you reuse Heat's existing collective patterns rather than inventing new ones:

- **Elementwise unary & binary ops:** `heat/core/_operations.py` (`__local_op`, `__binary_op`) and `heat/core/sanitation.py` (`sanitize_distribution`—note that broadcasting a length-1 split axis replicates the operand via `resplit(None)`, which is only acceptable when non-split dimensions are small).
- **Reductions & scans:** `heat/core/_operations.py` (`__reduce_op`, `__cum_op`) and `heat/core/statistics.py` (handle empty shards where `0 in x.lshape` using the operation's neutral element).
- **All-pairs & matrix multiplication:** `heat/core/linalg/basics.py` (`matmul`, `outer`) and `heat/spatial/distance.py` (ring `Send`/`Recv` or pipelined `Ibcast` windows).
- **Block decompositions:** `heat/core/linalg/qr.py` (TS-QR vs. column-block Gram-Schmidt depending on `split` and local shard aspect ratio).
- **Parallel file I/O:** `heat/core/io/` (format registry, `collective_errors`, `serialized_writes`); read [`doc/source/IO.md`](doc/source/IO.md) before changing a reader or writer or adding a format.

---

## Distributed machine learning algorithms (scikit-learn API)

Heat provides distributed classical machine learning estimators, transformers, and graph builders in `heat/cluster`, `heat/classification`, `heat/regression`, `heat/naive_bayes`, `heat/decomposition`, `heat/preprocessing`, and `heat/graph`. Estimators inherit from `ht.BaseEstimator` and mixins (`ClusteringMixin`, `ClassificationMixin`, `RegressionMixin`, `TransformMixin`, defined in `heat/core/base.py`), mirroring scikit-learn's `fit`, `predict`, `transform`, `fit_predict`, and `fit_transform` interfaces on 2D `(n_samples, n_features)` `DNDarray` inputs (typically `split=0` or `split=None`).

- **No `scikit-learn` wrappers on gathered data:** Never implement an estimator or transformer by calling `resplit_(None)` on `X` or `y` and delegating to `sklearn`.
- **Compose distributed Heat primitives:** Build ML algorithms primarily out of Heat's distributed tensor and linear algebra operations (`ht.sum`, `ht.mean`, `ht.matmul`, `ht.spatial.distance.cdist` / `rbf`, `ht.linalg.qr`, `ht.linalg.reigh`, `ht.lanczos`) so MPI communication is handled automatically under the hood, dropping down to local `larray` kernels and `X.comm` collectives only when no higher-level distributed primitive fits.
- **Distribution of fitted attributes and outputs:**
  - **Model parameters:** Compact learned parameters (such as `cluster_centers_` in `KMeans`, class statistics, scaler parameters, or linear weights) may be stored as small `DNDarray`s. Large learned representations (such as spectral `eigenvectors` or principal components) must remain distributed.
  - **Sample-wise outputs:** `labels_`, `predict(X)`, and `transform(X)` preserve `X.split` when `X.split` is `0` or `None`—never gather a `split=0` output onto every rank. When `X.split == 1` (feature-split), keep large sample-wise outputs distributed with `split=0` (for 1D `labels_` / `predict(X)` or feature-contracted 2D `transform(X)`), keep `split=1` only when a 2D output remains partitioned along features, and reserve `split=None` for provably small results.
---

## Distributed deep learning and data loading

Heat bridges `DNDarray` datasets with standard PyTorch modules and optimizers over MPI without `torch.distributed` process groups—inspect `heat/utils/data/datatools.py`, `heat/nn`, and `heat/optim` for collective and sampler semantics:

- **No `torch.distributed` / `DDP`:** Use `ht.nn.DataParallel`, `ht.optim.DataParallelOptimizer`, and `ht.utils.data.DistributedDataLoader` / `DistributedDataset`.
- **Collective lockstep & cleanup:** All participating ranks must execute matching forward, backward, `step()`, and batch-loading counts (never guard training steps behind `if comm.rank == 0:`). Always iterate `DistributedDataLoader` via `with iter(loader) as batches:` (or call `.close()` on all ranks) so pending non-blocking `Itake` requests are drained.
- **Deferred parameter updates & evaluation:** In default non-blocking mode, `DataParallelOptimizer.step()` defers applying updates until the next training forward pass or `model.eval()`—call `model.eval()` before checkpointing or running `torch.no_grad()` inference on `split=0` local shards.

---

## Validation, device, and testing requirements

- **Sanitation helpers (`heat/core/sanitation.py`, `heat/core/stride_tricks.py`):** Always validate inputs with `sanitize_in`, normalize axes with `sanitize_axis`, and validate `out=` buffers with `sanitize_out`.
- **Device portability:** Never hardcode `"cpu"` or `"cuda"`; always allocate tensors on `x.device.torch_device`. Note that Apple MPS does not support `float64` or `complex128` (downcast to `float32` / `complex64` when `larray.is_mps`).
- **Parallel verification:** Unit tests must run across multiple MPI process counts (including prime counts such as 3 and 5 to exercise unbalanced shards and empty ranks). For successful test cases returning arrays, assert **both** numerical correctness against NumPy/SciPy/PyTorch **and** the output's `split` attribute and `lshape`; for rejected inputs, assert the expected exception.
- **In-place naming and `out=` buffers:** Methods that mutate an array in place must end with a trailing underscore (`resplit_`, `balance_`, `collect_`). Functions accepting an `out=` buffer must validate its shape, `split`, device, and `comm` with `sanitation.sanitize_out(...)`.
- **`DNDarray` method bindings:** Core array operations (reductions, norms, linear algebra routines) are typically also bound as methods or properties on `DNDarray` (e.g., `DNDarray.mean`, `DNDarray.mT`) at the bottom of their defining module.
