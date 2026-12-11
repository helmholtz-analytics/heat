# Heat development

## Before writing code
- Read `ARCHITECTURE.md` first—especially **Core design rule** ($10^9+$-element scale assumption and no gathering of raw distributed inputs).

## Environment setup
- See `pyproject.toml` for supported Python and dependency versions (`mpi4py`, `torch`, etc.), and ensure an MPI implementation (OpenMPI, MPICH, or Intel MPI) is installed.
- conda environment: `conda env create -f scripts/heat_dev.yml && conda activate heat_dev`
- pip environment: `python -m venv heat_venv && source heat_venv/bin/activate`
- Install: `pip install -e '.[dev]'`
- Use `git remote add upstream https://github.com/helmholtz-analytics/heat.git` to add the main repository for synchronizing from a fork.

## Distributed computing rules (mandatory)
- **No gathering of raw distributed inputs:** Never materialize or replicate raw distributed inputs inside algorithms, operators, or estimators (e.g., via `DNDarray.numpy()`, `resplit_(None)`, `collect_()`, `ht.resplit(..., axis=None)`, or `Allgather`/`Gather`). Follow the memory-scaling and post-reduction rules in `ARCHITECTURE.md` (*Core design rule*); full gathering is only permitted inside those user-facing materialization/redistribution APIs themselves, user scripts, or unit tests.
- **PyTorch as local kernel only:** Run `torch.*` operations on `DNDarray.larray` shards inside a distributed algorithm rather than reimplementing low-level kernels.
- **Single split axis & batched dimensions:** Support 1D slab partitioning (`split` is a single `int` or `None`, including negative axes and `ndim > 2` batch axes) and preserve the input `split` when mathematically possible.
- **Unbalanced and empty shards:** Never assume equal shard sizes across ranks or non-empty shards (`0 in A.lshape` when `A.shape[A.split] < A.comm.size`).
- **MPI resource hygiene:** Explicitly call `.Free()` on temporary MPI communicators and `MPI.Group` handles before returning.
- **Deep learning over MPI, not `torch.distributed`:** Do not initialize `torch.distributed` or PyTorch `DDP`. Use `ht.nn.DataParallel`, `ht.optim.DataParallelOptimizer`, and `ht.utils.data.DistributedDataLoader` / `DistributedDataset` with matching collective steps/parameters across ranks, and iterate `DistributedDataLoader` inside `with iter(loader) as batches:` to drain pending `Itake` requests (see `ARCHITECTURE.md`).

## Code style and quality
- Use `pre-commit install` to enforce coding standards.
- Python: Follow PEP 8 and use type hints (mypy strict mode).
- Formatting: Ruff (line length 100).
- Docstyle: NumPy convention (see Heat docstring standard).
- **Array API compliance:** New and modified functions in `heat/core` must conform to the Python Array API specification (function names, parameter signatures and defaults, `dtype` promotion, and return semantics).
- Imports:
  - **Inside `heat/` (library source code):** Use relative imports (e.g., `from . import stride_tricks`, `from ..core import factories, sanitation`) instead of `import heat as ht` to avoid circular imports during package initialization. Match the import style of neighboring files in the same subpackage, and when adding new public functions, classes, or submodules, update all corresponding `__init__.py` files (including `__all__` and re-exports) so they are properly exposed.
  - **Outside `heat/` (e.g., `tests/`, scripts, examples):** Use `import heat as ht` and `import numpy as np`.
- Incremental changes: When addressing PR review feedback, make targeted edits rather than rewriting entire functions from scratch.

## Testing instructions
- Use `mpirun -n <N> pytest` to run the unit tests where `<N>` is the number of MPI processes. Test with 1, 2, 3, 4, and 5 processes (3 and 5 exercise unbalanced chunks and empty shards).
- If GPUs are available, also test with `HEAT_TEST_USE_DEVICE="gpu" mpirun -n <N> pytest`.
- Every unit test for a distributed operation that succeeds and returns arrays (`DNDarray`) must verify numerical results against NumPy/SciPy/PyTorch **and** assert the output's `split` and `lshape` across ranks. Tests for rejected or invalid inputs only need to assert the expected exception (e.g., via `pytest.raises`) without output assertions.
- File edits explicitly requested by the user are allowed, but do not install missing dependencies or make unsolicited changes - such as modifying environment or dependency configurations (e.g., `scripts/heat_dev.yml`, `pyproject.toml`) or editing unrelated files—without asking for permission first. When running tests, first check whether an environment is active; if not, load the environment and try the tests again, otherwise ask for permission.

## Project structure
Library modules live under `heat/<subpackage>/` with mirroring unit tests under `tests/<subpackage>/` (plus CLI tests in `heat/tests/test_cli.py`).

## Git and PR instructions
- General guidelines in `CONTRIBUTING.md`.
- Sign off all commits with DCO (`git commit -s -m "..."`).
- Title format: `[component] Brief description`.
- Fill out the template `.github/PULL_REQUEST_TEMPLATE.md` for the description. If a part is unsure, ask the user. If an operation cannot be implemented without gathering the raw global input array onto every rank, stop and discuss it with maintainers instead of submitting a gather-based workaround.
- Write `AI Support 🦾 (<exact model and version>)` at the end of the description after a blank line, stating the exact model and version that was used.
