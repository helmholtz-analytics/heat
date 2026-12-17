"""Tests for heat.classification.LocalOutlierFactor."""

import warnings

import numpy as np
import pytest
import torch
from sklearn.neighbors import LocalOutlierFactor as SkLocalOutlierFactor

import heat as ht
from heat.classification.localoutlierfactor import LocalOutlierFactor
from heat.testing.distribution import LAYOUTS, assert_split_consistent


# like cdist_small, LOF does not support other splits
SPLITS = [None, 0]
DTYPES = [ht.float32, ht.float64, ht.int32, ht.int64]
FULLY_DISTRIBUTED = [False, True]
METRICS = ["euclidean", "manhattan"]

N_OUTLIERS = 5
"""Number of outliers at the end of :data:`LOF_DATA`."""
LOF_DATA = np.vstack(
    [
        np.random.RandomState(123).normal(loc=0.0, scale=0.8, size=(50, 2)),
        [[6.0, 6.0], [-6.5, 6.0], [6.5, -6.0], [-6.0, -6.5], [0.0, 8.0]],
    ]
)
"""
Data set for LOF tests, shape (55, 2), float64.

- 50 inliers: Gaussian cluster around (0, 0), no ties at the 10th neighbor
- ``N_OUTLIERS`` clearly separated outliers far away from the cluster (the last rows)
"""


def sklearn_lof(
    x_np: np.ndarray, n_neighbors: int, metric: str = "euclidean", check_ties: bool = True
) -> SkLocalOutlierFactor:
    """
    Scikit-learn LOF reference, fitted with brute-force neighbor search.

    With ``check_ties``, assert that the neighborhoods are unambiguous (no tie at the k-th neighbor),
    so the reference does not depend on how ties are broken.
    """
    ref = SkLocalOutlierFactor(n_neighbors=n_neighbors, metric=metric, algorithm="brute")
    ref.fit(x_np)
    k = ref.n_neighbors_
    if check_ties and k + 1 < x_np.shape[0]:
        dist, _ = ref.kneighbors(n_neighbors=k + 1)
        gap = dist[:, k] - dist[:, k - 1]
        assert np.all(gap > 1e-6 * np.maximum(dist[:, k], 1.0)), (
            "LOF reference data has ties at the k-th neighbor; the reference is ambiguous"
        )
    return ref


def assert_same_neighbors(idx: ht.DNDarray, expected: np.ndarray) -> None:
    """Assert that every sample has the same set of neighbors in ``idx`` as in ``expected``."""
    actual = idx.numpy()
    assert actual.shape == expected.shape, f"shape {actual.shape} != expected {expected.shape}"
    diffs = [
        f"  sample {i}: missing {sorted(set(e) - set(a))}, unexpected {sorted(set(a) - set(e))}"
        for i, (a, e) in enumerate(zip(actual.tolist(), expected.tolist()))
        if set(a) != set(e)
    ]
    if diffs:
        more = ", ..." if len(diffs) > 10 else ""
        pytest.fail(
            f"neighbors of {len(diffs)} / {len(actual)} samples differ from sklearn:\n"
            + "\n".join(diffs[:10])
            + more
        )


BALANCE_WARNING = "not balanced across processes"


def fit_lof(lof: LocalOutlierFactor, X: ht.DNDarray, layout: str) -> None:
    """Fit ``lof`` on ``X``, warning about balancing exactly once if ``layout`` is not balanced."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lof.fit(X)
    n_balance = sum(BALANCE_WARNING in str(w.message) for w in caught)
    assert n_balance == int(layout != "balanced"), (
        f"{n_balance} balancing warnings for layout '{layout}': {[str(w.message) for w in caught]}"
    )


def assert_aligned_with_input(result, X):
    """``result`` is per sample of ``X`` and must be distributed like the samples of ``X``."""
    assert_split_consistent(result)
    assert result.shape[0] == X.shape[0]
    if X.split == 0:
        assert result.split == 0
    elif X.split is None:
        assert result.split is None


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs",
    [
        {"binary_decision": None},
        {"binary_decision": "foo"},
        {"binary_decision": "top_n", "top_n": None},
        {"binary_decision": "top_n", "top_n": 0},
        {"binary_decision": "top_n", "top_n": -1},
        {"binary_decision": "top_n", "top_n": 2.5},
        {"threshold": 0.5},
        {"threshold": 1.0},
        {"threshold": None},
        {"n_neighbors": 0},
        {"n_neighbors": -3},
        {"n_neighbors": 2.5},
        {"n_neighbors": "10"},
        {"metric": None},
        {"metric": "cosine"},
        {"metric": 3},
        {"chunks": 0},
        {"chunks": -1},
        {"chunks": 1.5},
    ],
    ids=str,
)
def test_invalid_parameters(kwargs):
    """Invalid constructor arguments are rejected."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises((TypeError, ValueError)):
            LocalOutlierFactor(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_neighbors": 5},
        {"n_neighbors": 101},
        {"binary_decision": "top_n", "top_n": 3, "threshold": 2.0},
        {"binary_decision": "threshold", "top_n": 3},
    ],
    ids=str,
)
def test_parameter_warnings(kwargs):
    """Unusual or ignored constructor arguments raise a warning."""
    with pytest.warns(UserWarning):
        LocalOutlierFactor(**kwargs)


def test_fit_invalid_shape(device):
    """Only 2-D data (samples x features) is accepted."""
    lof = LocalOutlierFactor()
    with pytest.raises(ValueError):
        lof.fit(ht.zeros((55,), split=None, device=device))
    with pytest.raises(ValueError):
        lof.fit(ht.zeros((55, 2, 2), split=2, device=device))


@pytest.mark.parametrize("split", SPLITS)
def test_fit_too_few_samples(split, device):
    """Data sets with at most 10 samples are rejected."""
    X = ht.random.randn(10, 2, split=split, device=device)
    with pytest.raises(ValueError):
        LocalOutlierFactor().fit(X)


def test_fit_unsupported_split(device):
    """Splits other than None and 0 are not supported, like in cdist_small."""
    X = ht.array(LOF_DATA, split=1, device=device)
    with pytest.raises(NotImplementedError):
        LocalOutlierFactor().fit(X)


@pytest.mark.parametrize("dtype", [ht.complex64, ht.complex128])
@pytest.mark.parametrize("split", SPLITS)
def test_fit_unsupported_dtype(split, dtype, device, is_mps):
    """Complex data is not supported, like in cdist_small."""
    if is_mps and dtype == ht.complex128:
        pytest.skip("Datatype complex128 not supported by MPS backend.")
    X = ht.array(LOF_DATA, dtype=dtype, split=split, device=device)
    with pytest.raises(NotImplementedError):
        LocalOutlierFactor().fit(X)


def test_top_n_larger_than_samples(make_array):
    """``top_n`` larger than the number of samples raises a ValueError mentioning ``top_n``."""
    X = make_array(LOF_DATA, split=None)
    lof = LocalOutlierFactor(n_neighbors=10, binary_decision="top_n", top_n=LOF_DATA.shape[0] + 1)
    with pytest.raises(ValueError, match="top_n"):
        lof.fit(X)


# ---------------------------------------------------------------------------
# Correctness against scikit-learn
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("fully_distributed", FULLY_DISTRIBUTED)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("split", SPLITS)
def test_lof_matches_sklearn(split, dtype, layout, fully_distributed, metric, make_array, is_mps):
    """LOF scores and neighbors match scikit-learn for every split, dtype, layout and mode."""
    result_dtype = ht.types.promote_types(dtype, ht.float32)
    if is_mps and result_dtype == ht.float64:
        pytest.skip("Datatype float64 not supported by MPS backend.")

    # integer input gets scaled coordinates, rounding the raw data would create ties
    x_np = LOF_DATA if ht.types.heat_type_is_inexact(dtype) else np.rint(LOF_DATA * 1e4)
    x_np = x_np.astype(dtype.char())
    X = make_array(x_np, dtype=dtype, split=split, layout=layout)
    lshape_before = X.lshape
    ref = sklearn_lof(x_np, n_neighbors=10, metric=metric)

    lof = LocalOutlierFactor(n_neighbors=10, metric=metric, fully_distributed=fully_distributed)
    fit_lof(lof, X, layout)

    # input is untouched
    assert X.dtype == dtype
    assert X.lshape == lshape_before
    np.testing.assert_array_equal(X.numpy(), x_np)

    # scores
    rtol = atol = 1e-6 if result_dtype == ht.float64 else 1e-4
    assert lof.n_neighbors_ == ref.n_neighbors_
    assert lof.lof_scores.dtype == result_dtype
    assert_aligned_with_input(lof.lof_scores, X)
    np.testing.assert_allclose(
        lof.lof_scores.numpy(), -ref.negative_outlier_factor_, rtol=rtol, atol=atol
    )

    # neighbors
    assert lof.idx_n_neighbors.shape == (X.shape[0], ref.n_neighbors_)
    assert ht.types.heat_type_is_exact(lof.idx_n_neighbors.dtype)
    assert_aligned_with_input(lof.idx_n_neighbors, X)
    assert_same_neighbors(lof.idx_n_neighbors, ref.kneighbors()[1])

    # binary decision
    assert_aligned_with_input(lof.anomaly, X)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("n_neighbors", [1, 10, 20, 54, 55, 100])
def test_lof_n_neighbors(n_neighbors, split, layout, make_array):
    """Small and large ``n_neighbors``; ``n_neighbors >= n_samples`` uses ``n_samples - 1``."""
    X = make_array(LOF_DATA, split=split, layout=layout)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ref = sklearn_lof(LOF_DATA, n_neighbors=n_neighbors)
        lof = LocalOutlierFactor(n_neighbors=n_neighbors)
    fit_lof(lof, X, layout)

    assert lof.n_neighbors_ == ref.n_neighbors_ == min(n_neighbors, X.shape[0] - 1)
    np.testing.assert_allclose(
        lof.lof_scores.numpy(), -ref.negative_outlier_factor_, rtol=1e-6, atol=1e-6
    )
    # kneighbors() defaults to the unclamped n_neighbors
    assert_same_neighbors(lof.idx_n_neighbors, ref.kneighbors(n_neighbors=ref.n_neighbors_)[1])


@pytest.mark.parametrize("fully_distributed", FULLY_DISTRIBUTED)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("chunks", [1, 2, 3, 7, 60])
def test_lof_chunks(chunks, split, layout, fully_distributed, make_array):
    """The result does not depend on ``chunks``, also when it exceeds the local number of rows."""
    X = make_array(LOF_DATA, split=split, layout=layout)
    ref = sklearn_lof(LOF_DATA, n_neighbors=10)
    lof = LocalOutlierFactor(n_neighbors=10, chunks=chunks, fully_distributed=fully_distributed)
    fit_lof(lof, X, layout)

    np.testing.assert_allclose(
        lof.lof_scores.numpy(), -ref.negative_outlier_factor_, rtol=1e-6, atol=1e-6
    )
    assert_same_neighbors(lof.idx_n_neighbors, ref.kneighbors()[1])


@pytest.mark.parametrize("fully_distributed", FULLY_DISTRIBUTED)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("threshold", [1.25, 3.0])
def test_lof_threshold_decision(threshold, split, layout, fully_distributed, make_array):
    """Samples with a score of at least ``threshold`` are flagged as outliers."""
    X = make_array(LOF_DATA, split=split, layout=layout)
    ref = sklearn_lof(LOF_DATA, n_neighbors=10)
    lof = LocalOutlierFactor(
        n_neighbors=10,
        binary_decision="threshold",
        threshold=threshold,
        fully_distributed=fully_distributed,
    )
    fit_lof(lof, X, layout)

    assert_aligned_with_input(lof.anomaly, X)
    anomaly = lof.anomaly.numpy()
    np.testing.assert_array_equal(
        anomaly, np.where(-ref.negative_outlier_factor_ >= threshold, 1, -1)
    )
    if threshold == 3.0:
        # exactly the explicit outliers
        assert np.all(anomaly[:-N_OUTLIERS] == -1)
        assert np.all(anomaly[-N_OUTLIERS:] == 1)


@pytest.mark.parametrize("fully_distributed", FULLY_DISTRIBUTED)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("dtype", [ht.float32, ht.float64])
@pytest.mark.parametrize("top_n", [1, 3, 5, 20, 55])
def test_lof_top_n_decision(top_n, dtype, split, layout, fully_distributed, make_array, is_mps):
    """Exactly the ``top_n`` samples with the largest scores are flagged as outliers."""
    if is_mps and dtype == ht.float64:
        pytest.skip("Datatype float64 not supported by MPS backend.")
    X = make_array(LOF_DATA, dtype=dtype, split=split, layout=layout)
    ref = sklearn_lof(LOF_DATA, n_neighbors=10)
    lof = LocalOutlierFactor(
        n_neighbors=10,
        binary_decision="top_n",
        top_n=top_n,
        fully_distributed=fully_distributed,
    )
    fit_lof(lof, X, layout)

    assert_aligned_with_input(lof.anomaly, X)
    anomaly = lof.anomaly.numpy()
    assert np.count_nonzero(anomaly == 1) == top_n
    assert np.count_nonzero(anomaly == -1) == X.shape[0] - top_n
    expected = np.sort(np.argsort(ref.negative_outlier_factor_)[:top_n])
    np.testing.assert_array_equal(np.nonzero(anomaly == 1)[0], expected)


# ---------------------------------------------------------------------------
# Numerically difficult data
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fully_distributed", FULLY_DISTRIBUTED)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("split", SPLITS)
def test_lof_float32_large_offset(split, layout, fully_distributed, make_array):
    """More than 25 rows of float32 data far from the origin (torch.cdist's matmul path)."""
    x_np = (LOF_DATA + 1000.0).astype(np.float32)
    X = make_array(x_np, dtype=ht.float32, split=split, layout=layout)
    ref = sklearn_lof(x_np, n_neighbors=10)
    lof = LocalOutlierFactor(n_neighbors=10, fully_distributed=fully_distributed)
    fit_lof(lof, X, layout)

    assert_same_neighbors(lof.idx_n_neighbors, ref.kneighbors()[1])
    np.testing.assert_allclose(
        lof.lof_scores.numpy(),
        -ref.negative_outlier_factor_,
        rtol=1e-3,
        atol=1e-3,
        err_msg="LOF scores differ from sklearn",
    )


@pytest.mark.parametrize("fully_distributed", FULLY_DISTRIBUTED)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("split", SPLITS)
def test_lof_duplicates(split, layout, fully_distributed, make_array):
    """Duplicated samples: the copy is a neighbor at distance 0, the sample itself is not."""
    duplicated = [3, 17, 42]
    x_np = np.vstack([LOF_DATA, LOF_DATA[duplicated]])
    copies = np.arange(LOF_DATA.shape[0], x_np.shape[0])
    X = make_array(x_np, split=split, layout=layout)
    # identical points have identical LOF quantities, so ties between copies don't change the scores
    ref = sklearn_lof(x_np, n_neighbors=10, check_ties=False)
    lof = LocalOutlierFactor(n_neighbors=10, fully_distributed=fully_distributed)
    fit_lof(lof, X, layout)

    idx_np = lof.idx_n_neighbors.numpy()
    self_hits = np.nonzero(np.any(idx_np == np.arange(len(idx_np))[:, None], axis=1))[0]
    assert self_hits.size == 0, (
        f"samples {self_hits.tolist()} are listed as their own neighbor, "
        f"neighbors: {idx_np[self_hits[:5]].tolist()}"
    )
    for original, copy in zip(duplicated, copies):
        assert copy in idx_np[original], (
            f"copy {copy} of sample {original} is not among its neighbors "
            f"{idx_np[original].tolist()}"
        )
        assert original in idx_np[copy], (
            f"sample {original} is not among the neighbors of its copy {copy} "
            f"{idx_np[copy].tolist()}"
        )
    np.testing.assert_allclose(
        lof.lof_scores.numpy(),
        -ref.negative_outlier_factor_,
        rtol=1e-6,
        atol=1e-6,
        err_msg="LOF scores differ from sklearn",
    )


@pytest.mark.parametrize("fully_distributed", FULLY_DISTRIBUTED)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("split", [0])
def test_lof_ties_independent_of_distribution(split, layout, fully_distributed, make_array):
    """On a regular grid (many equal distances) the result must not depend on the distribution."""
    grid = np.stack(np.meshgrid(np.arange(7.0), np.arange(7.0)), axis=-1).reshape(-1, 2)
    outliers = 20.0 + 5.0 * np.arange(2 * N_OUTLIERS, dtype=np.float64).reshape(-1, 2)
    x_np = np.vstack([grid, outliers])

    expected = LocalOutlierFactor(n_neighbors=10, fully_distributed=fully_distributed)
    expected.fit(make_array(x_np))
    lof = LocalOutlierFactor(n_neighbors=10, fully_distributed=fully_distributed)
    fit_lof(lof, make_array(x_np, split=split, layout=layout), layout)

    np.testing.assert_allclose(
        lof.lof_scores.numpy(), expected.lof_scores.numpy(), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("split", SPLITS)
def test_lof_gaussian_metric_neighbors(split, layout, make_array):
    """The gaussian kernel is a similarity: the nearest neighbors are the most similar points."""
    X = make_array(LOF_DATA, split=split, layout=layout)
    ref = sklearn_lof(LOF_DATA, n_neighbors=10, metric="euclidean")
    lof = LocalOutlierFactor(n_neighbors=10, metric="gaussian")
    fit_lof(lof, X, layout)

    assert_same_neighbors(lof.idx_n_neighbors, ref.kneighbors()[1])


@pytest.mark.parametrize("fully_distributed", FULLY_DISTRIBUTED)
@pytest.mark.parametrize("layout", [layout for layout in LAYOUTS if layout != "balanced"])
def test_lof_balances_unbalanced_input(layout, fully_distributed, make_array):
    """Unbalanced input is balanced on a copy: the results are balanced, the input is untouched."""
    X = make_array(LOF_DATA, split=0, layout=layout)
    lshape_map = X.create_lshape_map(force_check=True).clone()
    expected = LocalOutlierFactor(n_neighbors=10, fully_distributed=fully_distributed)
    expected.fit(make_array(LOF_DATA, split=0))
    lof = LocalOutlierFactor(n_neighbors=10, fully_distributed=fully_distributed)
    fit_lof(lof, X, layout)

    assert torch.equal(X.create_lshape_map(force_check=True), lshape_map)
    np.testing.assert_array_equal(X.numpy(), LOF_DATA)
    assert lof.lof_scores.is_balanced(force_check=True)
    assert lof.anomaly.is_balanced(force_check=True)
    assert lof.idx_n_neighbors.is_balanced(force_check=True)
    np.testing.assert_array_equal(lof.lof_scores.numpy(), expected.lof_scores.numpy())


@pytest.mark.parametrize("fully_distributed", FULLY_DISTRIBUTED)
@pytest.mark.parametrize("split", SPLITS)
def test_advanced_indexing(split, fully_distributed, make_array):
    """
    ``A[idx]`` with distributed ``A`` and ``idx``, aligned with ``idx``.

    Only balanced arrays are tested, ``fit`` balances unbalanced data before indexing.
    """
    n, k = 55, 10
    a_np = 1.5 * np.arange(n, dtype=np.float64)
    idx_np = np.random.RandomState(7).randint(0, n, size=(n, k)).astype(np.int64)
    A = make_array(a_np, split=split)
    idx = make_array(idx_np, split=split)

    lof = LocalOutlierFactor(fully_distributed=fully_distributed)
    result = lof._advanced_indexing(A, idx)

    assert result.shape == idx.shape
    assert result.split == idx.split
    assert_split_consistent(result)
    assert torch.equal(
        result.create_lshape_map(force_check=True)[:, 0],
        idx.create_lshape_map(force_check=True)[:, 0],
    )
    np.testing.assert_array_equal(result.numpy(), a_np[idx_np])
