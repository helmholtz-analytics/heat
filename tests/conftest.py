"""Shared pytest fixtures for the Heat test suite (pytest-style counterpart of ``heat.testing.TestCase``)."""

from typing import Callable, Optional

import numpy as np
import pytest

import heat as ht
from heat.testing.basic_test import TestCase
from heat.testing.distribution import make_unbalanced


@pytest.fixture(scope="session")
def device() -> ht.Device:
    """The Heat device selected through ``HEAT_TEST_USE_DEVICE``, like ``TestCase.setUpClass``."""
    TestCase.setUpClass()
    return TestCase.device


@pytest.fixture(scope="session")
def is_mps(device: ht.Device) -> bool:
    """Whether the tests run on Apple MPS (no float64 support)."""
    return TestCase.is_mps


@pytest.fixture(autouse=True)
def seed() -> None:
    """Set Heat's random seed to 42 before the test, like ``TestCase.setUp``."""
    ht.random.seed(42)


@pytest.fixture
def make_array(device: ht.Device) -> Callable[..., ht.DNDarray]:
    """
    Factory creating a DNDarray from a NumPy array with a given split and distribution layout.

    ``make_array(x_np, dtype=None, split=None, layout="balanced")``: ``layout`` is one of
    :data:`heat.testing.distribution.LAYOUTS`. Non-balanced layouts are skipped when the array is
    not split or when running on a single process, where they cannot differ from "balanced".
    """

    def _make(
        x_np: np.ndarray,
        dtype: Optional[type[ht.datatype]] = None,
        split: Optional[int] = None,
        layout: str = "balanced",
    ) -> ht.DNDarray:
        if layout != "balanced" and (split is None or ht.MPI_WORLD.size < 2):
            pytest.skip(f"layout '{layout}' needs a split array and at least 2 processes")
        x = ht.array(x_np, dtype=dtype, split=split, device=device)
        if layout != "balanced":
            make_unbalanced(x, layout)
        return x

    return _make
