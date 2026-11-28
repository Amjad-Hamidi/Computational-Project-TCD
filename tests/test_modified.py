"""
The modification must be *behaviourally identical* to the baseline
(same allocation, same energy used) -- it's a speed-only change, not
an algorithmic one. These tests check that directly, on the same
cases used for the baseline plus randomized agreement checks.
"""

import numpy as np
import pytest

from baseline import allocate_bits_scan
from modified import allocate_bits_heap


def test_guide_case_matches_scan():
    bits_s, e_s = allocate_bits_scan(g=[1.0, 1.0], gamma=1.0, energy_budget=3.0, bmax=2)
    bits_h, e_h = allocate_bits_heap(g=[1.0, 1.0], gamma=1.0, energy_budget=3.0, bmax=2)
    np.testing.assert_array_equal(bits_s, bits_h)
    assert e_s == pytest.approx(e_h)


def test_zero_budget_matches_scan():
    bits_s, e_s = allocate_bits_scan(g=[1.0, 5.0, 10.0], gamma=1.0, energy_budget=0.0)
    bits_h, e_h = allocate_bits_heap(g=[1.0, 5.0, 10.0], gamma=1.0, energy_budget=0.0)
    np.testing.assert_array_equal(bits_s, bits_h)
    assert e_s == pytest.approx(e_h)


@pytest.mark.parametrize("seed", range(20))
def test_agrees_with_scan_on_random_cases(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(2, 40)
    g = rng.uniform(0.05, 20.0, size=n)
    budget = rng.uniform(0.0, 50.0)
    bmax = int(rng.integers(1, 12))
    bits_s, e_s = allocate_bits_scan(g, gamma=1.3, energy_budget=budget, bmax=bmax)
    bits_h, e_h = allocate_bits_heap(g, gamma=1.3, energy_budget=budget, bmax=bmax)
    np.testing.assert_array_equal(bits_s, bits_h)
    assert e_s == pytest.approx(e_h)
