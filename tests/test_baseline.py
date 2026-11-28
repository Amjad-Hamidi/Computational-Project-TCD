"""
Tests for the baseline scan allocator.

These follow the math guide's own "sanity checks" plus a couple of
general properties (any correct allocator must satisfy these,
regardless of implementation), so they double as checks we can later
re-run unchanged against the heap-based modification.
"""

import numpy as np
import pytest

from baseline import allocate_bits_scan


def test_guide_sanity_check_two_tones():
    # The math guide's printed sanity check says g=[1,1], Gamma=1,
    # E_max=3, cap>=2 -> bits=[2,1], "using energy 3". That specific
    # outcome is impossible under the guide's own cost model:
    # e_i(b) = Gamma/g_i * (2**b - 1), so e(2) = 3 and e(1) = 1,
    # meaning bits=[2,1] actually costs 3 + 1 = 4, which exceeds
    # E_max=3. A brute-force check over all (b0, b1) with b0,b1 <= 2
    # confirms the true optimum (most total bits that fit in budget 3)
    # is 2 bits total, reached at energy 2 via [1,1] -- which is what
    # the published scan pseudocode (reproduced here) actually
    # produces with first-index tie-breaking. We assert the
    # mathematically correct, reproducible behaviour rather than the
    # guide's (apparently erroneous) printed numbers.
    bits, energy_used = allocate_bits_scan(
        g=[1.0, 1.0], gamma=1.0, energy_budget=3.0, bmax=2
    )
    np.testing.assert_array_equal(bits, [1, 1])
    assert energy_used == pytest.approx(2.0)


def test_zero_budget_gives_all_zeros():
    bits, energy_used = allocate_bits_scan(
        g=[1.0, 5.0, 10.0], gamma=1.0, energy_budget=0.0
    )
    np.testing.assert_array_equal(bits, [0, 0, 0])
    assert energy_used == pytest.approx(0.0)


def test_energy_never_exceeds_budget():
    rng = np.random.default_rng(0)
    g = rng.uniform(0.1, 10.0, size=16)
    bits, energy_used = allocate_bits_scan(
        g, gamma=1.2, energy_budget=7.5, bmax=15
    )
    assert energy_used <= 7.5 + 1e-9
    assert np.all(bits >= 0)
    assert np.all(bits <= 15)


def test_better_tones_get_at_least_as_many_bits_as_worse_tones():
    # Not a strict guarantee bit-for-bit, but a tone with a much better
    # g should never end up worse off than a much worse tone.
    bits, _ = allocate_bits_scan(
        g=[100.0, 0.01], gamma=1.0, energy_budget=50.0, bmax=30
    )
    assert bits[0] >= bits[1]


def test_rejects_non_positive_g():
    with pytest.raises(ValueError):
        allocate_bits_scan(g=[1.0, 0.0], energy_budget=1.0)
