"""
Baseline discrete bit-loading allocator: the "scan" implementation.

This is the discrete marginal-energy allocation core from Campello
(1999), "Practical Bit Loading for DMT", as scoped by the course's math
guide (Track D). It greedily hands out one bit at a time to whichever
tone currently has the cheapest *next* bit, until the energy budget
runs out.

Why a greedy scan is optimal here (informally): for a fixed tone, the
energy cost of its *next* bit always doubles every time you give that
tone another bit (Gamma/g, 2*Gamma/g, 4*Gamma/g, ...). Because that
per-tone cost sequence is increasing, buying a later bit always
requires having already bought its cheaper predecessors on that same
tone. So always taking the globally cheapest available next bit, across
*all* tones, builds the cheapest possible set for every running bit
count -- which is exactly what "optimal for this model" means here.
"""

import numpy as np


def allocate_bits_scan(g, gamma=1.0, energy_budget=3.0, bmax=None):
    """Allocate integer bits per tone by scanning for the cheapest bit.

    Parameters
    ----------
    g : array-like, shape (N,)
        Channel-to-noise ratio per unit energy for each tone (what the
        math guide calls g_i). Must be > 0.
    gamma : float
        The "gap" factor, Gamma >= 1, representing the SNR gap to
        capacity from the chosen modulation/coding/reliability
        assumptions.
    energy_budget : float
        Total energy available to spend across all tones, E_max >= 0.
    bmax : int or None
        Per-tone cap on the number of bits (a hardware/modulation
        limit). None means "uncapped" (unbounded).

    Returns
    -------
    bits : np.ndarray of int, shape (N,)
        Bits allocated to each tone.
    energy_used : float
        Total energy actually spent (<= energy_budget).

    Notes
    -----
    Complexity: each iteration does an O(N) scan over all tones to find
    the cheapest next bit, and one bit is added per iteration, so the
    total cost is O(N * B) where B is the total number of bits
    allocated. This is the part the "heap" modification (src/modified.py)
    targets: the same allocation, computed in O(B log N) instead.
    """
    g = np.asarray(g, dtype=float)
    if np.any(g <= 0):
        raise ValueError("g must be strictly positive for every tone")
    n = g.shape[0]
    cap = np.inf if bmax is None else bmax

    bits = np.zeros(n, dtype=int)
    # Cost of this tone's *next* bit. Starts at Gamma/g_i (the cost of
    # the first bit) and doubles every time that tone gets a bit.
    cost = gamma / g
    remaining = float(energy_budget)

    while True:
        # Tones already at the cap are not eligible for another bit;
        # np.where marks them with +inf so argmin never picks them.
        eligible_cost = np.where(bits < cap, cost, np.inf)
        i = int(np.argmin(eligible_cost))  # first index breaks ties
        if eligible_cost[i] > remaining:
            break
        remaining -= eligible_cost[i]
        bits[i] += 1
        cost[i] *= 2.0

    energy_used = float(energy_budget) - remaining
    return bits, energy_used
