"""
Modified allocator: same algorithm, but picking the next cheapest bit
with a min-heap (priority queue) instead of an O(N) scan each step.

Why this is faster: `allocate_bits_scan` rebuilds the full cost array
and scans all N tones on every single bit it assigns. A heap keeps the
"cheapest available bit" on top, so each step is O(log N) (push/pop)
instead of O(N). Total cost: O(B log N) instead of O(N * B), where B
is the total number of bits assigned.

Tie-breaking: Python's heapq compares tuples element-by-element, so a
heap of (cost, tone_index) tuples picks the smallest cost first and,
on a tie, the smallest tone_index -- this is exactly the same
"first-index breaks ties" rule used by np.argmin in the scan version,
so the two implementations must produce identical allocations.
"""

import heapq

import numpy as np


def allocate_bits_heap(g, gamma=1.0, energy_budget=3.0, bmax=None):
    """Same contract and return values as allocate_bits_scan, but
    implemented with a priority queue instead of a full-array scan.
    """
    g = np.asarray(g, dtype=float)
    if np.any(g <= 0):
        raise ValueError("g must be strictly positive for every tone")
    n = g.shape[0]
    cap = np.inf if bmax is None else bmax

    bits = np.zeros(n, dtype=int)
    cost = gamma / g
    remaining = float(energy_budget)

    # heap entries: (next_bit_cost, tone_index). Every tone starts
    # eligible (unless bmax == 0), so we push one entry per tone.
    heap = []
    for i in range(n):
        if bits[i] < cap:
            heapq.heappush(heap, (cost[i], i))

    while heap:
        next_cost, i = heap[0]  # peek at the cheapest available bit
        if next_cost > remaining:
            break
        heapq.heappop(heap)
        remaining -= next_cost
        bits[i] += 1
        cost[i] *= 2.0
        if bits[i] < cap:
            # push this tone's *new* next-bit cost back in -- this is
            # the "lazy update" that keeps a heap correct here: we
            # never mutate an entry in place, we just add a fresher one.
            heapq.heappush(heap, (cost[i], i))

    energy_used = float(energy_budget) - remaining
    return bits, energy_used
