# Discrete Bit Loading — Scan vs Heap (Track D)

## What this does

Reproduces the discrete marginal-energy bit-loading core from
J. Campello (1999), *"Practical Bit Loading for DMT"* (Track D of the
EEP55C36 final project). Greedily assigns bits across DMT tones to
maximize total bits under an energy budget.

- **Baseline** (`src/baseline.py`): scans all tones for the cheapest
  next bit every step — O(N) per bit, O(N·B) total.
- **Modification** (`src/modified.py`): same algorithm, but uses a
  min-heap (priority queue) to find the cheapest next bit —
  O(log N) per bit, O(B·log N) total. **Same allocation, same energy
  used, faster.**

## Where things are

- `src/data.py` — synthetic DMT channel generator (`make_loading_case`)
- `src/baseline.py` — scan allocator (`allocate_bits_scan`)
- `src/modified.py` — heap allocator (`allocate_bits_heap`)
- `src/run_experiments.py` — runs both on the same cases, reports
  agreement + runtime, writes `results/*.csv`
- `tests/` — pytest checks (sanity checks from the math guide, feasibility,
  and scan-vs-heap agreement on 20+ random cases)
- `configs/smoke.json` — quick ~1s check (16, 64 tones)
- `configs/final.json` — full comparison (64, 256, 1024 tones, 20 cases each)

## Tested on

Python 3.11+, Linux/macOS/Windows. Dependencies: `numpy`, `pytest` (see
`requirements.txt`).

## Install & run

```sh
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# local checks (should show 27 passed)
python -m pytest tests/ -v

# quick smoke run (~1s)
python src/run_experiments.py --config configs/smoke.json

# full comparison (a few seconds)
python src/run_experiments.py --config configs/final.json
```

Each run prints a per-tone-count summary (mean runtime, speedup, any
disagreements) and writes a CSV to `results/` with one row per case:
tone count, seed, whether the two methods agreed, energy used, total
bits, and runtime for each method.

## Data, seeds, parameters

`make_loading_case(seed, tones, taps, noise_var, pilots)` builds a
synthetic multipath channel (random taps with decaying power → FFT →
per-tone channel-to-noise ratio), then estimates it from noisy pilot
observations — exactly like a real receiver would (the allocator never
sees the noise-free truth). Test seeds (100000+) are disjoint from any
seeds used while developing/debugging the code.

## Known discrepancy with the course math guide

The guide's printed sanity check claims `g=[1,1], Γ=1, E_max=3, cap≥2 →
bits=[2,1], energy=3`. Working through the guide's own cost model
(`e_i(b) = Γ/g_i · (2^b − 1)`), `bits=[2,1]` actually costs `e(2)+e(1)
= 3+1 = 4`, which exceeds `E_max=3` — infeasible. A brute-force check
over all `(b0, b1)` confirms the true optimum is `bits=[1,1]`,
`energy=2`, which is exactly what the published scan pseudocode
produces. `tests/test_baseline.py::test_guide_sanity_check_two_tones`
documents this with the brute-force reasoning; the test asserts the
mathematically correct value, not the guide's printed one.

## Limitations

- Isolates the discrete marginal-energy allocation core only — no
  acceleration tricks from the full Campello paper beyond the stated
  heap modification.
- `Γ` (gap) is a fixed engineering-model parameter, not fit from data.
- Agreement is checked empirically (27 tests, including 20 randomized
  cases) rather than proven as a general theorem in this repo.

## Assistance declaration

Baseline/modified algorithms and data generator follow the course's
Track D math guide (Campello 1999) and pseudocode as provided. Claude
(Anthropic) was used as a coding assistant for implementation,
docstrings, tests, and the experiment harness; the author reviewed,
ran, and can explain all code.
