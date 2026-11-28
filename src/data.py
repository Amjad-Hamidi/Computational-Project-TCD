"""
Synthetic DMT (discrete multitone) channel generator for the Track D
(bit-loading) project.

This follows the "Page 3: synthetic channels and evaluation" section of
the course's math guide for Campello (1999), "Practical Bit Loading
for DMT".

What this models
-----------------
A multipath channel is a sum of a few delayed, randomly-weighted
"taps". Taking the Fourier transform of those taps gives the
channel's response at each of the `tones` (subcarriers) -- some tones
end up with a strong response, others weak, which is exactly why bit
loading (giving more bits to the good tones) is useful.

We never hand the allocator the *true* channel-to-noise ratio in a
real evaluation -- we only let it see an *estimate* (`g_hat`), built
from noisy pilot observations, the same way a real receiver would.
`g_true` is kept only so we can judge, after the fact, how close the
estimate was.
"""

import numpy as np


def make_loading_case(seed, tones=64, taps=8, noise_var=0.1, pilots=20):
    """Generate one synthetic channel-to-noise-ratio (g) case.

    Parameters
    ----------
    seed : int
        Seed for the random generator -- use a *different* seed for
        every independent case (e.g. development vs validation vs
        test channels), so the draws don't secretly share randomness.
    tones : int
        Number of DMT subcarriers, N in the math guide.
    taps : int
        Number of multipath taps used to build the channel. More taps
        with decaying power (see below) looks more like a real,
        frequency-selective channel.
    noise_var : float
        Noise variance used both for the pilot observations and for
        the calibration (noise-only) observations.
    pilots : int
        Number of pilot symbols averaged to estimate the channel.
        More pilots -> a less noisy g_hat.

    Returns
    -------
    g_true : np.ndarray, shape (tones,)
        The channel-to-noise ratio the allocator would see under
        perfect (noise-free) channel knowledge. Useful only as an
        "oracle" reference -- never pass this to code you are
        pretending is a realistic receiver.
    g_hat : np.ndarray, shape (tones,)
        The *estimated* channel-to-noise ratio, built the way a real
        receiver would: from noisy pilot observations and a separate
        noise-variance calibration. This is what the allocator
        actually gets as input in a fair evaluation.
    """
    rng = np.random.default_rng(seed)

    # Tap powers decay geometrically and are normalized to sum to 1,
    # so "power" below is a probability-like weighting across taps.
    power = np.exp(-np.arange(taps) / 2.0)
    power /= power.sum()

    # Each tap is a complex number: real and imaginary parts are drawn
    # independently and scaled by sqrt(power/2) each, so the *squared
    # magnitude* of tap k has expected value power[k].
    channel_taps = np.sqrt(power / 2) * (
        rng.normal(size=taps) + 1j * rng.normal(size=taps)
    )

    # The frequency-domain channel response at each tone is the
    # Fourier transform of the tap sequence (zero-padded to `tones`).
    h = np.fft.fft(channel_taps, n=tones)

    # --- Pilot observations: y = h + noise, averaged over `pilots` ---
    # This is what lets a receiver *estimate* h without ever seeing it
    # directly. Complex noise is built the same way as the taps: real
    # and imaginary parts independent, each scaled by sqrt(noise_var/2).
    noise = np.sqrt(noise_var / 2) * (
        rng.normal(size=(pilots, tones)) + 1j * rng.normal(size=(pilots, tones))
    )
    h_hat = (h[None, :] + noise).mean(axis=0)

    # --- Independent noise-only observations, used only to estimate
    # the noise variance itself (a separate "calibration" step) ---
    noise_only = np.sqrt(noise_var / 2) * (
        rng.normal(size=(pilots, tones)) + 1j * rng.normal(size=(pilots, tones))
    )
    variance_hat = np.mean(np.abs(noise_only) ** 2, axis=0)

    g_true = np.abs(h) ** 2 / noise_var
    # np.maximum(..., 1e-12) is a numerical floor: it stops a division
    # by (near) zero if a calibration draw happens to be tiny.
    g_hat = np.abs(h_hat) ** 2 / np.maximum(variance_hat, 1e-12)
    return g_true, np.maximum(g_hat, 1e-12)
