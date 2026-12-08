"""Synthetic signals used by the tests, the self-test and the benchmarks."""
from __future__ import annotations

import numpy as np
from scipy import signal



_VOWELS_M = {"i": (270, 2290, 3010), "e": (530, 1840, 2480), "a": (730, 1090, 2440),
             "o": (570, 840, 2410), "u": (300, 870, 2240), "ʌ": (640, 1190, 2390)}


_VOWELS_F = {"i": (310, 2790, 3310), "e": (610, 2330, 2990), "a": (850, 1220, 2810),
             "o": (590, 920, 2710), "u": (370, 950, 2670), "ʌ": (760, 1400, 2780)}


def synth_voice(f0: float, sex: str = "M", falsetto: bool = False, dur: float = 0.38,
                sr: int = 16000, seed: int = 0) -> np.ndarray:
    """Source-filter synthetic utterance: six vowels separated by short pauses.

    sex "M" uses male formants, "F" female ones. `falsetto=True` keeps the speaker's
    vocal tract but uses a near-sinusoidal glottal source (steep spectral tilt).
    """
    rng = np.random.default_rng(seed)
    table = _VOWELS_M if sex == "M" else _VOWELS_F
    f4 = 3500.0 if sex == "M" else 4050.0
    out = []
    for fm in table.values():
        n = int(dur * sr)
        # F0 contour with slow vibrato + jitter
        t = np.arange(n) / sr
        inst = f0 * (1 + 0.02 * np.sin(2 * np.pi * 4.5 * t) + 0.004 * rng.standard_normal(n).cumsum() / 50)
        phase = np.cumsum(inst) / sr
        pulses = np.diff(np.floor(phase), prepend=0) > 0
        src = pulses.astype(np.float64)
        # glottal shaping: -12 dB/oct (modal) or steeper low-pass (falsetto)
        for _ in range(2):
            src = signal.lfilter([1.0], [1.0, -0.95], src)
        if falsetto:
            sos = signal.butter(2, min(2.2 * f0, 0.45 * sr), btype="low", fs=sr, output="sos")
            src = signal.sosfilt(sos, src) * 3.0 + 0.002 * rng.standard_normal(n)
        y = src
        for k, fc in enumerate((*fm, f4)):
            bw = 60 + 40 * k
            rr = np.exp(-np.pi * bw / sr)
            th = 2 * np.pi * fc / sr
            y = signal.lfilter([1 - rr], [1, -2 * rr * np.cos(th), rr * rr], y)
        y = signal.lfilter([1.0, -1.0], [1.0], y)                    # lip radiation
        y *= np.hanning(n) ** 0.3
        out += [y / (np.max(np.abs(y)) + 1e-9) * 0.5, np.zeros(int(0.08 * sr))]
    return np.concatenate(out).astype(np.float32)


def _pink_noise(n: int, rng) -> np.ndarray:
    w = rng.standard_normal(n)
    b = signal.lfilter([0.049922035, -0.095993537, 0.050612699, -0.004408786],
                       [1, -2.494956002, 2.017265875, -0.522189400], w)
    return b / (np.std(b) + 1e-12)
