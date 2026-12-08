"""Voice-chain utilities that complement the denoiser: hum removal, declicking, de-essing.

All functions take a mono ``(n,)`` signal and return ``(processed, info)``; on any input they
fail *safe* (the signal is returned unchanged with an explanatory ``info['applied'] = False``).
Run order in the CLI: hum -> declick -> denoise -> de-ess -> loudness / limiter.
"""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.interpolate import PchipInterpolator


def _check(x, sr: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("expected a non-empty, finite mono (n,) signal")
    if sr <= 0:
        raise ValueError("sample rate must be positive")
    return x


# ----------------------------------------------------------------------------
# Hum removal
# ----------------------------------------------------------------------------
def _prominence_db(f: np.ndarray, p: np.ndarray, f0: float, half: float = 0.6):
    """Peak level at ``f0`` (+- ``half`` Hz) over the median of its surroundings, and the peak freq."""
    near = (f >= f0 - half) & (f <= f0 + half)
    ring = ((f >= f0 - 8) & (f < f0 - 2)) | ((f > f0 + 2) & (f <= f0 + 8))
    if not near.any() or ring.sum() < 4:
        return -np.inf, f0
    k = np.argmax(p[near])
    fpk = float(f[near][k])
    return float(10 * np.log10(p[near][k] / (np.median(p[ring]) + 1e-30))), fpk


def detect_hum(x: np.ndarray, sr: int, candidates=(50.0, 60.0), n_harm: int = 4):
    """Return ``(mains_hz or None, mean_prominence_db)`` using a high-resolution spectrum."""
    x = _check(x, sr)
    nper = int(min(len(x), 8 * sr))
    f, p = signal.welch(x - x.mean(), fs=sr, nperseg=nper, window="hann")
    best, best_val = None, -np.inf
    for c in candidates:
        vals = [_prominence_db(f, p, k * c)[0] for k in range(1, n_harm + 1) if k * c < 0.45 * sr]
        if not vals:
            continue
        v = float(np.mean(sorted(vals, reverse=True)[:3]))       # robust to a missing harmonic
        if v > best_val:
            best, best_val = c, v
    return best, best_val


def remove_hum(x, sr: int, mains=None, q: float = 35.0, min_prominence_db: float = 10.0,
               max_harmonics: int = 12, max_hz: float = 1500.0):
    """Notch out mains hum (50 or 60 Hz) and its harmonics, zero-phase.

    ``mains`` = 50 / 60 or ``None`` (auto-detect). Only harmonics whose spectral peak stands
    ``min_prominence_db`` above their surroundings are notched, at their *measured* frequency
    (mains drifts by a fraction of a Hz), so speech harmonics are not touched when no hum is present.
    Returns ``(y, info)`` with ``mains``, ``notches`` (list of Hz) and ``applied``.
    """
    x = _check(x, sr)
    if len(x) < 2 * sr // 2:                                    # < 1 s: not enough resolution
        return x.copy(), {"applied": False, "mains": None, "notches": [], "reason": "too short"}
    if mains is None:
        mains, prom = detect_hum(x, sr)
        if mains is None or prom < min_prominence_db:
            return x.copy(), {"applied": False, "mains": None, "notches": [], "prominence_db": prom}
    nper = int(min(len(x), 8 * sr))
    f, p = signal.welch(x - x.mean(), fs=sr, nperseg=nper, window="hann")
    y, notches = x.copy(), []
    for k in range(1, max_harmonics + 1):
        f0 = k * float(mains)
        if f0 > min(max_hz, 0.45 * sr):
            break
        prom, fpk = _prominence_db(f, p, f0)
        if prom >= min_prominence_db:
            b, a = signal.iirnotch(fpk, q, fs=sr)
            sos = signal.tf2sos(b, a)
            y = signal.sosfiltfilt(sos, y, padlen=min(3 * len(sos) * 2 + 3, len(y) - 1))
            notches.append(round(fpk, 2))
    return y, {"applied": bool(notches), "mains": float(mains), "notches": notches}


# ----------------------------------------------------------------------------
# Declick
# ----------------------------------------------------------------------------
def declick(x, sr: int, sensitivity: float = 10.0, max_gap_ms: float = 3.0):
    """Detect and repair short impulsive clicks / pops.

    Detection: the second difference of the signal is compared with a *local* robust scale
    (median of |d2| per 20 ms block, taken over 3 neighbouring blocks); samples above
    ``sensitivity`` x scale are clicks. Gaps longer than ``max_gap_ms`` are left alone (they are
    not clicks). Repair: monotone-cubic (PCHIP) interpolation across the gap.
    Returns ``(y, info)`` with ``n_clicks`` and ``repaired_samples``.
    """
    x = _check(x, sr)
    n = len(x)
    if n < 64:
        return x.copy(), {"applied": False, "n_clicks": 0, "repaired_samples": 0}
    d2 = np.abs(np.diff(x, 2, prepend=x[0], append=x[-1]))[1:-1] if n > 2 else np.zeros(n)
    d2 = np.concatenate([[0.0], d2, [0.0]])[:n]
    blk = max(int(0.02 * sr), 8)
    m = n // blk
    if m < 1:
        return x.copy(), {"applied": False, "n_clicks": 0, "repaired_samples": 0}
    med = np.median(d2[: m * blk].reshape(m, blk), axis=1)
    padm = np.concatenate([[med[0]], med, [med[-1]]])
    scale = np.maximum.reduce([padm[:-2], padm[1:-1], padm[2:]])
    scale = np.repeat(scale, blk)
    scale = np.concatenate([scale, np.full(n - len(scale), scale[-1])])
    floor = 1e-4 * max(np.max(np.abs(x)), 1e-9)
    flag = d2 > np.maximum(sensitivity * 1.4826 * scale, floor)
    if not flag.any():
        return x.copy(), {"applied": False, "n_clicks": 0, "repaired_samples": 0}
    flag = np.convolve(flag.astype(float), np.ones(5), "same") > 0       # widen by 2 samples
    max_gap = int(max_gap_ms * 1e-3 * sr)
    edges = np.diff(np.concatenate([[0], flag.astype(int), [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    bad = np.zeros(n, bool)
    n_clicks = 0
    for s, e in zip(starts, ends):
        if e - s <= max_gap:
            bad[s:e] = True
            n_clicks += 1
    if not bad.any():
        return x.copy(), {"applied": False, "n_clicks": 0, "repaired_samples": 0}
    idx = np.arange(n)
    good = ~bad
    y = x.copy()
    y[bad] = PchipInterpolator(idx[good], x[good], extrapolate=True)(idx[bad])
    return y, {"applied": True, "n_clicks": n_clicks, "repaired_samples": int(bad.sum())}


# ----------------------------------------------------------------------------
# De-esser
# ----------------------------------------------------------------------------
def deess(x, sr: int, f_lo: float = 4500.0, f_hi: float = 9000.0, threshold_db: float = -12.0,
          ratio: float = 4.0, max_reduction_db: float = 12.0):
    """Split-band de-esser: attenuates only the sibilant band, only while it dominates.

    The level of the band ``f_lo``-``f_hi`` is compared with the broadband level (10 ms frames).
    When ``band - total`` exceeds ``threshold_db`` the band is turned down by
    ``(excess)(1 - 1/ratio)`` dB (at most ``max_reduction_db``), with 1 ms attack / 25 ms release
    smoothing. ``y = x - band + g * band``, so ``g = 1`` leaves the signal bit-identical.
    Needs ``sr >= 16 kHz``; otherwise returns the input unchanged.
    """
    x = _check(x, sr)
    f_hi = min(f_hi, 0.45 * sr)
    if f_hi <= f_lo * 1.2:
        return x.copy(), {"applied": False, "reason": "sample rate too low for a sibilant band",
                          "max_reduction_db": 0.0}
    sos = signal.butter(4, [f_lo, f_hi], btype="bandpass", fs=sr, output="sos")
    band = signal.sosfiltfilt(sos, x, padlen=min(60, len(x) - 1))
    win = max(int(0.010 * sr), 8)
    kern = np.ones(win) / win
    e_b = np.sqrt(np.convolve(band ** 2, kern, "same") + 1e-14)
    e_t = np.sqrt(np.convolve(x ** 2, kern, "same") + 1e-14)
    rel_db = 20 * np.log10(e_b / e_t)
    gate = e_t > 10 ** (-60 / 20) * max(np.max(np.abs(x)), 1e-9)     # ignore near-silence
    red_db = np.where(gate, np.clip((rel_db - threshold_db) * (1 - 1 / ratio), 0, max_reduction_db), 0.0)
    a_att = np.exp(-1.0 / max(0.001 * sr, 1.0))
    a_rel = np.exp(-1.0 / max(0.025 * sr, 1.0))
    sm = np.empty_like(red_db)
    cur = 0.0
    for i, v in enumerate(red_db):
        cur = a_att * cur + (1 - a_att) * v if v > cur else a_rel * cur + (1 - a_rel) * v
        sm[i] = cur
    g = 10 ** (-sm / 20)
    y = x - band + g * band
    return y, {"applied": bool(sm.max() > 0.1), "max_reduction_db": float(sm.max()),
               "band_hz": (float(f_lo), float(f_hi))}
