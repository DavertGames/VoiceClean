"""Loudness (ITU-R BS.1770-4 / EBU R128), loudness matching and a look-ahead peak limiter.

* :func:`integrated_lufs` - gated integrated loudness of a mono or multichannel signal.
* :func:`match_loudness`   - gain that makes ``b`` as loud as ``a`` (for fair A/B listening:
                             the louder version always *sounds* better).
* :func:`normalize_loudness` - bring a signal to a target LUFS and keep it under a peak ceiling.
* :func:`true_peak_db`     - 4x oversampled peak estimate in dBTP.
* :func:`limit_peak`       - transparent look-ahead limiter.

The K-weighting filters are designed for any sample rate from the parameters that reproduce
the normative 48 kHz coefficients (checked by ``tests/test_loudness.py``).
This module is a measurement aid, not a certified meter.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

# Normative BS.1770 K-weighting biquads at 48 kHz (stage 1: high shelf, stage 2: RLB high-pass).
_FS_REF = 48000
_STAGE1 = ([1.53512485958697, -2.69169618940638, 1.19839281085285],
           [1.0, -1.69065929318241, 0.73248077421585])
_STAGE2 = ([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621])
ABS_GATE_LUFS = -70.0
REL_GATE_LU = -10.0


def _redesign(b, a, sr: int):
    """Re-discretise a 48 kHz biquad at ``sr``: invert the bilinear transform to the analog
    prototype, then apply the bilinear transform at the new rate. Exact at 48 kHz."""
    z, p, k = signal.tf2zpk(b, a)
    if sr == _FS_REF:
        return np.asarray(b, float), np.asarray(a, float)
    fs2 = 2.0 * _FS_REF
    zs, ps = fs2 * (z - 1) / (z + 1), fs2 * (p - 1) / (p + 1)
    ks = k * np.real(np.prod(fs2 - ps) / np.prod(fs2 - zs))
    zd, pd, kd = signal.bilinear_zpk(zs, ps, ks, sr)
    return signal.zpk2tf(zd, pd, kd)


def _k_weighting_sos(sr: int) -> np.ndarray:
    rows = []
    for b, a in (_STAGE1, _STAGE2):
        bb, aa = _redesign(b, a, sr)
        rows.append(np.concatenate([np.real(bb) / np.real(aa[0]), np.real(aa) / np.real(aa[0])]))
    return np.vstack(rows)


def k_weighting_ba(sr: int):
    """The two K-weighting biquads as ``[(b, a), (b, a)]`` (for tests / inspection)."""
    sos = _k_weighting_sos(sr)
    return [(s[:3], s[3:]) for s in sos]


def _as_2d(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.size == 0:
        raise ValueError("expected a non-empty (n,) or (n, channels) signal")
    return x


def integrated_lufs(x, sr: int) -> float:
    """Gated integrated loudness in LUFS (BS.1770-4, channels weighted 1.0 each).

    Returns ``-inf`` for silence or signals shorter than one 400 ms block.
    """
    x = _as_2d(x)
    y = signal.sosfilt(_k_weighting_sos(sr), x, axis=0)
    blk, step = int(round(0.400 * sr)), int(round(0.100 * sr))
    if len(y) < blk:
        return float("-inf")
    n = (len(y) - blk) // step + 1
    idx = np.arange(blk)[None, :] + step * np.arange(n)[:, None]
    ms = np.sum(np.mean(y[idx] ** 2, axis=1), axis=1)            # (n,) summed over channels
    with np.errstate(divide="ignore"):
        lk = -0.691 + 10 * np.log10(ms)
    keep = lk > ABS_GATE_LUFS
    if not keep.any():
        return float("-inf")
    rel = -0.691 + 10 * np.log10(np.mean(ms[keep])) + REL_GATE_LU
    keep &= lk > rel
    if not keep.any():
        return float("-inf")
    return float(-0.691 + 10 * np.log10(np.mean(ms[keep])))


def true_peak_db(x, oversample: int = 4) -> float:
    """Approximate true peak (dBTP) via ``oversample``-times polyphase oversampling."""
    x = _as_2d(x)
    up = signal.resample_poly(x, oversample, 1, axis=0)
    return float(20 * np.log10(max(np.max(np.abs(up)), 1e-12)))


def match_loudness(reference, other, sr: int) -> float:
    """Linear gain to apply to ``other`` so that its loudness equals that of ``reference``.

    Falls back to RMS matching when a LUFS value is undefined (very short / silent audio).
    """
    lr, lo = integrated_lufs(reference, sr), integrated_lufs(other, sr)
    if np.isfinite(lr) and np.isfinite(lo):
        return float(10 ** ((lr - lo) / 20))
    rr = np.sqrt(np.mean(np.asarray(reference, np.float64) ** 2))
    ro = np.sqrt(np.mean(np.asarray(other, np.float64) ** 2))
    return float(rr / ro) if ro > 1e-12 else 1.0


def limit_peak(x, sr: int, ceiling_db: float = -1.0, lookahead_ms: float = 5.0,
               release_ms: float = 60.0) -> np.ndarray:
    """Look-ahead peak limiter: gain is reduced *before* a peak, smoothly, and released slowly.

    Output samples never exceed ``ceiling_db`` (sample peak); use :func:`true_peak_db` to check
    inter-sample peaks. Mono ``(n,)`` or multichannel ``(n, ch)`` (gain linked across channels).
    """
    x = np.asarray(x, dtype=np.float64)
    two_d = _as_2d(x)
    ceil = 10 ** (ceiling_db / 20)
    peak = np.max(np.abs(two_d), axis=1)
    need = np.minimum(1.0, ceil / np.maximum(peak, 1e-12))
    if need.min() >= 1.0:
        return x.astype(np.float32)
    la = max(1, int(lookahead_ms * 1e-3 * sr))
    # 1) minimum over the look-ahead window, 2) smooth with a window of the same length so the
    # gain ramps down before the peak and the minimum is preserved, 3) slow release.
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    g = minimum_filter1d(np.concatenate([np.ones(la), need]), size=2 * la + 1)[la:la + len(need)]
    g = uniform_filter1d(g, size=la + 1, mode="nearest")
    rel = np.exp(-1.0 / max(release_ms * 1e-3 * sr, 1.0))
    out = np.empty_like(g)
    cur = 1.0
    for i, v in enumerate(g):                   # instant attack (already ramped), slow release
        cur = v if v < cur else rel * cur + (1 - rel) * v
        out[i] = cur
    out = np.minimum(out, need)                 # hard guarantee: never above the ceiling
    y = two_d * out[:, None]
    return (y[:, 0] if x.ndim == 1 else y).astype(np.float32)


def normalize_loudness(x, sr: int, target_lufs: float = -16.0, ceiling_db: float = -1.0):
    """Scale to ``target_lufs`` then limit to ``ceiling_db``. Returns ``(y, info)``.

    ``info`` has ``before_lufs``, ``after_lufs``, ``gain_db``, ``limited`` and ``true_peak_db``.
    Silent / too-short input is returned unchanged (``gain_db`` = 0).
    """
    x = np.asarray(x, dtype=np.float64)
    before = integrated_lufs(x, sr)
    if not np.isfinite(before):
        return x.astype(np.float32), {"before_lufs": before, "after_lufs": before, "gain_db": 0.0,
                                      "limited": False, "true_peak_db": true_peak_db(x)}
    gain_db = target_lufs - before
    y = x * 10 ** (gain_db / 20)
    limited = bool(np.max(np.abs(y)) > 10 ** (ceiling_db / 20))
    if limited:
        y = limit_peak(y, sr, ceiling_db)
    y = np.asarray(y, dtype=np.float32)
    return y, {"before_lufs": before, "after_lufs": integrated_lufs(y, sr), "gain_db": float(gain_db),
               "limited": limited, "true_peak_db": true_peak_db(y)}
