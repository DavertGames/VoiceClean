"""Objective speech-enhancement metrics against a *clean reference*.

``si_sdr``, ``snr_db`` and ``segmental_snr_db`` are dependency-free. ``stoi`` and
``pesq_wb`` wrap the optional third-party packages ``pystoi`` and ``pesq``
(``pip install "voiceclean[eval]"``); they return ``None`` when the package is missing so
that benchmark scripts can degrade gracefully.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

_EPS = 1e-12


def _align(est: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    est = np.asarray(est, dtype=np.float64).ravel()
    ref = np.asarray(ref, dtype=np.float64).ravel()
    n = min(len(est), len(ref))
    if n == 0:
        raise ValueError("signals must not be empty")
    return est[:n], ref[:n]


def si_sdr(est: np.ndarray, ref: np.ndarray) -> float:
    """Scale-invariant signal-to-distortion ratio in dB (Le Roux et al., ICASSP 2019).

    Invariant to the gain of ``est``, so a denoiser cannot "win" by just changing the level.
    """
    est, ref = _align(est, ref)
    est = est - est.mean()
    ref = ref - ref.mean()
    target = (np.dot(est, ref) / (np.dot(ref, ref) + _EPS)) * ref
    err = est - target
    return float(10 * np.log10((np.sum(target ** 2) + _EPS) / (np.sum(err ** 2) + _EPS)))


def snr_db(est: np.ndarray, ref: np.ndarray) -> float:
    """Plain SNR in dB: ``10 log10(|ref|^2 / |est - ref|^2)`` (level-sensitive)."""
    est, ref = _align(est, ref)
    return float(10 * np.log10((np.sum(ref ** 2) + _EPS) / (np.sum((est - ref) ** 2) + _EPS)))


def segmental_snr_db(est: np.ndarray, ref: np.ndarray, sr: int, win_s: float = 0.032,
                     lo: float = -10.0, hi: float = 35.0) -> float:
    """Segmental SNR (dB): mean of per-frame SNRs clipped to ``[lo, hi]``.

    Frames where the reference is silent are skipped (their SNR is meaningless).
    """
    est, ref = _align(est, ref)
    n = max(int(win_s * sr), 16)
    m = len(ref) // n
    if m == 0:
        return snr_db(est, ref)
    r = ref[: m * n].reshape(m, n)
    e = est[: m * n].reshape(m, n)
    p_ref = np.sum(r ** 2, axis=1)
    active = p_ref > 1e-6 * max(p_ref.max(), _EPS)
    if not active.any():
        return float("nan")
    p_err = np.sum((e - r) ** 2, axis=1)
    snr = 10 * np.log10((p_ref[active] + _EPS) / (p_err[active] + _EPS))
    return float(np.mean(np.clip(snr, lo, hi)))


def stoi(ref: np.ndarray, est: np.ndarray, sr: int, extended: bool = False) -> Optional[float]:
    """Short-Time Objective Intelligibility in [0, 1], or ``None`` if ``pystoi`` is missing."""
    try:
        from pystoi import stoi as _stoi
    except ImportError:
        return None
    est, ref = _align(est, ref)
    return float(_stoi(ref, est, sr, extended=extended))


def pesq_wb(ref: np.ndarray, est: np.ndarray, sr: int = 16000) -> Optional[float]:
    """Wide-band PESQ (ITU-T P.862.2) at 16 kHz, or ``None`` if ``pesq`` is missing."""
    try:
        from pesq import pesq as _pesq
    except ImportError:
        return None
    if sr != 16000:
        raise ValueError("wide-band PESQ requires 16 kHz audio")
    est, ref = _align(est, ref)
    try:
        return float(_pesq(sr, ref.astype(np.float32), est.astype(np.float32), "wb"))
    except Exception:       # pesq raises on silent / too-short segments
        return None


# ============================================================================
# Alpha 1.0: metrics that separate *noise removal* from *speech damage*
# ============================================================================
# The v2.1 "dynamic SNR gain" (P95 - P10 of frame levels) is not an SNR: a hard noise gate that
# lowers SI-SDR scores +150 dB on it. The functions below report the two quantities that
# actually trade off - attenuation of the noise and distortion of the speech - separately.

LEVEL_FLOOR_DB = -100.0        # frame levels are clamped here (digital silence is not "-180 dB")


FRAME_DB_BLOCK = 2_000         # frames per block (~1 min of audio): keeps the temporary float64 array small


def _frame_db(x: np.ndarray, sr: int, win_s: float = 0.032) -> np.ndarray:
    n = max(int(win_s * sr), 16)
    m = len(x) // n
    if m < 2:
        return np.array([max(20 * np.log10(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)) + 1e-12),
                             LEVEL_FLOOR_DB)])
    out = np.empty(m)
    for a in range(0, m, FRAME_DB_BLOCK):
        b = min(m, a + FRAME_DB_BLOCK)
        fr = np.asarray(x[a * n: b * n], dtype=np.float64).reshape(b - a, n)
        out[a:b] = np.maximum(20 * np.log10(np.sqrt(np.mean(fr ** 2, axis=1)) + 1e-12), LEVEL_FLOOR_DB)
    return out


def noise_speech_split(x: np.ndarray, y: np.ndarray, sr: int) -> dict:
    """Reference-free before/after comparison of an input ``x`` and its processed version ``y``.

    Frames of the *input* are split by level, relative to its own dynamic range (so it also
    works at low SNR, where a fixed "+15 dB" rule finds no speech frames at all): with
    ``floor`` = 10th percentile and ``top`` = 95th percentile of the frame levels, "quiet" frames
    are <= ``floor + max(3, 15 % of range)`` and "active" frames >= ``floor + max(4, 40 % of range)``.

    * ``noise_attenuation_db``   - mean level drop in the quiet frames (what was removed);
    * ``speech_level_change_db`` - mean level change in the active frames (what it cost;
                                   a gentle -1..-3 dB is normal, below -6 dB flags ``over_suppression``);
    * ``noise_floor_*``          - P10 level before/after, clamped at -100 dBFS.

    These are *estimates*: a gate that also mutes weak speech can still look good here. Use
    ``speech_leakage_pct`` and, with a clean reference, :func:`shadow_metrics`.
    """
    n = min(len(x), len(y))
    lx, ly = _frame_db(np.asarray(x)[:n], sr), _frame_db(np.asarray(y)[:n], sr)
    floor, top = float(np.percentile(lx, 10)), float(np.percentile(lx, 95))
    rng = max(top - floor, 0.0)
    quiet = lx <= floor + max(3.0, 0.15 * rng)
    active = lx >= floor + max(4.0, 0.40 * rng)
    att = float(np.mean(lx[quiet] - ly[quiet])) if quiet.any() else 0.0
    sp = float(np.mean(ly[active] - lx[active])) if active.any() else 0.0
    return {
        "noise_attenuation_db": att,
        "speech_level_change_db": sp,
        "over_suppression": bool(active.any() and sp < -6.0),
        "noise_floor_before_db": floor,
        "noise_floor_after_db": float(np.percentile(ly, 10)),
        "noise_floor_reduction_db": floor - float(np.percentile(ly, 10)),
        "active_frames": int(active.sum()), "quiet_frames": int(quiet.sum()),
    }


def speech_leakage_pct(x: np.ndarray, removed: np.ndarray, sr: int, max_s: float = 60.0) -> Optional[float]:
    """Share of the input's voiced frames that are *also* voiced in the removed signal (%).

    Voicing is detected with YIN. If the "noise only" signal contains periodic (voiced)
    energy, speech is leaking into what the denoiser threw away. ``None`` when the input has
    no voiced frames. Looks at the first ``max_s`` seconds.
    """
    from scipy import signal as sg

    from .voice import FRAME, HOP_A, TS_ANALYSIS, _yin
    k = int(max_s * sr)

    def prep(a):
        a = np.asarray(a)[:k].astype(np.float64)          # slice first: never convert a whole long file
        return sg.resample_poly(a, TS_ANALYSIS, sr) if sr != TS_ANALYSIS else a

    xi, ri = prep(x), prep(removed)
    n_fr = (min(len(xi), len(ri)) - FRAME) // HOP_A + 1
    if n_fr < 8:
        return None
    idx = np.arange(FRAME)[None, :] + HOP_A * np.arange(n_fr)[:, None]
    rms_x = np.sqrt(np.mean(xi[idx] ** 2, axis=1))
    rms_r = np.sqrt(np.mean(ri[idx] ** 2, axis=1))
    thr = max(0.12 * np.percentile(rms_x, 95), 1e-6)
    v_in = v_rm = 0
    for i in range(n_fr):
        if rms_x[i] >= thr and _yin(xi[idx[i]] - xi[idx[i]].mean(), TS_ANALYSIS) is not None:
            v_in += 1
        if rms_r[i] >= thr and _yin(ri[idx[i]] - ri[idx[i]].mean(), TS_ANALYSIS) is not None:
            v_rm += 1
    return None if v_in == 0 else float(100.0 * v_rm / v_in)


def kurtosis_ratio(noise_before: np.ndarray, noise_after: np.ndarray, sr: int) -> float:
    """Musical-noise indicator: kurtosis of the power spectrogram after / before (Uemura et al.).

    ~1 means the residual noise has the same statistics as the original; values well above 1
    mean isolated spectral peaks ("musical noise"). An objective *indicator*, not a listening test.
    """
    from scipy import signal as sg
    nfft = max(int(2 ** np.ceil(np.log2(0.032 * sr))), 16)
    hop = nfft // 4

    def kurt(sig):
        _, _, z = sg.stft(np.asarray(sig, np.float64), fs=sr, window="hann", nperseg=nfft,
                          noverlap=nfft - hop, boundary=None)
        p = np.abs(z) ** 2
        m2 = np.mean(p ** 2, axis=1)
        m1 = np.mean(p, axis=1)
        return float(np.mean(m2 / np.maximum(m1 ** 2, 1e-30)))

    return kurt(noise_after) / max(kurt(noise_before), 1e-12)


def shadow_metrics(clean: np.ndarray, noise: np.ndarray, gain: np.ndarray, sr: int,
                   n_fft: Optional[int] = None) -> dict:
    """Noise reduction and speech distortion measured *separately* with the shadow-filter method.

    ``gain`` is the time-frequency gain the denoiser estimated from ``clean + noise``
    (``info['gain']``). Applying that same gain to the clean speech and to the noise on their
    own gives the exact effect on each component:

    * ``noise_reduction_db``   - 10 log10( |n|^2 / |G n|^2 );
    * ``speech_distortion_db`` - 10 log10( |G s - s|^2 / |s|^2 ) (more negative = gentler);
    * ``snr_improvement_db``   - output SNR minus input SNR of the filtered components;
    * ``kurtosis_ratio``       - musical-noise indicator of the filtered noise.
    """
    from scipy import signal as sg

    from .denoise import HPF_HZ, apply_mask
    clean = np.asarray(clean, np.float64)
    noise = np.asarray(noise, np.float64)[: len(clean)]
    sos = sg.butter(4, HPF_HZ, btype="highpass", fs=sr, output="sos")
    padlen = min(3 * (2 * sos.shape[0] + 1), len(clean) - 1)
    s0 = sg.sosfiltfilt(sos, clean - clean.mean(), padlen=padlen)
    n0 = sg.sosfiltfilt(sos, noise - noise.mean(), padlen=padlen)
    s_f, n_f = apply_mask(s0, sr, gain, n_fft), apply_mask(n0, sr, gain, n_fft)
    def e(a):
        return float(np.sum(a ** 2) + _EPS)
    return {
        "noise_reduction_db": 10 * np.log10(e(n0) / e(n_f)),
        "speech_distortion_db": 10 * np.log10(e(s_f - s0) / e(s0)),
        "snr_improvement_db": 10 * np.log10(e(s_f) / e(n_f)) - 10 * np.log10(e(s0) / e(n0)),
        "kurtosis_ratio": kurtosis_ratio(n0, n_f, sr),
    }
