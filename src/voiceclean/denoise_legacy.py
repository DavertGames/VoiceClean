"""FROZEN reference: the VoiceClean 2.1 denoiser, kept verbatim for A/B benchmarks.

Not used by the application. ``voiceclean.denoise`` is the maintained engine; this module
exists so that the benchmark harness can compare Alpha 1.0 against the previous algorithm
(centred sliding-minimum noise tracker, fixed bias, Gaussian gain smoothing) on identical data.
"""
from __future__ import annotations

import logging
import time
from typing import Callable, Optional

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter, minimum_filter1d
from scipy.special import exp1

from .audio import estimate_noise_floor_db, estimate_snr_db, stft_params

LOG = logging.getLogger("voiceclean.denoise_legacy")

NOISE_BIAS = 1.2            # bias compensation for the smoothed-minimum tracker (tuned on synthetic data)
NOISE_WIN_S = 1.5           # length of the sliding minimum window (s)
METHODS = ("wiener", "lsa")
LEVEL_MODES = ("none", "peak")

ProgressCb = Callable[[float, str], None]


def noise_psd(pw: np.ndarray, sr: int, hop: int) -> np.ndarray:
    """Noise power spectrogram from the noisy power spectrogram ``pw`` (bins x frames).

    Recursive smoothing -> sliding minimum (``NOISE_WIN_S``) x ``NOISE_BIAS`` -> 2-D smoothing.
    Two start-up artefacts are avoided (each left the first pause ~15 dB dirtier than later
    ones): the recursive filter starts from its steady state instead of zero, and the frames
    that overlap the STFT zero padding are excluded from the minimum.
    """
    b, a = [0.15], [1.0, -0.85]
    zi = signal.lfilter_zi(b, a)[None, :] * pw[:, :1]
    ps, _ = signal.lfilter(b, a, pw, axis=1, zi=zi)
    # The first/last frames overlap the STFT's zero padding and have artificially low power; keep
    # them out of the minimum and extend the edge values instead (otherwise ~4 dB extra bias there).
    edge = 4                                        # = n_fft / hop
    core = ps[:, edge:-edge] if ps.shape[1] > 2 * edge + 8 else ps
    win = int(np.clip(NOISE_WIN_S * sr / hop, 8, core.shape[1]))
    noise = minimum_filter1d(core, size=win, axis=1, mode="nearest")
    if core is not ps:
        noise = np.pad(noise, ((0, 0), (edge, edge)), mode="edge")
    noise = noise * NOISE_BIAS
    return np.maximum(gaussian_filter(noise, sigma=(2.0, 3.0)), 1e-12)


def denoise(x: np.ndarray, sr: int, strength: float = 1.0, method: str = "wiener",
            progress: Optional[ProgressCb] = None, n_fft: Optional[int] = None,
            level_match: str = "none"):
    """Return ``(clean, info)``.

    strength : suppression scale in [0.5, 2.0]
    method   : "wiener" (decision-directed Wiener) or "lsa" (Ephraim-Malah MMSE-LSA,
               smoother residual, slightly more aggressive on low-SNR bins).
    n_fft    : override the FFT size (default: ~32 ms window for ``sr``, see
               :func:`voiceclean.audio.stft_params`). Hop is always ``n_fft // 4``.
    level_match : "none" (default): the output is never re-scaled, so the level of the
               speech depends only on the gain rule (measured: speech comes out 1.5-3.4 dB
               below the input level at 10-0 dB SNR, the usual cost of noise over-estimation).
               "peak" rescales the output peak to the input peak (the v2.0 behaviour); it
               happens to restore level on clean-ish input but is fragile: it follows
               whatever the loudest sample is, so a single click in the noise shifted the
               speech level by 3 dB in the test.

    Noise tracking uses recursive smoothing followed by a sliding minimum with a fixed
    bias compensation (a simplified relative of Martin's minimum statistics, *not* the
    full optimal-smoothing algorithm). The a-priori SNR is estimated with the
    decision-directed approach, which strongly reduces musical noise.

    Raises ``ValueError`` for empty, non-1-D or non-finite input or an unknown method.
    Inputs shorter than a few analysis frames are reflect-padded internally and
    trimmed back, so the output always has the input's length.
    """
    cb = progress or (lambda p, msg="": None)
    t_start = time.perf_counter()
    method = method.lower()
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r} (choose from {METHODS})")
    if level_match not in LEVEL_MODES:
        raise ValueError(f"unknown level_match {level_match!r} (choose from {LEVEL_MODES})")
    strength = float(np.clip(strength, 0.5, 2.0))

    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"expected a mono (1-D) signal, got shape {x.shape}")
    if x.size == 0:
        raise ValueError("input signal is empty")
    if not np.all(np.isfinite(x)):
        raise ValueError("input signal contains NaN or inf")

    n_orig = x.size
    nfft, hop = (stft_params(sr) if n_fft is None else (int(n_fft), int(n_fft) // 4))
    x = x - np.mean(x)                                           # DC removal
    peak_in = float(min(np.max(np.abs(x)), 0.99))
    min_len = 4 * nfft
    xw = np.pad(x, (0, min_len - n_orig), mode="reflect") if n_orig < min_len else x
    if n_orig < min_len:
        LOG.debug("input of %d samples is shorter than %d; padding", n_orig, min_len)

    cb(5, "Computing STFT...")
    f, t, Z = signal.stft(xw, fs=sr, window="hann", nperseg=nfft,
                          noverlap=nfft - hop, boundary="zeros")
    pw = np.abs(Z) ** 2
    nb, nf = pw.shape

    cb(20, "Tracking background noise...")
    noise = noise_psd(pw, sr, hop)

    cb(30, "Computing suppression gains...")
    mu = 0.8 + 0.9 * strength                                    # noise over-estimate
    noise_eff = noise * mu
    g_floor = min(0.05 / strength, 0.12)                         # spectral floor
    xi_min = 10 ** (-25 / 10)
    a_dd = 0.98
    gain = np.empty_like(pw)
    prev = np.zeros(nb)
    step = max(1, nf // 25)
    for i in range(nf):
        gamma = pw[:, i] / noise_eff[:, i]
        xi = np.maximum(a_dd * prev + (1 - a_dd) * np.maximum(gamma - 1, 0), xi_min)
        g = xi / (1 + xi)
        if method == "lsa":
            v = np.maximum(g * gamma, 1e-8)
            g = np.minimum(g * np.exp(0.5 * exp1(v)), 1.0)
        gain[:, i] = g
        prev = (g ** 2) * gamma
        if i % step == 0:
            cb(30 + 40 * i / nf, "Computing suppression gains...")

    cb(72, "Smoothing gain mask...")
    gain = gaussian_filter(gain, sigma=(1.0, 0.6))
    gain = np.clip(gain, g_floor, 1.0)

    cb(80, "Reconstructing signal (ISTFT)...")

    def _istft(spec):
        _, out = signal.istft(spec, fs=sr, window="hann", nperseg=nfft,
                              noverlap=nfft - hop, boundary=True)
        out = out[:n_orig]
        return np.pad(out, (0, n_orig - len(out))) if len(out) < n_orig else out

    y = _istft(Z * gain)

    cb(90, "Voice band-pass filtering...")
    sos = signal.butter(4, 70, btype="highpass", fs=sr, output="sos")
    y = signal.sosfiltfilt(sos, y, padlen=min(3 * (2 * sos.shape[0] + 1), n_orig - 1))

    # metrics are computed before level matching (true attenuation of the floor)
    nf_before = estimate_noise_floor_db(x, sr)
    nf_after = estimate_noise_floor_db(y, sr)
    snr_before = estimate_snr_db(x, sr)
    snr_after = estimate_snr_db(y, sr)

    peak_out = float(np.max(np.abs(y)))
    if level_match == "peak":
        y = y * (peak_in / (peak_out + 1e-9))
    elif peak_out > 0.99:                                        # unity gain, only guard clipping
        y = y * (0.99 / peak_out)
    y = y.astype(np.float32)

    # Noise-only signal = what the denoiser removed (normalised for listening)
    nz = _istft(Z * (1.0 - gain))
    nz = (nz * (0.8 / (np.max(np.abs(nz)) + 1e-9))).astype(np.float32)

    elapsed = time.perf_counter() - t_start
    metrics = {
        "method": method, "strength": strength, "n_fft": nfft, "hop": hop, "level_match": level_match,
        "noise_floor_before_db": nf_before, "noise_floor_after_db": nf_after,
        "noise_floor_reduction_db": nf_before - nf_after,
        "snr_before_db": snr_before, "snr_after_db": snr_after,
        "snr_gain_db": snr_after - snr_before,
        "processing_time_s": elapsed,
        "realtime_factor": (n_orig / sr) / max(elapsed, 1e-9),
    }
    info = {"freqs": f, "noise_pw": noise.mean(axis=1), "mask": gain < 0.5,
            "mean_pw": pw.mean(axis=1), "noise": nz, "metrics": metrics}
    cb(100, "Done")
    return y, info
