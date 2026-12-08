"""Spectral noise reduction (Wiener / MMSE-LSA / OM-LSA) - offline and streaming.

Pipeline::

    x -> 70 Hz high-pass -> STFT (~32 ms, 75 % overlap, Hann)
      -> causal noise tracker (MCRA-type, :mod:`voiceclean.noise`) -> speech-presence prob.
      -> a-priori SNR (decision-directed) -> gain (Wiener | LSA | OM-LSA)
      -> frequency smoothing + fast-attack/slow-release smoothing -> ISTFT (overlap-add)

Everything between the STFT and the ISTFT runs frame by frame with bounded state
(:class:`GainEngine`), so the offline function :func:`denoise` and the real-time
:class:`StreamingDenoiser` execute the *same* algorithm; the only offline extras are a
warm start of the noise estimate and a zero-phase high-pass.

Multichannel audio is processed with **one linked gain** computed from the channel-averaged
power, which preserves the stereo image (no per-channel gain differences).

Algorithmic latency of the streaming path is one analysis window (~32 ms).
"""
from __future__ import annotations

import logging
import time
from typing import Callable, Optional

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d
from scipy.special import exp1

from .audio import stft_params
from .metrics import noise_speech_split, speech_leakage_pct
from .noise import NoiseTracker

LOG = logging.getLogger("voiceclean.denoise")

METHODS = ("wiener", "lsa", "omlsa")
LEVEL_MODES = ("none", "peak")
HPF_HZ = 70.0
_OLA_NORM = 1.5                  # sum of squared periodic-Hann windows at 75 % overlap
LONG_AUDIO_S = 120.0             # longer inputs are processed in bounded-memory chunks (see ``chunked``)
CHUNK_S = 30.0                   # chunk length of that path

ProgressCb = Callable[[float, str], None]

# Engine defaults (tuned on synthetic data; override with ``engine_params``).
ENGINE_DEFAULTS = dict(
    a_dd=0.94,            # decision-directed smoothing
    mu_base=0.7,          # noise over-estimate = mu_base + mu_slope * strength
    mu_slope=0.5,
    xi_min_db=-25.0,
    q_max=0.95,           # cap on the a-priori speech-absence probability (OM-LSA)
    freq_sigma=0.5,       # Gaussian smoothing of the gain across frequency (bins)
    release=0.5,          # slow-release smoothing of falling gains (0 = off)
)


class GainEngine:
    """Causal per-frame gain computation shared by the offline and the streaming paths."""

    def __init__(self, n_bins: int, sr: int, hop: int, strength: float = 1.0,
                 method: str = "omlsa", params: Optional[dict] = None):
        p = {**ENGINE_DEFAULTS, **(params or {})}
        self.p = p
        self.method = method
        self.strength = float(np.clip(strength, 0.5, 2.0))
        self.mu = p["mu_base"] + p["mu_slope"] * self.strength
        self.g_floor = min(0.05 / self.strength, 0.12)
        self.xi_min = 10 ** (p["xi_min_db"] / 10)
        self.tracker = NoiseTracker(n_bins, sr, hop)
        self.prev = np.zeros(n_bins)             # G^2 * gamma of the previous frame (decision-directed)
        self.g_prev = np.ones(n_bins)
        self.n_bins = n_bins

    def prime(self, power: np.ndarray) -> None:
        """Warm start: initialise the noise estimate from spectra assumed to be noise only."""
        self.tracker.init(np.mean(power, axis=1) if power.ndim == 2 else power)

    def step(self, pw: np.ndarray, force_noise: bool = False):
        """One frame: returns ``(gain, speech_presence_prob)``."""
        p = self.p
        lam, p_track = self.tracker.update(pw, force_noise=force_noise)
        gamma = pw / (lam * self.mu)
        xi = np.maximum(p["a_dd"] * self.prev + (1 - p["a_dd"]) * np.maximum(gamma - 1, 0), self.xi_min)
        g = xi / (1 + xi)
        spp = p_track
        if self.method != "wiener":
            v = np.maximum(g * gamma, 1e-8)
            g = np.minimum(g * np.exp(0.5 * exp1(v)), 1.0)
        self.prev = (g ** 2) * gamma
        if self.method == "omlsa":
            q = np.clip(1.0 - p_track, 0.0, p["q_max"])
            v = np.maximum(xi / (1 + xi) * gamma, 1e-8)
            spp = 1.0 / (1.0 + (q / (1.0 - q)) * (1.0 + xi) * np.exp(-np.minimum(v, 60.0)))
            g = np.exp(spp * np.log(np.maximum(g, 1e-6)) + (1 - spp) * np.log(self.g_floor))
        if p["freq_sigma"] > 0:
            g = gaussian_filter1d(g, p["freq_sigma"], mode="nearest")
        if p["release"] > 0:                    # fast attack, slow release
            g = np.where(g >= self.g_prev, g, p["release"] * self.g_prev + (1 - p["release"]) * g)
        self.g_prev = g
        return np.clip(g, self.g_floor, 1.0), spp


# ----------------------------------------------------------------------------
# Framing helpers (shared geometry: nfft - hop zeros in front, zeros at the end)
# ----------------------------------------------------------------------------
def _geometry(n: int, nfft: int, hop: int):
    pad = nfft - hop
    last_start = ((pad + n - 1) // hop) * hop
    return pad, last_start // hop + 1, last_start + nfft


def _window(nfft: int) -> np.ndarray:
    return signal.get_window("hann", nfft)          # periodic Hann (COLA at 75 % overlap)


def _analysis(xp: np.ndarray, nfft: int, hop: int, n_frames: int, win: np.ndarray) -> np.ndarray:
    idx = np.arange(nfft)[None, :] + hop * np.arange(n_frames)[:, None]
    return np.fft.rfft(xp[idx] * win, axis=1).T        # (bins, frames)


def _synthesis(spec: np.ndarray, nfft: int, hop: int, total: int, win: np.ndarray) -> np.ndarray:
    frames = np.fft.irfft(spec.T, nfft, axis=1) * win
    out = np.zeros(total)
    for i in range(frames.shape[0]):
        out[i * hop: i * hop + nfft] += frames[i]
    return out / _OLA_NORM


def apply_mask(x: np.ndarray, sr: int, gain: np.ndarray, n_fft: Optional[int] = None) -> np.ndarray:
    """Apply a time-frequency ``gain`` (bins x frames, as returned in ``info['gain']``) to *any*
    signal of the same length as the one that produced it - the "shadow filter" used by
    :func:`voiceclean.metrics.shadow_metrics` to measure noise and speech separately."""
    x = np.asarray(x, dtype=np.float64)
    nfft, hop = (stft_params(sr) if n_fft is None else (int(n_fft), int(n_fft) // 4))
    pad, n_frames, total = _geometry(len(x), nfft, hop)
    xp = np.concatenate([np.zeros(pad), x, np.zeros(total - pad - len(x))])
    win = _window(nfft)
    z = _analysis(xp, nfft, hop, n_frames, win)
    return _synthesis(z * gain, nfft, hop, total, win)[pad: pad + len(x)]


# ----------------------------------------------------------------------------
# Offline API
# ----------------------------------------------------------------------------
def denoise(x: np.ndarray, sr: int, strength: float = 1.0, method: str = "omlsa",
            progress: Optional[ProgressCb] = None, n_fft: Optional[int] = None,
            level_match: str = "none", warm_start: bool = True, zero_phase: bool = True,
            engine_params: Optional[dict] = None, chunked: Optional[bool] = None):
    """Return ``(clean, info)``.

    x          : mono ``(n,)`` or multichannel ``(n, channels)`` signal. Multichannel input is
                 denoised with one gain linked across channels and returned as ``(n, channels)``.
    strength   : suppression scale in [0.5, 2.0]
    method     : ``"omlsa"`` (default: LSA gain weighted by the speech-presence probability),
                 ``"lsa"`` (Ephraim-Malah log-spectral amplitude) or ``"wiener"``.
    n_fft      : override the FFT size (default ~32 ms for ``sr``); hop is ``n_fft // 4``.
    level_match: ``"none"`` (default; output never re-scaled) or ``"peak"`` (v2.0 behaviour).
    warm_start : initialise the noise estimate from the first 8 valid frames (offline only).
    zero_phase : zero-phase (forward-backward) high-pass; ``False`` = causal, bit-compatible
                 with :class:`StreamingDenoiser`.

    ``info`` holds ``freqs``, ``noise_pw`` (mean noise PSD), ``mask`` (gain < 0.5), ``mean_pw``,
    ``gain`` (full time-frequency gain, bins x frames), ``spp`` (mean speech-presence per
    frame), ``noise`` (removed signal, normalised for listening), ``noise_raw`` (removed signal
    at its true level) and ``metrics``.

    chunked    : ``None`` (default) = automatic: inputs longer than ``LONG_AUDIO_S`` (120 s) are processed
                 block by block with the streaming engine, so memory stays flat (~1 GB for an offline 30 min
                 stereo file would otherwise be several GB). ``True`` / ``False`` force one path. In chunked
                 mode ``info['gain']``, ``info['mask']`` and ``info['spp']`` are ``None`` and ``zero_phase``
                 is ignored (each chunk is high-passed in zero phase with 1.5 s of context on each side); the
                 algorithm and its results are otherwise the same
                 (``info['metrics']['mode']`` tells which path ran).

    Raises ``ValueError`` for empty, non-finite or >2-D input or an unknown option.
    """
    cb = progress or (lambda p, msg="": None)
    t_start = time.perf_counter()
    method = method.lower()
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r} (choose from {METHODS})")
    if level_match not in LEVEL_MODES:
        raise ValueError(f"unknown level_match {level_match!r} (choose from {LEVEL_MODES})")
    strength = float(np.clip(strength, 0.5, 2.0))

    x = np.asarray(x)
    if x.ndim not in (1, 2):
        raise ValueError(f"expected a mono (n,) or multichannel (n, ch) signal, got shape {x.shape}")
    if x.size == 0:
        raise ValueError("input signal is empty")
    if not np.all(np.isfinite(x)):
        raise ValueError("input signal contains NaN or inf")
    use_chunks = (len(x) / sr > LONG_AUDIO_S) if chunked is None else bool(chunked)
    if use_chunks:
        return _denoise_chunked(x, sr, strength, method, cb, n_fft, level_match, engine_params, t_start)
    x = x.astype(np.float64)
    chans = x.reshape(len(x), 1) if x.ndim == 1 else x
    n_orig, n_ch = chans.shape

    nfft, hop = (stft_params(sr) if n_fft is None else (int(n_fft), int(n_fft) // 4))
    min_len = 4 * nfft
    work = chans - chans.mean(axis=0, keepdims=True)                 # DC removal
    peak_in = float(min(np.max(np.abs(work)), 0.99))
    if n_orig < min_len:
        LOG.debug("input of %d samples is shorter than %d; padding", n_orig, min_len)
        work = np.pad(work, ((0, min_len - n_orig), (0, 0)), mode="reflect")
    n_work = len(work)

    cb(5, "High-pass filtering...")
    sos = signal.butter(4, HPF_HZ, btype="highpass", fs=sr, output="sos")
    if zero_phase:
        padlen = min(3 * (2 * sos.shape[0] + 1), n_work - 1)
        filt = np.stack([signal.sosfiltfilt(sos, work[:, c], padlen=padlen) for c in range(n_ch)], axis=1)
    else:
        filt = signal.sosfilt(sos, work, axis=0)

    cb(12, "Computing STFT...")
    pad, n_frames, total = _geometry(n_work, nfft, hop)
    win = _window(nfft)
    specs = []
    for c in range(n_ch):
        xp = np.concatenate([np.zeros(pad), filt[:, c], np.zeros(total - pad - n_work)])
        specs.append(_analysis(xp, nfft, hop, n_frames, win))
    pw = np.mean([np.abs(z) ** 2 for z in specs], axis=0)            # channel-linked power
    nb = pw.shape[0]

    cb(25, "Tracking noise and computing gains...")
    engine = GainEngine(nb, sr, hop, strength, method, engine_params)
    first_valid = pad // hop                                         # frames fully inside the signal
    init_frames = 12
    gain = np.ones_like(pw)
    spp = np.zeros(n_frames)
    if warm_start and n_frames > first_valid + 8:
        engine.prime(pw[:, first_valid:first_valid + 8])
    step = max(1, n_frames // 25)
    for i in range(first_valid, n_frames):
        gain[:, i], s = engine.step(pw[:, i], force_noise=(i - first_valid) < init_frames)
        spp[i] = float(np.mean(s))
        if i % step == 0:
            cb(25 + 50 * i / n_frames, "Tracking noise and computing gains...")

    cb(80, "Reconstructing signal (ISTFT)...")
    y_ch, n_ch_sig = [], []
    for c in range(n_ch):
        y_ch.append(_synthesis(specs[c] * gain, nfft, hop, total, win)[pad: pad + n_orig])
        n_ch_sig.append(_synthesis(specs[c] * (1.0 - gain), nfft, hop, total, win)[pad: pad + n_orig])
    y = np.stack(y_ch, axis=1)
    removed = np.stack(n_ch_sig, axis=1)

    x_in = work[:n_orig]
    peak_out = float(np.max(np.abs(y)))
    if level_match == "peak":
        y = y * (peak_in / (peak_out + 1e-9))
    elif peak_out > 0.99:                                            # unity gain, only guard clipping
        y = y * (0.99 / peak_out)

    cb(92, "Computing metrics...")
    mono_in = x_in.mean(axis=1)
    mono_out = y.mean(axis=1)
    sp = noise_speech_split(mono_in, mono_out, sr)

    removed_mono = removed.mean(axis=1)
    try:
        leak = speech_leakage_pct(mono_in, removed_mono, sr, max_s=30.0)
    except Exception:                                    # a diagnostic must never break denoising
        LOG.debug("speech leakage metric failed", exc_info=True)
        leak = None
    nz = (removed_mono * (0.8 / (np.max(np.abs(removed_mono)) + 1e-9))).astype(np.float32)
    elapsed = time.perf_counter() - t_start
    metrics = {
        "method": method, "strength": strength, "n_fft": nfft, "hop": hop, "level_match": level_match,
        "channels": n_ch, "mode": "offline", **sp, "speech_leakage_pct": leak,
        "processing_time_s": elapsed,
        "realtime_factor": (n_orig / sr) / max(elapsed, 1e-9),
    }
    out = y.astype(np.float32)
    info = {"freqs": np.fft.rfftfreq(nfft, 1.0 / sr), "noise_pw": engine.tracker.lam.copy(),
            "mask": gain < 0.5, "mean_pw": pw.mean(axis=1), "gain": gain, "spp": spp,
            "noise": nz, "noise_raw": removed_mono.astype(np.float32), "metrics": metrics}
    cb(100, "Done")
    return (out[:, 0] if x.ndim == 1 else out), info


# ----------------------------------------------------------------------------
# Long files: bounded-memory path built on the streaming engine
# ----------------------------------------------------------------------------
def _denoise_chunked(x, sr, strength, method, cb, n_fft, level_match, engine_params, t_start):
    """Process ``x`` (mono or multichannel, any float/int dtype) in ``CHUNK_S`` blocks.

    Memory is O(chunk): no time-frequency matrices of the whole file are ever built, and the input is
    never copied to float64 as a whole.
    """
    chans = x.reshape(len(x), 1) if x.ndim == 1 else x
    n, n_ch = chans.shape
    sd = StreamingDenoiser(sr, n_ch, strength, method, n_fft, engine_params, hpf=False)
    sos = signal.butter(4, HPF_HZ, btype="highpass", fs=sr, output="sos")
    ctx = int(1.5 * sr)                                            # context >> the filter's impulse response

    def high_passed(i0, i1):
        """Zero-phase high-pass of ``x[i0:i1]``, computed with ``ctx`` samples of context on each side."""
        a, b = max(0, i0 - ctx), min(n, i1 + ctx)
        seg = np.asarray(chans[a:b], dtype=np.float64)
        f = signal.sosfiltfilt(sos, seg, axis=0, padlen=min(3 * (2 * sos.shape[0] + 1), len(seg) - 1))
        return f[i0 - a: i0 - a + (i1 - i0)]

    peak_in = float(min(max(float(np.max(chans)), -float(np.min(chans))), 0.99))
    cb(3, "Long file: processing in blocks...")
    sd.prime(high_passed(0, min(n, int(1.5 * sr))))               # warm start of the noise estimate
    blk = max(int(CHUNK_S * sr), sd.nfft * 4)
    out = np.empty((n, n_ch), np.float32)
    pos = 0
    n_blocks = (n + blk - 1) // blk
    for k, i in enumerate(range(0, n, blk)):
        y = np.asarray(sd.process(high_passed(i, min(n, i + blk))), dtype=np.float32).reshape(-1, n_ch)
        out[pos:pos + len(y)] = y
        pos += len(y)
        cb(3 + 82 * (k + 1) / n_blocks, f"Block {k + 1}/{n_blocks} ({100 * (k + 1) / n_blocks:.0f} %)")
    y = np.asarray(sd.flush(), dtype=np.float32).reshape(-1, n_ch)
    out[pos:pos + len(y)] = y
    pos += len(y)
    if pos != n:                                                   # cannot happen; fail loudly, not silently
        raise RuntimeError(f"internal error: produced {pos} samples for {n}")

    cb(88, "Computing metrics...")
    mono_in = chans.mean(axis=1, dtype=np.float32) if n_ch > 1 else chans[:, 0].astype(np.float32, copy=False)
    mono_out = out.mean(axis=1) if n_ch > 1 else out[:, 0]
    removed_mono = np.subtract(mono_in, mono_out, dtype=np.float32)   # single allocation, before output scaling
    peak_out = float(max(float(np.max(out)), -float(np.min(out))))
    if level_match == "peak":
        out *= np.float32(peak_in / (peak_out + 1e-9))
        mono_out = out.mean(axis=1) if n_ch > 1 else out[:, 0]
    elif peak_out > 0.99:
        out *= np.float32(0.99 / peak_out)
        mono_out = out.mean(axis=1) if n_ch > 1 else out[:, 0]
    sp = noise_speech_split(mono_in, mono_out, sr)
    try:
        leak = speech_leakage_pct(mono_in, removed_mono, sr, max_s=30.0)
    except Exception:
        LOG.debug("speech leakage metric failed", exc_info=True)
        leak = None
    peak_r = float(max(float(np.max(removed_mono)), -float(np.min(removed_mono)), 1e-9))
    noise_gain = 0.8 / peak_r
    removed_mono *= np.float32(noise_gain)                        # in place: one copy, not two, on long files
    nz = removed_mono
    elapsed = time.perf_counter() - t_start
    metrics = {"method": method, "strength": strength, "n_fft": sd.nfft, "hop": sd.hop, "level_match": level_match,
               "channels": n_ch, "mode": "chunked", "chunk_s": CHUNK_S, **sp, "speech_leakage_pct": leak,
               "processing_time_s": elapsed, "realtime_factor": (n / sr) / max(elapsed, 1e-9)}
    info = {"freqs": np.fft.rfftfreq(sd.nfft, 1.0 / sr), "noise_pw": sd.engine.tracker.lam.copy(),
            "mask": None, "mean_pw": sd.mean_power, "gain": None, "spp": None,
            "noise": nz, "noise_raw": None, "noise_gain": noise_gain, "metrics": metrics}
    cb(100, "Done")
    return (out[:, 0] if x.ndim == 1 else out), info


# ----------------------------------------------------------------------------
# Streaming API
# ----------------------------------------------------------------------------
class StreamingDenoiser:
    """Real-time / block-based denoiser with the same algorithm as :func:`denoise`.

    >>> sd = StreamingDenoiser(48000)
    >>> out = np.concatenate([sd.process(block) for block in blocks] + [sd.flush()])

    The 70 Hz high-pass is causal here (``hpf=True``), so it shifts the *phase* of components below about
    200 Hz. Levels and noise attenuation are unaffected, but waveform-matching metrics such as SI-SDR fall
    (about 10 dB on the benchmark signal, where the voice fundamental sits at 130 Hz) relative to the offline
    zero-phase path. Pass ``hpf=False`` if you high-pass the signal yourself. (A phase-neutral STFT-domain
    high-pass for real-time use is on the roadmap.)

    ``process`` accepts blocks of any size (mono ``(n,)`` or ``(n, channels)``) and returns the
    samples that are final so far (possibly none). The output is delayed by
    :attr:`latency_samples` (one analysis window); ``flush`` returns the tail so that the total
    output length equals the total input length. Gains are linked across channels.
    """

    def __init__(self, sr: int, channels: int = 1, strength: float = 1.0, method: str = "omlsa",
                 n_fft: Optional[int] = None, engine_params: Optional[dict] = None, hpf: bool = True):
        self.hpf = bool(hpf)
        method = method.lower()
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r} (choose from {METHODS})")
        self.sr, self.channels = int(sr), int(channels)
        self.nfft, self.hop = (stft_params(sr) if n_fft is None else (int(n_fft), int(n_fft) // 4))
        self.pad = self.nfft - self.hop
        self.win = _window(self.nfft)
        self.engine = GainEngine(self.nfft // 2 + 1, sr, self.hop, strength, method, engine_params)
        self._sos = signal.butter(4, HPF_HZ, btype="highpass", fs=sr, output="sos")
        self._zi = np.zeros((self._sos.shape[0], 2, self.channels))
        self._buf = np.zeros((self.pad, self.channels))              # starts with the zero padding
        self._acc = np.zeros((self.nfft, self.channels))
        self._frame = 0
        self._to_skip = self.pad                                     # padded samples to discard
        self._n_in = 0
        self._n_out = 0
        self.first_valid = self.pad // self.hop
        self._pw_sum = np.zeros(self.nfft // 2 + 1)                 # running mean power spectrum
        self._pw_n = 0

    @property
    def latency_samples(self) -> int:
        return self.nfft

    @property
    def mean_power(self) -> np.ndarray:
        """Mean power spectrum of all frames processed so far."""
        return self._pw_sum / max(self._pw_n, 1)

    def prime(self, block, n_frames: int = 8) -> bool:
        """Warm start: initialise the noise estimate from the first ``n_frames`` frames of ``block``
        (assumed to be noise only). Call once, before ``process``; returns ``False`` if ``block`` is too
        short to do it (the engine then starts from its first frame as usual)."""
        b = np.asarray(block, dtype=np.float64)
        b = b.reshape(len(b), -1)
        need = self.nfft + (n_frames - 1) * self.hop
        if b.shape[1] != self.channels or len(b) < need:
            return False
        f = signal.sosfilt(self._sos, b[:need], axis=0) if self.hpf else b[:need]
        idx = np.arange(self.nfft)[None, :] + self.hop * np.arange(n_frames)[:, None]
        z = np.fft.rfft(f[idx] * self.win[None, :, None], axis=1)        # (frames, bins, channels)
        self.engine.prime(np.mean(np.abs(z) ** 2, axis=2).T)              # (bins, frames)
        return True

    def _run_frames(self) -> np.ndarray:
        out = []
        while len(self._buf) >= self.nfft:
            frame = self._buf[:self.nfft]
            z = np.fft.rfft(frame * self.win[:, None], axis=0)
            if self._frame < self.first_valid:
                gain = np.ones(z.shape[0])
            else:
                pw = np.mean(np.abs(z) ** 2, axis=1)
                self._pw_sum += pw
                self._pw_n += 1
                gain, _ = self.engine.step(pw, force_noise=(self._frame - self.first_valid) < 12)
            frames = np.fft.irfft(z * gain[:, None], self.nfft, axis=0) * self.win[:, None] / _OLA_NORM
            self._acc += frames
            emit = self._acc[:self.hop].copy()
            self._acc = np.concatenate([self._acc[self.hop:], np.zeros((self.hop, self.channels))])
            self._buf = self._buf[self.hop:]
            self._frame += 1
            if self._to_skip:
                k = min(self._to_skip, len(emit))
                emit = emit[k:]
                self._to_skip -= k
            out.append(emit)
        return np.concatenate(out) if out else np.zeros((0, self.channels))

    def _shape(self, y: np.ndarray, mono: bool) -> np.ndarray:
        y = y.astype(np.float32)
        return y[:, 0] if mono else y

    def process(self, block) -> np.ndarray:
        b = np.asarray(block, dtype=np.float64)
        mono = b.ndim == 1
        b = b.reshape(len(b), -1)
        if b.shape[1] != self.channels:
            raise ValueError(f"expected {self.channels} channel(s), got {b.shape[1]}")
        if not np.all(np.isfinite(b)):
            raise ValueError("block contains NaN or inf")
        self._n_in += len(b)
        if self.hpf:
            filt, self._zi = signal.sosfilt(self._sos, b, axis=0, zi=self._zi)
        else:
            filt = b                                                  # caller already high-passed the signal
        self._buf = np.concatenate([self._buf, filt])
        y = self._run_frames()
        self._n_out += len(y)
        return self._shape(y, mono)

    def flush(self) -> np.ndarray:
        """Return the remaining samples (zero-padded tail)."""
        self._buf = np.concatenate([self._buf, np.zeros((self.pad + self.hop, self.channels))])
        y = self._run_frames()
        keep = max(0, self._n_in - self._n_out)
        y = y[:keep]
        self._n_out += len(y)
        return self._shape(y, self.channels == 1)
