"""Audio helpers: mono conversion, level estimates, plotting helpers and file I/O (mono + multichannel)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal

try:
    import soundfile as sf
except Exception:  # pragma: no cover - optional dependency
    sf = None

MAX_FREQ_VIEW = 8000        # Hz shown in the plots
WIN_MS = 32.0               # nominal STFT window (ms); the FFT size follows the sample rate


def stft_params(sr: int, win_ms: float = WIN_MS) -> tuple[int, int]:
    """Return ``(n_fft, hop)`` for a sample rate: smallest power of two >= ``win_ms``.

    A fixed FFT size in *samples* is a sample-rate bug in disguise: 2048 points are
    46 ms at 44.1 kHz but 256 ms at 8 kHz, far too long for speech. This keeps the
    window at ~32 ms (512 @ 16 kHz, 2048 @ 44.1/48 kHz) with 75 % overlap.
    """
    n_fft = int(2 ** np.ceil(np.log2(max(win_ms * 1e-3 * sr, 16.0))))
    return n_fft, n_fft // 4


MAX_SPEC_COLS = 1600           # plotting never needs more time columns than this


def spectrogram_db(x: np.ndarray, sr: int, max_cols: int = MAX_SPEC_COLS):
    """Magnitude spectrogram in dB for plotting. Returns ``(freqs, times, dB)``.

    Short signals use the regular overlapped STFT. When that would exceed ``max_cols`` time columns
    (a 30-minute file has ~150 000), ``max_cols`` evenly spaced windows are analysed instead, which
    costs a fraction of the time and memory and is all a screen can show anyway.
    """
    n_fft, hop = stft_params(sr)
    x = np.asarray(x)
    n_cols = (len(x) - n_fft) // hop + 3 if len(x) >= n_fft else 1
    if n_cols <= max_cols or len(x) < n_fft:
        f, t, Z = signal.stft(x, fs=sr, window="hann", nperseg=n_fft,
                              noverlap=n_fft - hop, boundary="zeros")
        return f, t, 20 * np.log10(np.abs(Z) + 1e-8)
    starts = np.linspace(0, len(x) - n_fft, max_cols).astype(np.int64)
    win = signal.get_window("hann", n_fft)
    frames = x[starts[:, None] + np.arange(n_fft)[None, :]].astype(np.float32) * win.astype(np.float32)
    mag = np.abs(np.fft.rfft(frames, axis=1)).T / win.sum()                 # same scale as scipy's stft
    return np.fft.rfftfreq(n_fft, 1.0 / sr), (starts + n_fft / 2) / sr, 20 * np.log10(mag + 1e-8)


def to_mono(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x.mean(axis=1) if x.ndim > 1 else x


def frame_levels_db(x: np.ndarray, sr: int, win_s: float = 0.032) -> np.ndarray:
    """Short-time RMS level (dBFS) per non-overlapping frame."""
    n = max(int(win_s * sr), 16)
    m = len(x) // n
    if m < 2:
        return np.array([20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)])
    out = np.empty(m)
    for lo in range(0, m, 2_000):                     # blocks: no full-length float64 copy on long files
        hi = min(m, lo + 2_000)
        fr = np.asarray(x[lo * n: hi * n], dtype=np.float64).reshape(hi - lo, n)
        out[lo:hi] = 20 * np.log10(np.sqrt(np.mean(fr ** 2, axis=1)) + 1e-9)
    return out


def estimate_noise_floor_db(x: np.ndarray, sr: int) -> float:
    return float(np.percentile(frame_levels_db(x, sr), 10))


def estimate_snr_db(x: np.ndarray, sr: int) -> float:
    """Level *dynamic range* (P95 - P10 of 32 ms frame levels). **Not an SNR**: a noise gate raises
    it without bound. Kept only for the plots; use :mod:`voiceclean.metrics` for evaluation."""
    lv = frame_levels_db(x, sr)
    return float(np.percentile(lv, 95) - np.percentile(lv, 10))


def waveform_envelope(x: np.ndarray, n: int = 1600):
    """Peak envelope for fast waveform plotting. Returns (sample_index, env)."""
    m = len(x) // n
    if m < 1:
        return np.arange(len(x)), np.abs(x)
    v = np.asarray(x[: m * n]).reshape(n, m)
    env = np.maximum(v.max(axis=1), -v.min(axis=1))                 # |x| peak without a full-length copy
    return (np.arange(n) + 0.5) * m, env


def noise_rating(db: float):
    """Human-readable rating of a noise-floor level in dBFS."""
    if db < -65:
        return "Very quiet", "#3ddc84"
    if db < -55:
        return "Quiet", "#3ddc84"
    if db < -45:
        return "Moderate", "#ffd166"
    if db < -35:
        return "Noisy", "#ff9f43"
    return "Very noisy", "#ff4d5e"


# ----------------------------------------------------------------------------
# File I/O  (soundfile when available; WAV-only fallback otherwise)
# ----------------------------------------------------------------------------
BIT_DEPTHS = (16, 24, 32)       # 32 = float32


def _read_native(path: str):
    """soundfile (WAV/FLAC/OGG/AIFF/...) or, without it, a built-in WAV reader."""
    if sf is not None:
        return sf.read(path, dtype="float32", always_2d=False)
    if Path(path).suffix.lower() != ".wav":
        raise RuntimeError("soundfile is not installed (only WAV can be read without it)")
    return _read_wav_scipy(path)


def _read_wav_scipy(path: str):
    from scipy.io import wavfile
    sr, data = wavfile.read(path)
    if data.dtype == np.uint8:
        data = (data.astype(np.float32) - 128.0) / 128.0
    elif np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float32) / float(2 ** (8 * data.dtype.itemsize - 1))
    else:
        data = data.astype(np.float32)
    return data, sr


def _read_av(path: str):
    """Decode with PyAV (``pip install av``; it bundles its own FFmpeg): M4A/AAC, MP4, WMA, Opus..."""
    import av  # ImportError when not installed: the caller falls through to the next decoder
    with av.open(str(path)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise RuntimeError("the file has no audio stream")
        sr = int(stream.codec_context.sample_rate or stream.rate)
        resampler = av.AudioResampler(format="fltp", rate=sr)        # planar float: (channels, n)
        chunks = []

        def take(frames):
            if frames is None:
                return
            for f in (frames if isinstance(frames, (list, tuple)) else [frames]):
                chunks.append(np.asarray(f.to_ndarray(), dtype=np.float32))

        for frame in container.decode(stream):
            take(resampler.resample(frame))
        try:
            take(resampler.resample(None))                           # flush
        except Exception:                                            # older PyAV versions
            pass
    if not chunks:
        raise RuntimeError("no audio samples were decoded")
    data = np.concatenate(chunks, axis=1).T
    return (data[:, 0] if data.shape[1] == 1 else data), sr


def _find_ffmpeg():
    import os
    import shutil
    return os.environ.get("VOICECLEAN_FFMPEG") or shutil.which("ffmpeg")


def _read_ffmpeg(path: str):
    """Decode with an ``ffmpeg`` executable (on PATH or in ``$VOICECLEAN_FFMPEG``) via a float WAV."""
    import subprocess
    import tempfile
    exe = _find_ffmpeg()
    if not exe:
        raise RuntimeError("ffmpeg executable not found")
    with tempfile.TemporaryDirectory() as tmp:
        out = str(Path(tmp) / "decoded.wav")
        cmd = [exe, "-v", "error", "-nostdin", "-y", "-i", str(path), "-vn", "-c:a", "pcm_f32le", out]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if r.returncode != 0 or not Path(out).exists():
            raise RuntimeError(f"ffmpeg could not decode the file: {(r.stderr or '').strip()[-300:]}")
        return _read_wav_scipy(out)


def read_audio(path: str, mono: bool = True):
    """Read an audio file as float32. Returns ``(samples, sample_rate)``.

    ``mono=True`` (default) averages the channels to ``(n,)``; ``mono=False`` keeps
    ``(n, channels)`` (a mono file still comes back as ``(n,)``).

    Decoders are tried in order: soundfile (WAV, FLAC, OGG, AIFF, ...), then PyAV (``pip install av``),
    then an ``ffmpeg`` executable. The last two are what make **M4A / AAC / MP4 / WMA / Opus** work.
    """
    if not Path(path).is_file():
        raise FileNotFoundError(f"no such file: {path}")
    errors = []
    for name, fn in (("soundfile", _read_native), ("PyAV", _read_av), ("ffmpeg", _read_ffmpeg)):
        try:
            data, sr = fn(str(path))
            break
        except ImportError:
            errors.append(f"{name}: not installed")
        except Exception as e:                                     # try the next decoder
            errors.append(f"{name}: {e}")
    else:
        ext = Path(path).suffix.lower() or "this format"
        raise RuntimeError(
            f"cannot decode {ext} audio. Install a decoder:  pip install av   (recommended; bundles FFmpeg)"
            f"  or install FFmpeg and put it on PATH.  Details: " + " | ".join(errors))
    data = np.asarray(data, dtype=np.float32)
    return (to_mono(data) if mono else data), int(sr)


def _quantize(y: np.ndarray, bits: int, dither: bool, rng: np.random.Generator) -> np.ndarray:
    """Float in [-1, 1] -> signed integers, with optional TPDF dither (+-1 LSB)."""
    scale = float(2 ** (bits - 1))
    v = np.clip(np.asarray(y, dtype=np.float64), -1.0, 1.0) * (scale - 1)
    if dither:
        v = v + rng.random(v.shape) - rng.random(v.shape)
    return np.clip(np.round(v), -scale, scale - 1).astype(np.int64)


def write_audio(path: str, y: np.ndarray, sr: int, bit_depth: int = 24, dither: bool = True,
                seed: int = 0) -> None:
    """Write mono ``(n,)`` or multichannel ``(n, channels)`` audio.

    ``bit_depth`` 16 / 24 (PCM) or 32 (float32). TPDF dither is applied when quantising to
    16 bit (``dither=False`` to disable). WAV and FLAC are written with soundfile; without it
    only WAV is available (built-in writer).
    """
    if bit_depth not in BIT_DEPTHS:
        raise ValueError(f"bit_depth must be one of {BIT_DEPTHS}")
    y = np.asarray(y)
    if y.ndim not in (1, 2) or y.size == 0:
        raise ValueError("expected a non-empty (n,) or (n, channels) array")
    ext = Path(path).suffix.lower()
    rng = np.random.default_rng(seed)
    if sf is not None:
        subtype = {16: "PCM_16", 24: "PCM_24", 32: "FLOAT"}[bit_depth]
        if bit_depth == 16 and dither:
            y = _quantize(y, 16, True, rng).astype(np.float64) / 32768.0
        if ext not in (".wav", ".flac"):
            subtype = None
        sf.write(path, y, sr, subtype=subtype)
        return
    if ext != ".wav":
        raise RuntimeError("soundfile is required for non-WAV files (pip install soundfile)")
    if bit_depth == 32:
        from scipy.io import wavfile
        wavfile.write(path, int(sr), np.asarray(y, dtype=np.float32))
        return
    import wave
    q = _quantize(y, bit_depth, dither and bit_depth == 16, rng)
    q = q.reshape(len(q), -1)
    if bit_depth == 16:
        raw = q.astype("<i2").tobytes()
    else:                                                   # 24-bit little-endian, packed
        raw = q.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(q.shape[1])
        w.setsampwidth(bit_depth // 8)
        w.setframerate(int(sr))
        w.writeframes(raw)
