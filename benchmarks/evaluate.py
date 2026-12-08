#!/usr/bin/env python3
"""Reproducible denoising benchmark: VoiceClean vs. baselines, against a clean reference.

Two data modes
--------------
Synthetic (default, no downloads) - source-filter speech from ``voiceclean.synth`` mixed
with four noise types, one of them deliberately hard (non-stationary / babble)::

    python benchmarks/evaluate.py
    python benchmarks/evaluate.py --quick                 # CI smoke test

Real corpora - any folder of clean speech plus any folder of noise recordings, e.g.
LibriSpeech / VCTK / DAPS for speech and DEMAND / MUSAN for noise::

    pip install "voiceclean[eval]"                         # adds STOI, PESQ, noisereduce
    python benchmarks/evaluate.py --clean-dir data/LibriSpeech/test-clean \
        --noise-dir data/DEMAND --n 100 --snrs -5 0 5 10 --out benchmarks/results/real

SNR is defined over the whole clean signal (pauses included) and noise is scaled to hit it
exactly. Reported numbers are *improvements over the noisy input* (delta), mean +- std over
utterances. Everything is seeded; the markdown header records library versions.
"""
from __future__ import annotations

import argparse
import csv
import math
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import scipy
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import voiceclean  # noqa: E402
from voiceclean import metrics as M  # noqa: E402
from voiceclean.audio import read_audio, stft_params  # noqa: E402
from voiceclean.denoise import denoise  # noqa: E402
from voiceclean.denoise_legacy import denoise as legacy_denoise  # noqa: E402
from voiceclean.denoise_legacy import noise_psd  # noqa: E402
from voiceclean.synth import _pink_noise, synth_voice  # noqa: E402

AUDIO_EXT = {".wav", ".flac", ".ogg"}


# ----------------------------------------------------------------------------
# Systems under test
# ----------------------------------------------------------------------------
def spectral_subtraction(x: np.ndarray, sr: int, alpha: float = 8.0, beta: float = 0.005) -> np.ndarray:
    """Classic power spectral subtraction, using the *same* noise tracker as VoiceClean.

    Sharing the tracker isolates the contribution of the gain rule (decision-directed
    Wiener / MMSE-LSA vs. plain subtraction with a spectral floor).

    ``alpha`` (over-subtraction) and ``beta`` (spectral floor) were swept on this same
    synthetic grid to maximise mean ΔSI-SDR (alpha 0.8-24, beta 0.005-0.2; optimum near
    alpha 8-12). That favours the baseline, so the comparison is conservative for VoiceClean.
    The textbook alpha = 2 gives under half the improvement (about +2.1 dB vs +4.7 dB). Note that SI-SDR rewards heavy
    over-subtraction more than listeners do (musical noise), so also check STOI / PESQ.
    """
    x = np.asarray(x, dtype=np.float64)
    n_fft, hop = stft_params(sr)
    _, _, Z = signal.stft(x, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros")
    pw = np.abs(Z) ** 2
    noise = noise_psd(pw, sr, hop)
    mag2 = np.maximum(pw - alpha * noise, beta * pw)
    _, y = signal.istft(Z * np.sqrt(mag2 / (pw + 1e-20)), fs=sr, window="hann", nperseg=n_fft,
                        noverlap=n_fft - hop, boundary=True)
    y = y[: len(x)]
    return np.pad(y, (0, len(x) - len(y))) if len(y) < len(x) else y


def _noisereduce_system() -> Callable | None:
    try:
        import noisereduce as nr
    except ImportError:
        return None
    return lambda x, sr: nr.reduce_noise(y=x, sr=sr, stationary=False)


def build_systems() -> dict[str, Callable[[np.ndarray, int], np.ndarray]]:
    systems: dict[str, Callable] = {
        "spec-sub": lambda x, sr: spectral_subtraction(x, sr),
        # frozen v2.1 algorithm, for an honest A/B against the previous release
        "v2.1-wiener": lambda x, sr: legacy_denoise(x, sr, 1.0, "wiener")[0],
        "v2.1-lsa": lambda x, sr: legacy_denoise(x, sr, 1.0, "lsa")[0],
        # Alpha 1.0 engine: systems return (estimate, info) so the shadow metrics can be computed
        "wiener": lambda x, sr: denoise(x, sr, 1.0, "wiener"),
        "lsa": lambda x, sr: denoise(x, sr, 1.0, "lsa"),
        "omlsa": lambda x, sr: denoise(x, sr, 1.0, "omlsa"),
    }
    nr = _noisereduce_system()
    if nr is not None:
        systems["noisereduce"] = nr
    return systems


# ----------------------------------------------------------------------------
# Synthetic data
# ----------------------------------------------------------------------------
def _babble(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Four overlapping synthetic talkers (a crude, *speech-like* interferer)."""
    out = np.zeros(n)
    for k in range(4):
        sex = "M" if k % 2 == 0 else "F"
        v = synth_voice(float(rng.uniform(100, 130) if sex == "M" else rng.uniform(190, 250)),
                        sex, sr=sr, seed=int(rng.integers(1_000)))
        v = np.tile(v, n // len(v) + 2)
        off = int(rng.integers(len(v) - n))
        out += v[off:off + n]
    return out


def make_noise(kind: str, n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "white":
        z = rng.standard_normal(n)
    elif kind == "pink":
        z = _pink_noise(n, rng)
    elif kind == "pink-AM":                    # non-stationary: 1.2 Hz amplitude modulation
        t = np.arange(n) / sr
        z = _pink_noise(n, rng) * (1 + 0.8 * np.sin(2 * np.pi * 1.2 * t))
    elif kind == "babble":
        z = _babble(n, sr, rng)
    else:
        raise ValueError(kind)
    return z / (np.std(z) + 1e-12)


def synthetic_utterances(sr: int, n_per_speaker: int) -> list[tuple[str, np.ndarray]]:
    """Utterances = two phrases separated by pauses, for several speakers."""
    speakers = [("M120", 120, "M", False), ("M150", 150, "M", False),
                ("F210", 210, "F", False), ("F250", 250, "F", False),
                ("M360-falsetto", 360, "M", True)]
    gap = np.zeros(int(0.9 * sr), dtype=np.float32)
    items = []
    for name, f0, sex, fal in speakers:
        for s in range(n_per_speaker):
            x = np.concatenate([gap, synth_voice(f0, sex, fal, sr=sr, seed=10 + s), gap,
                                synth_voice(f0 * 1.04, sex, fal, sr=sr, seed=50 + s), gap])
            items.append((f"{name}#{s}", x))
    return items


# ----------------------------------------------------------------------------
# Real-corpus data
# ----------------------------------------------------------------------------
def _list_audio(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in AUDIO_EXT)


def _load_resampled(path: Path, sr: int) -> np.ndarray:
    x, sr0 = read_audio(str(path))
    if sr0 != sr:
        g = math.gcd(sr0, sr)
        x = signal.resample_poly(x, sr // g, sr0 // g).astype(np.float32)
    return x


def real_scenarios(clean_dir: Path, noise_dir: Path, sr: int, n: int, max_dur: float,
                   rng: np.random.Generator):
    """Yield (utterance_id, noise_label, clean, noise_source) for ``n`` random utterances."""
    cleans, noises = _list_audio(clean_dir), _list_audio(noise_dir)
    if not cleans or not noises:
        raise SystemExit(f"no audio found (clean: {len(cleans)} files, noise: {len(noises)} files)")
    rng.shuffle(cleans)
    for cp in cleans[:n]:
        clean = _load_resampled(cp, sr)[: int(max_dur * sr)]
        if len(clean) < sr:
            continue
        npth = noises[int(rng.integers(len(noises)))]
        rel = npth.parent.relative_to(noise_dir)
        label = str(rel) if str(rel) != "." else npth.stem
        nz = _load_resampled(npth, sr)
        nz = np.tile(nz, len(clean) // max(len(nz), 1) + 2)
        off = int(rng.integers(len(nz) - len(clean)))
        yield cp.stem, label, clean, nz[off:off + len(clean)]


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
@dataclass
class Row:
    utt: str
    noise: str
    snr: float
    system: str
    d_sisdr: float
    d_segsnr: float
    d_stoi: float | None
    d_pesq: float | None
    nr_db: float | None = None          # shadow-filter noise reduction (new engine only)
    sd_db: float | None = None          # shadow-filter speech distortion (more negative = gentler)
    kurt: float | None = None           # musical-noise indicator (kurtosis ratio, ~1 is ideal)


def mix(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    noise = noise / (np.std(noise) + 1e-12)
    noise = noise * np.sqrt(np.mean(clean.astype(np.float64) ** 2) / 10 ** (snr_db / 10))
    return (clean + noise).astype(np.float32)


def evaluate_one(clean, noisy, est, sr, info=None):
    in_si, in_seg = M.si_sdr(noisy, clean), M.segmental_snr_db(noisy, clean, sr)
    d = {"d_sisdr": M.si_sdr(est, clean) - in_si,
         "d_segsnr": M.segmental_snr_db(est, clean, sr) - in_seg,
         "d_stoi": None, "d_pesq": None}
    if info is not None and "gain" in info:
        sh = M.shadow_metrics(clean, noisy.astype(np.float64) - clean, info["gain"], sr)
        d.update(nr_db=sh["noise_reduction_db"], sd_db=sh["speech_distortion_db"], kurt=sh["kurtosis_ratio"])
    s_in, s_out = M.stoi(clean, noisy, sr), M.stoi(clean, est, sr)
    if s_in is not None and s_out is not None:
        d["d_stoi"] = s_out - s_in
    if sr == 16000:
        p_in, p_out = M.pesq_wb(clean, noisy, sr), M.pesq_wb(clean, est, sr)
        if p_in is not None and p_out is not None:
            d["d_pesq"] = p_out - p_in
    return d


def run(items, snrs, systems, sr, rng) -> list[Row]:
    """items: iterable of (utt_id, noise_kind_or_label, clean, noise_array_or_None)."""
    rows: list[Row] = []
    for utt, noise_kind, clean, noise_src in items:
        for snr in snrs:
            noise = (noise_src if noise_src is not None
                     else make_noise(noise_kind, len(clean), sr, rng))
            noisy = mix(clean, noise, snr)
            for name, fn in systems.items():
                out = fn(noisy, sr)
                est, info = (out if isinstance(out, tuple) else (out, None))
                est = np.asarray(est, dtype=np.float64)
                rows.append(Row(utt, noise_kind, snr, name, **evaluate_one(clean, noisy, est, sr, info)))
    return rows


def _stat(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return None
    return float(np.mean(v)), float(np.std(v)), len(v)


def _fmt(vals, digits=1):
    s = _stat(vals)
    return "n/a" if s is None else f"{s[0]:+.{digits}f} ± {s[1]:.{digits}f}"


def to_markdown(rows: list[Row], systems: list[str], sr: int, mode: str, runtime_s: float) -> str:
    noises = sorted({r.noise for r in rows})
    snrs = sorted({r.snr for r in rows})
    n_utt = len({r.utt for r in rows})
    have_stoi = any(r.d_stoi is not None for r in rows)
    have_pesq = any(r.d_pesq is not None for r in rows)
    out = [f"# Denoising benchmark ({mode})", "",
           f"- voiceclean {voiceclean.__version__} | numpy {np.__version__} | scipy {scipy.__version__} "
           f"| Python {platform.python_version()} | {platform.machine()}",
           f"- sample rate {sr} Hz | {n_utt} utterances | SNR over whole clean signal | "
           f"wall time {runtime_s:.0f} s",
           "- numbers are **improvement over the noisy input** (mean ± std over utterances); "
           "higher is better", ""]

    def table(title, attr, digits):
        out.extend([f"## {title}", "", "| noise | input SNR | " + " | ".join(systems) + " |",
                    "|---|---|" + "---|" * len(systems)])
        for nz in noises:
            for snr in snrs:
                cells = [_fmt([getattr(r, attr) for r in rows
                               if r.noise == nz and r.snr == snr and r.system == s], digits)
                         for s in systems]
                out.append(f"| {nz} | {snr:+.0f} dB | " + " | ".join(cells) + " |")
        cells = [_fmt([getattr(r, attr) for r in rows if r.system == s], digits) for s in systems]
        out.extend([f"| **all** | **all** | " + " | ".join(f"**{c}**" for c in cells) + " |", ""])

    table("ΔSI-SDR (dB)", "d_sisdr", 1)
    table("ΔSegmental SNR (dB)", "d_segsnr", 1)
    if any(r.nr_db is not None for r in rows):
        out.extend(["_The next three tables use the shadow-filter method (the estimated gain is applied to "
                    "the clean speech and to the noise separately) and exist only for engines that expose "
                    "their gain; v2.1 and the baselines show n/a._", ""])
        table("Noise reduction (dB, higher = more noise removed)", "nr_db", 1)
        table("Speech distortion (dB re. speech, more negative = gentler)", "sd_db", 1)
        table("Musical-noise indicator (kurtosis ratio, ~1 is ideal, lower is better)", "kurt", 2)
    if have_stoi:
        table("ΔSTOI", "d_stoi", 3)
    if have_pesq:
        table("ΔPESQ (wide-band)", "d_pesq", 2)
    if not have_stoi:
        out.append("_STOI / PESQ not computed: `pip install \"voiceclean[eval]\"`._")
    return "\n".join(out) + "\n"


def write_csv(rows: list[Row], path: Path) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["utterance", "noise", "snr_db", "system", "d_si_sdr", "d_seg_snr",
                    "shadow_noise_reduction_db", "shadow_speech_distortion_db", "kurtosis_ratio", "d_stoi", "d_pesq"])
        for r in rows:
            w.writerow([r.utt, r.noise, r.snr, r.system, f"{r.d_sisdr:.3f}", f"{r.d_segsnr:.3f}",
                        "" if r.nr_db is None else f"{r.nr_db:.2f}", "" if r.sd_db is None else f"{r.sd_db:.2f}",
                        "" if r.kurt is None else f"{r.kurt:.3f}",
                        "" if r.d_stoi is None else f"{r.d_stoi:.4f}",
                        "" if r.d_pesq is None else f"{r.d_pesq:.3f}"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--clean-dir", type=Path, help="folder of clean speech (enables real-corpus mode)")
    ap.add_argument("--noise-dir", type=Path, help="folder of noise recordings (real-corpus mode)")
    ap.add_argument("--n", type=int, default=50, help="utterances in real mode (default 50)")
    ap.add_argument("--max-dur", type=float, default=10.0, help="trim utterances to N seconds")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--snrs", type=float, nargs="+", default=[-5, 0, 5, 10])
    ap.add_argument("--noises", nargs="+", default=["white", "pink", "pink-AM", "babble"],
                    help="synthetic mode only")
    ap.add_argument("--per-speaker", type=int, default=2, help="synthetic utterances per speaker")
    ap.add_argument("--quick", action="store_true", help="tiny run for CI smoke tests")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "results" / "synthetic")
    args = ap.parse_args(argv)

    if bool(args.clean_dir) != bool(args.noise_dir):
        ap.error("--clean-dir and --noise-dir must be given together")
    if args.quick:
        args.snrs, args.per_speaker, args.noises = [0, 10], 1, ["pink", "pink-AM"]

    rng = np.random.default_rng(args.seed)
    systems = build_systems()
    t0 = time.perf_counter()
    if args.clean_dir:
        mode = f"real corpora: {args.clean_dir.name} + {args.noise_dir.name}"
        items = ((u, lab, c, nz) for u, lab, c, nz in
                 real_scenarios(args.clean_dir, args.noise_dir, args.sr, args.n, args.max_dur, rng))
    else:
        mode = "synthetic speech"
        utts = synthetic_utterances(args.sr, args.per_speaker)
        items = ((u, nk, c, None) for nk in args.noises for u, c in utts)
    rows = run(items, args.snrs, systems, args.sr, rng)
    md = to_markdown(rows, list(systems), args.sr, mode, time.perf_counter() - t0)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".md").write_text(md, encoding="utf-8")
    write_csv(rows, args.out.with_suffix(".csv"))
    print(md)
    print(f"written: {args.out.with_suffix('.md')}  /  {args.out.with_suffix('.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
