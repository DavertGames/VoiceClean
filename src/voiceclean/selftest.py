"""Built-in synthetic regression suite: ``voiceclean selftest`` (no audio hardware needed)."""
from __future__ import annotations

import numpy as np

from . import APP_NAME, RELEASE
from .denoise import denoise
from .metrics import si_sdr
from .synth import _pink_noise, synth_voice
from .voice import analyze_voice


def _scenario(sr: int, snr_db: float, seed: int = 1):
    """Two synthetic phrases separated by silence + pink noise at ``snr_db``. Returns (clean, noise)."""
    rng = np.random.default_rng(seed)
    gap = np.zeros(int(0.9 * sr), dtype=np.float32)
    clean = np.concatenate([gap, synth_voice(120, "M", sr=sr, seed=2), gap,
                            synth_voice(125, "M", sr=sr, seed=3), gap])
    noise = _pink_noise(len(clean), rng)
    noise *= np.sqrt(np.mean(clean ** 2) / (10 ** (snr_db / 10))) / np.std(noise)
    return clean, noise.astype(np.float32)


def run_selftest(verbose: bool = True) -> bool:
    """Synthetic regression tests for the classifier and the denoiser."""
    sr = 16000
    cases = [
        ("Male modal  F0 100 Hz",        100, "M", False, "MALE"),
        ("Male modal  F0 130 Hz",        130, "M", False, "MALE"),
        ("Male modal  F0 160 Hz",        160, "M", False, "MALE"),
        ("Male FALSETTO F0 280 Hz",      280, "M", True,  "MALE"),
        ("Male FALSETTO F0 360 Hz",      360, "M", True,  "MALE"),
        ("Male FALSETTO F0 460 Hz",      460, "M", True,  "MALE"),
        ("Female modal F0 170 Hz",       170, "F", False, "FEMALE"),
        ("Female modal F0 210 Hz",       210, "F", False, "FEMALE"),
        ("Female modal F0 260 Hz",       260, "F", False, "FEMALE"),
    ]
    ok_all = True
    rows = []
    for name, f0, sex, fal, expect in cases:
        v = analyze_voice(synth_voice(f0, sex, fal, sr=sr), sr)
        got = v.label if v else "NONE"
        ok = got == expect and (v is not None) and (v.falsetto == fal if sex == "M" and f0 > 250 else True)
        ok_all &= ok
        det = (f"F0 {v.f0:5.0f}  VT {v.vt_ratio:.2f}  {v.phonation}" if v and v.vt_ratio
               else "no formants")
        rows.append((name, expect, got, det, ok))

    # Denoiser: SNR improvement against a known clean reference
    rng = np.random.default_rng(1)
    gap = np.zeros(int(0.9 * sr), dtype=np.float32)               # realistic pauses between phrases
    clean = np.concatenate([gap, synth_voice(120, "M", sr=sr, seed=2), gap,
                            synth_voice(125, "M", sr=sr, seed=3), gap])
    noise = _pink_noise(len(clean), rng)
    noise *= np.sqrt(np.mean(clean ** 2) / (10 ** (5 / 10))) / np.std(noise)
    noisy = (clean + noise).astype(np.float32)
    snr_in = 10 * np.log10(np.sum(clean ** 2) / np.sum((noisy - clean) ** 2))
    gains = {}
    for m in ("wiener", "lsa", "omlsa"):
        y, info = denoise(noisy, sr, 1.4, m)
        a = np.dot(y, clean) / (np.dot(y, y) + 1e-12)                # least-squares gain alignment
        snr_out = 10 * np.log10(np.sum(clean ** 2) / np.sum((a * y - clean) ** 2))
        gains[m] = snr_out - snr_in
        ok_all &= gains[m] > 3.0

    # Sample-rate independence: the same 5 dB pink-noise scenario at 8 / 16 / 44.1 kHz.
    # (A fixed FFT size in samples once made the denoiser *worse than doing nothing* at 8 kHz.)
    sr_gains = {}
    for sr_k in (8000, 16000, 44100):
        c_k, n_k = _scenario(sr_k, snr_db=5.0)
        y_k, _ = denoise(c_k + n_k, sr_k, 1.0, "lsa")
        sr_gains[sr_k] = si_sdr(y_k, c_k) - si_sdr(c_k + n_k, c_k)
        ok_all &= sr_gains[sr_k] > 2.0

    # Alpha 1.0 checks: streaming == offline, loudness calibration, hum removal
    from .denoise import StreamingDenoiser
    from .dsp_tools import remove_hum
    from .loudness import integrated_lufs
    xd = (noisy.astype(np.float64) - noisy.mean()).astype(np.float32)
    y_off, _ = denoise(xd, sr, 1.0, "omlsa", warm_start=False, zero_phase=False)
    sdn = StreamingDenoiser(sr)
    y_st = np.concatenate([sdn.process(xd[i:i + 1000]) for i in range(0, len(xd), 1000)] + [sdn.flush()])
    parity = float(np.max(np.abs(y_st - y_off))) if len(y_st) == len(y_off) else float("inf")
    ok_all &= parity < 1e-4
    t = np.arange(5 * 48000) / 48000
    lufs = integrated_lufs(np.sin(2 * np.pi * 997 * t), 48000)
    ok_all &= abs(lufs - (-3.01)) < 0.1
    tt = np.arange(len(clean)) / sr
    hum_in = clean + 0.05 * np.sin(2 * np.pi * 60 * tt) + 0.03 * np.sin(2 * np.pi * 120 * tt)
    hum_out, hinfo = remove_hum(hum_in, sr)
    hum_gain = si_sdr(hum_out, clean) - si_sdr(hum_in, clean)
    ok_all &= hum_gain > 6.0

    if verbose:
        print(f"\n{APP_NAME} {RELEASE} - self-test (synthetic signals)\n" + "-" * 78)
        print(f"{'Case':32s}{'Expected':10s}{'Got':11s}{'Details':28s}Result")
        for n, e, g, d, ok in rows:
            print(f"{n:32s}{e:10s}{g:11s}{d:28s}{'PASS' if ok else 'FAIL'}")
        print("-" * 78)
        for m, g in gains.items():
            print(f"Denoiser [{m:6s}]  SNR improvement @ 5 dB pink noise : {g:+5.1f} dB   "
                  f"{'PASS' if g > 3 else 'FAIL'}")
        print("-" * 78)
        for sr_k, g in sr_gains.items():
            print(f"Denoiser [lsa   ]  SI-SDR improvement @ 5 dB, {sr_k / 1000:4.1f} kHz     : {g:+5.1f} dB   "
                  f"{'PASS' if g > 2 else 'FAIL'}")
        print("-" * 78)
        print(f"Streaming vs offline max difference        : {parity:.1e}          {'PASS' if parity < 1e-4 else 'FAIL'}")
        print(f"BS.1770 reference sine (997 Hz, 0 dBFS)    : {lufs:+.2f} LUFS      "
              f"{'PASS' if abs(lufs + 3.01) < 0.1 else 'FAIL'}")
        print(f"Hum removal (60 + 120 Hz) SI-SDR gain      : {hum_gain:+5.1f} dB        "
              f"{'PASS' if hum_gain > 6 else 'FAIL'}")
        print("-" * 78 + f"\nOVERALL: {'PASS' if ok_all else 'FAIL'}\n")
    return bool(ok_all)
