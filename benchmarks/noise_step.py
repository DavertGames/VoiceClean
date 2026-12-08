#!/usr/bin/env python3
"""Noise-step benchmark: how fast does each denoiser adapt when the noise level jumps +10 dB?

Speech phrases separated by digital-silence pauses over pink noise (10 dB SNR before the
step). At t = 4 s the noise gets 10 dB louder. We measure how much each system attenuates
the *pauses* (where only noise exists) before the step, in the first second after it, in the
second after that, and at the end. Higher = better. The same script also reports the cost of
the optional broadband-change rule on amplitude-modulated noise (see ``voiceclean/noise.py``).

    python benchmarks/noise_step.py            # writes benchmarks/results/noise_step.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

import evaluate as E  # noqa: E402
from voiceclean import metrics as M  # noqa: E402
from voiceclean import noise as N  # noqa: E402
from voiceclean.denoise import denoise  # noqa: E402
from voiceclean.denoise_legacy import denoise as legacy  # noqa: E402
from voiceclean.synth import _pink_noise, synth_voice  # noqa: E402

SR = 16000
T_STEP = 4.0


def scenario(step_db=10.0, snr=10.0, seed=1):
    rng = np.random.default_rng(seed)
    gap = np.zeros(int(0.9 * SR), np.float32)
    sp = np.concatenate([gap] + [np.concatenate([synth_voice(130, "M", sr=SR, seed=i), gap])
                                 for i in range(4)]).astype(np.float64)
    nz = _pink_noise(len(sp), rng)
    g = np.sqrt(np.sum(sp ** 2) / np.sum(nz ** 2) / 10 ** (snr / 10))
    env = np.ones(len(sp))
    env[int(T_STEP * SR):] = 10 ** (step_db / 20)
    return sp, g * nz * env


def pause_attenuation(fn):
    sp, nz = scenario()
    x = sp + nz
    y = np.asarray(fn(x.astype(np.float32)), np.float64)
    inside = np.abs(sp) < 1e-9
    inside = np.convolve(inside.astype(float), np.ones(int(0.08 * SR)), "same") >= int(0.08 * SR) - 1
    T = len(sp) / SR

    def att(a, b):
        idx = np.where(inside[int(a * SR):int(b * SR)])[0] + int(a * SR)
        return 10 * np.log10(np.mean(x[idx] ** 2) / np.mean(y[idx] ** 2)) if len(idx) > 200 else float("nan")
    return [att(1, T_STEP - 0.1), att(T_STEP, T_STEP + 1), att(T_STEP + 1, T_STEP + 2), att(T_STEP + 2, T_STEP + 2 + 1.5)]


def am_cost(hold):
    """Mean dSI-SDR on pink-AM noise (0 and 5 dB) with the broadband rule set to ``hold`` seconds."""
    old = N.BB_HOLD_S
    N.BB_HOLD_S = hold
    try:
        rng = np.random.default_rng(0)
        d = []
        for _, c in E.synthetic_utterances(SR, 1):
            nz = E.make_noise("pink-AM", len(c), SR, rng)
            for snr in (0, 5):
                x = E.mix(c, nz, snr)
                y, _ = denoise(x, SR, 1.0, "omlsa")
                d.append(M.si_sdr(y, c) - M.si_sdr(x, c))
        return float(np.mean(d))
    finally:
        N.BB_HOLD_S = old


def main() -> int:
    rows = [("v2.1 lsa (frozen)", lambda x: legacy(x, SR, 1.0, "lsa")[0], None),
            ("Alpha 1.0 omlsa (default)", lambda x: denoise(x, SR, 1.0, "omlsa")[0], None)]
    out = ["# Noise-step benchmark (+10 dB at t = 4 s, pink noise, synthetic speech)", "",
           "Attenuation of the noise-only pauses in dB; higher is better.", "",
           "| system | before step | +0..1 s | +1..2 s | +2..3.5 s | pink-AM dSI-SDR |", "|---|---|---|---|---|---|"]
    for name, fn, hold in rows:
        a = pause_attenuation(fn)
        out.append(f"| {name} | " + " | ".join(f"{v:.1f}" for v in a) + f" | {'n/a' if name.startswith('v2.1') else f'{am_cost(None):+.1f}'} |")
    old = N.BB_HOLD_S
    for hold in (0.6, 0.25):
        N.BB_HOLD_S = hold
        a = pause_attenuation(lambda x: denoise(x, SR, 1.0, "omlsa")[0])
        N.BB_HOLD_S = old
        out.append(f"| Alpha 1.0 + broadband rule ({hold} s) | " + " | ".join(f"{v:.1f}" for v in a)
                   + f" | {am_cost(hold):+.1f} |")
    out += ["", "The broadband-change rule (`noise.BB_HOLD_S`, off by default) speeds up the first second after a "
            "step but also treats loud vowels and amplitude-modulated noise as 'noise change' and damages them; "
            "the default is therefore *off*.", ""]
    text = "\n".join(out)
    print(text)
    path = ROOT / "benchmarks" / "results" / "noise_step.md"
    path.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
