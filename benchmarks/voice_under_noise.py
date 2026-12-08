#!/usr/bin/env python3
"""How robust is the voice analyser to noise, and does denoising first help?

For each input SNR, 27 synthetic utterances (male modal, male falsetto, female modal x 3 F0
values x 3 seeds) are mixed with white and pink noise (``--reps`` independent noise draws each)
and analysed raw, after VoiceClean's LSA denoiser, and with the raw-first / denoised-fallback
rule the CLI and GUI use (``voice.pick_best``). SNR is measured over the whole clean
signal, as in ``evaluate.py``. (In this synthetic speech the spectrum falls steeply with
frequency, so F3/F4 are masked by noise at much higher overall SNRs than they would be in a
typical real recording; read the SNR axis accordingly.)
Reported: share of utterances classified correctly, classified *wrongly*, and abstained
(UNCERTAIN or no result), plus the median relative F0 error. The analyser is allowed to
abstain when background noise masks the formants that carry the decision; a confident wrong
answer is worse than an abstention.

    python benchmarks/voice_under_noise.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import make_noise, mix  # noqa: E402
from voiceclean import analyze_voice, denoise  # noqa: E402
from voiceclean.voice import pick_best  # noqa: E402
from voiceclean.synth import synth_voice  # noqa: E402

SR = 16000
GROUPS = [("M", False, (100, 130, 160), "MALE"), ("M", True, (280, 360, 460), "MALE"),
          ("F", False, (170, 210, 260), "FEMALE")]


def utterances(seeds=(0, 1, 2)):
    for sex, fal, f0s, truth in GROUPS:
        for f0 in f0s:
            for s in seeds:
                yield truth, f0, synth_voice(float(f0), sex, fal, sr=SR, seed=s)


def score(sig, truth, f0):
    """Return ("correct" | "wrong" | "abstain", relative F0 error or None)."""
    return outcome(analyze_voice(sig, SR), truth, f0)


def outcome(v, truth, f0):
    if v is None:
        return "abstain", None
    err = abs(v.f0 - f0) / f0
    if v.label == "UNCERTAIN":
        return "abstain", err
    return ("correct" if v.label == truth else "wrong"), err


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", default="both", choices=["white", "pink", "both"])
    ap.add_argument("--reps", type=int, default=3, help="independent noise realisations per utterance")
    ap.add_argument("--snrs", type=float, nargs="+", default=[60, 40, 30, 20, 10, 0])
    args = ap.parse_args(argv)
    rng = np.random.default_rng(0)
    utts = list(utterances())
    kinds = ["white", "pink"] if args.noise == "both" else [args.noise]
    n = len(utts) * len(kinds) * args.reps
    print(f"Voice analyser under {' + '.join(kinds)} noise: {n} analyses per cell "
          f"({len(utts)} utterances x {len(kinds)} noise types x {args.reps} draws)\n")
    print("| SNR | input | correct | wrong | abstained | median F0 err |")
    print("|---|---|---|---|---|---|")
    gap = np.zeros(int(0.9 * SR), dtype=np.float32)
    for snr in args.snrs:
        res = {"raw": [], "denoised": [], "raw-first (CLI/GUI rule)": []}
        for kind in kinds:
            for _ in range(args.reps):
                for truth, f0, clean in utts:
                    x = np.concatenate([gap, clean, gap])    # leading/trailing noise-only context
                    noisy = mix(x, make_noise(kind, len(x), SR, rng), snr)
                    v_raw = analyze_voice(noisy, SR)
                    v_den = analyze_voice(denoise(noisy, SR, 1.0, "lsa")[0], SR)
                    res["raw"].append(outcome(v_raw, truth, f0))
                    res["denoised"].append(outcome(v_den, truth, f0))
                    res["raw-first (CLI/GUI rule)"].append(outcome(pick_best(v_raw, v_den), truth, f0))
        for name, r in res.items():
            frac = {k: sum(1 for o, _ in r if o == k) / len(r) for k in ("correct", "wrong", "abstain")}
            errs = [e for _, e in r if e is not None]
            err = f"{np.median(errs) * 100:.1f} %" if errs else "n/a"
            print(f"| {snr:+.0f} dB | {name} | {frac['correct']:.0%} | {frac['wrong']:.0%} | "
                  f"{frac['abstain']:.0%} | {err} |", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
