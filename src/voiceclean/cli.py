"""Command-line interface: ``voiceclean denoise | analyze | measure | selftest`` (no sub-command = GUI)."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from . import APP_NAME, AUTHOR, LOCATION, LOG, RELEASE, YEAR, __version__
from .audio import read_audio, write_audio
from .denoise import METHODS, denoise
from .voice import VoiceResult, analyze_voice, analyze_voice_best


def format_metrics(m: dict) -> str:
    """One-line summary. Noise removal and speech damage are reported *separately*."""
    parts = [f"Noise attenuation {m['noise_attenuation_db']:+.1f} dB (pauses)",
             f"speech level {m['speech_level_change_db']:+.1f} dB",
             f"noise floor {m['noise_floor_before_db']:.1f} -> {m['noise_floor_after_db']:.1f} dBFS"]
    if m.get("speech_leakage_pct") is not None:
        parts.append(f"speech leakage {m['speech_leakage_pct']:.0f} %")
    parts.append(f"{m['method'].upper()} x{m['strength']:.2f}")
    parts.append(f"{m['processing_time_s']:.2f} s ({m['realtime_factor']:.0f}x real-time)")
    s = "  |  ".join(parts)
    if m.get("over_suppression"):
        s += "  |  WARNING: speech level fell by more than 6 dB (over-suppression, lower the strength)"
    elif (m.get("speech_leakage_pct") or 0) > 25:
        s += "  |  WARNING: voiced speech is leaking into the removed noise (lower the strength)"
    return s


def format_voice(v: Optional[VoiceResult]) -> str:
    if v is None:
        return "Voice analysis: not enough voiced speech detected"
    fm = "  ".join(f"F{i + 1} {f:.0f}" for i, f in enumerate(v.formants) if f is not None)
    if v.classified:
        head = f"{v.headline} VOICE (score strength {v.confidence:.0f} %, uncalibrated)"
    else:
        head = f"VOICE measures ({v.phonation.lower()})"
    parts = [head, f"F0 {v.f0:.0f} Hz [{v.f0_range[0]:.0f}-{v.f0_range[1]:.0f}]"]
    parts.append(fm + " Hz" if fm else "formants not trackable")
    if v.vtl_cm:
        parts.append(f"vocal tract ~{v.vtl_cm:.1f} cm (dF {v.delta_f_hz:.0f} Hz)")
    if v.cpp_db is not None:
        parts.append(f"CPP {v.cpp_db:.1f} dB")
    return "   |   ".join(parts)


def _per_channel(fn, x: np.ndarray):
    """Apply a mono tool to each channel of ``x`` and return (processed, last info)."""
    if x.ndim == 1:
        return fn(x)
    outs, info = [], {}
    for c in range(x.shape[1]):
        y, info = fn(x[:, c])
        outs.append(y)
    return np.stack(outs, axis=1), info


def cli_denoise(args) -> int:
    from .dsp_tools import declick, deess, remove_hum
    from .loudness import limit_peak, normalize_loudness
    x, sr = read_audio(args.input, mono=args.mono)
    x_orig = x                                  # voice analysis prefers the untouched signal
    steps = []
    if args.hum != "off":
        x, info = _per_channel(lambda c: remove_hum(c, sr, mains=None if args.hum == "auto" else float(args.hum)), x)
        steps.append(f"hum: {'notched ' + str(info['notches']) + ' Hz' if info['applied'] else 'none found'}")
    if args.declick:
        x, info = _per_channel(lambda c: declick(c, sr), x)
        steps.append(f"declick: {info['n_clicks']} click(s) repaired")
    last = [-1]

    def prog(p, msg=""):
        if int(p) // 10 != last[0]:
            last[0] = int(p) // 10
            print(f"\r[{'#' * last[0]}{'.' * (10 - last[0])}] {int(p):3d} %  {msg:<34s}", end="", flush=True)

    y, info = denoise(x, sr, args.strength, args.method, prog)
    print()
    if args.deess:
        y, dinfo = _per_channel(lambda c: deess(c, sr), y)
        steps.append(f"de-ess: max {dinfo['max_reduction_db']:.1f} dB" if dinfo["applied"] else "de-ess: nothing to do")
    if args.lufs is not None:
        y, linfo = normalize_loudness(y, sr, args.lufs, args.ceiling)
        steps.append(f"loudness: {linfo['before_lufs']:.1f} -> {linfo['after_lufs']:.1f} LUFS "
                     f"({'limited, ' if linfo['limited'] else ''}true peak {linfo['true_peak_db']:.1f} dBTP)")
    elif np.max(np.abs(y)) > 10 ** (args.ceiling / 20):
        y = limit_peak(y, sr, args.ceiling)
        steps.append(f"peak limiter at {args.ceiling:.1f} dBFS")
    out = args.output or str(Path(args.input).with_name(Path(args.input).stem + "_clean.wav"))
    write_audio(out, y, sr, bit_depth=args.bits)
    for s in steps:
        print(s)
    print(format_metrics(info["metrics"]))
    mono = lambda a: a if a.ndim == 1 else a.mean(axis=1)          # noqa: E731
    v = analyze_voice_best(mono(x_orig), mono(y), sr, classify=not args.no_label)
    print(format_voice(v))
    print(f"Saved: {out}")
    return 0


def cli_analyze(args) -> int:
    x, sr = read_audio(args.input)
    v = analyze_voice(x, sr, classify=not args.no_label)
    if args.json:
        print(json.dumps(v.to_dict() if v else None, indent=2, default=float))
    else:
        print(format_voice(v))
        if v and v.note:
            print("Note:", v.note)
    return 0


def cli_measure(args) -> int:
    from .audio import estimate_noise_floor_db
    from .loudness import integrated_lufs, true_peak_db
    x, sr = read_audio(args.input, mono=False)
    mono = x if x.ndim == 1 else x.mean(axis=1)
    out = {"file": args.input, "sample_rate": sr, "channels": 1 if x.ndim == 1 else x.shape[1],
           "duration_s": round(len(x) / sr, 3), "integrated_lufs": integrated_lufs(x, sr),
           "true_peak_dbtp": true_peak_db(x), "noise_floor_dbfs": estimate_noise_floor_db(mono, sr)}
    if args.json:
        print(json.dumps(out, indent=2, default=float))
    else:
        print(f"{out['duration_s']:.1f} s, {out['sample_rate']} Hz, {out['channels']} ch  |  "
              f"{out['integrated_lufs']:.1f} LUFS  |  true peak {out['true_peak_dbtp']:.1f} dBTP  |  "
              f"noise floor {out['noise_floor_dbfs']:.1f} dBFS")
    return 0


def _cmd_selftest(_args) -> int:
    from .selftest import run_selftest
    return 0 if run_selftest() else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="voiceclean",
                                     description=f"{APP_NAME} {RELEASE} - by {AUTHOR}, {LOCATION} {YEAR}")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    parser.add_argument("-V", "--version", action="version", version=f"{APP_NAME} {RELEASE} ({__version__})")
    sub = parser.add_subparsers(dest="cmd")
    p = sub.add_parser("denoise", help="clean a file (batch mode)")
    p.add_argument("input")
    p.add_argument("-o", "--output")
    p.add_argument("-s", "--strength", type=float, default=1.0)
    p.add_argument("-m", "--method", choices=list(METHODS), default="omlsa",
                   help="omlsa: most noise removed (default); lsa: smoothest, least musical noise; wiener")
    p.add_argument("--hum", choices=["off", "auto", "50", "60"], default="off",
                   help="remove mains hum + harmonics before denoising (auto = detect 50/60 Hz)")
    p.add_argument("--declick", action="store_true", help="repair clicks / pops before denoising")
    p.add_argument("--deess", action="store_true", help="de-ess after denoising")
    p.add_argument("--lufs", type=float, default=None, metavar="TARGET",
                   help="normalise integrated loudness to TARGET LUFS (e.g. -16), then limit")
    p.add_argument("--ceiling", type=float, default=-1.0, help="peak ceiling in dBFS (default -1)")
    p.add_argument("--bits", type=int, choices=[16, 24, 32], default=24, help="output bit depth (32 = float)")
    p.add_argument("--mono", action="store_true", help="downmix to mono (default: keep the channel layout)")
    p.add_argument("--no-label", action="store_true", help="do not print the male/female label")
    p.set_defaults(func=cli_denoise)
    p = sub.add_parser("analyze", help="voice analysis of a file")
    p.add_argument("input")
    p.add_argument("--json", action="store_true")
    p.add_argument("--no-label", action="store_true", help="measures only, no male/female label")
    p.set_defaults(func=cli_analyze)
    p = sub.add_parser("measure", help="loudness (LUFS), true peak and noise floor of a file")
    p.add_argument("input")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cli_measure)
    p = sub.add_parser("selftest", help="run synthetic regression tests")
    p.set_defaults(func=_cmd_selftest)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.cmd is None:
        try:
            from .gui import run_gui
        except ImportError as e:        # tkinter / matplotlib / sounddevice missing
            print(f"error: the GUI needs the 'gui' extra and Tk ({e}).\n"
                  "       pip install \"voiceclean[gui]\"   |   Linux: sudo apt install python3-tk libportaudio2",
                  file=sys.stderr)
            return 2
        run_gui()
        return 0
    try:
        return int(args.func(args))
    except Exception as e:
        LOG.debug("fatal", exc_info=True)
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
