"""Regenerate the figures used in README.md / the technical brief.

All figures come from synthetic signals produced by `voiceclean.synth.synth_voice`, so they are
fully reproducible:  python scripts/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import voiceclean as vc  # noqa: E402
from voiceclean import audio, synth, voice  # noqa: E402
from voiceclean.metrics import si_sdr  # noqa: E402

OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
BG, PANEL, FG, MUTED = "#12141a", "#1b1e27", "#e6e9ef", "#9aa1b5"
ACC, RED, MALE, FEM, WARN = "#00d1b2", "#ff4d5e", "#4da3ff", "#ff7ab8", "#ffd166"
SR = 16000


def style(ax, title="", xl="", yl=""):
    ax.set_facecolor("#0c0e13")
    ax.set_title(title, color=FG, fontsize=11, loc="left", fontweight="bold")
    ax.set_xlabel(xl, color=MUTED)
    ax.set_ylabel(yl, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    for sp in ax.spines.values():
        sp.set_color("#2a2f3d")
    ax.grid(color="#2a2f3d", lw=0.5)


def fig_falsetto():
    groups = {"Male, modal voice": ("M", False, np.arange(90, 181, 15), MALE, "o"),
              "Male, FALSETTO": ("M", True, np.arange(230, 551, 40), WARN, "D"),
              "Female, modal voice": ("F", False, np.arange(165, 321, 20), FEM, "s")}
    fig, ax = plt.subplots(figsize=(8.6, 5.0), facecolor=BG)
    style(ax, "Why pitch alone fails: F0 vs. vocal-tract index",
          "Fundamental frequency F0 (Hz, log scale)", "Vocal-tract index (F3/F4 vs. male reference)")
    ax.set_xscale("log")
    ax.set_xlim(75, 650)
    ax.set_ylim(0.88, 1.24)
    ax.axvspan(75, F0 := voice.F0_REF_HZ, color=MALE, alpha=0.07, lw=0)
    ax.axvspan(F0, 650, color=FEM, alpha=0.07, lw=0)
    ax.axvline(F0, color=RED, ls="--", lw=1.4)
    ax.text(F0 * 1.03, 1.225, "old rule: F0 > 165 Hz = female", color=RED, fontsize=9, va="top")
    ax.axhline(voice.VTL_RATIO_MID, color=ACC, ls="--", lw=1.4)
    ax.text(78, voice.VTL_RATIO_MID + 0.004, "new rule: vocal tract decides", color=ACC, fontsize=9)
    for name, (sex, fal, f0s, col, mk) in groups.items():
        xs, ys = [], []
        for f0 in f0s:
            v = vc.analyze_voice(synth.synth_voice(float(f0), sex, fal, sr=SR), SR)
            if v and v.vt_ratio:
                xs.append(v.f0)
                ys.append(v.vt_ratio)
        ax.scatter(xs, ys, s=62, color=col, marker=mk, edgecolor="white", lw=0.6, label=name, zorder=3)
    ax.annotate("male falsetto: high pitch,\nstill a long (male) tract", xy=(330, 1.0), xytext=(190, 0.915),
                color=FG, fontsize=9, arrowprops=dict(arrowstyle="->", color=FG, lw=1))
    leg = ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), facecolor="#12141a",
                    edgecolor="#2a2f3d", fontsize=9)
    for t in leg.get_texts():
        t.set_color(FG)
    fig.tight_layout()
    fig.savefig(OUT / "falsetto_fix.png", dpi=170, facecolor=BG)
    plt.close(fig)


def fig_denoise():
    rng = np.random.default_rng(1)
    gap = np.zeros(int(0.9 * SR), dtype=np.float32)
    clean = np.concatenate([gap, synth.synth_voice(120, "M", sr=SR, seed=2), gap,
                            synth.synth_voice(125, "M", sr=SR, seed=3), gap])
    noise = synth._pink_noise(len(clean), rng)
    noise *= np.sqrt(np.mean(clean ** 2) / 10 ** 0.5) / np.std(noise)
    noisy = (clean + noise).astype(np.float32)
    snr_in = 10 * np.log10(np.sum(clean ** 2) / np.sum(noise ** 2))
    y, info = vc.denoise(noisy, SR, 1.4, "lsa")
    a = np.dot(y, clean) / (np.dot(y, y) + 1e-12)
    snr_out = 10 * np.log10(np.sum(clean ** 2) / np.sum((a * y - clean) ** 2))

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), facecolor=BG, sharey=True)
    for ax, sig, title in ((axs[0], noisy, f"Noisy input  (SNR {snr_in:.1f} dB)"),
                           (axs[1], y, f"Denoised, MMSE-LSA  (SNR {snr_out:.1f} dB)")):
        f, t, S = audio.spectrogram_db(sig, SR)
        vmax = np.percentile(S, 99.5)
        ax.imshow(S, origin="lower", aspect="auto", extent=[t[0], t[-1], f[0], f[-1]],
                  cmap="magma", vmin=vmax - 80, vmax=vmax)
        style(ax, title, "Time (s)", "Frequency (Hz)" if ax is axs[0] else "")
        ax.grid(False)
        ax.set_ylim(0, 6000)
    fig.tight_layout()
    fig.savefig(OUT / "denoise_demo.png", dpi=170, facecolor=BG)
    plt.close(fig)
    return snr_in, snr_out


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(11, 4.6), facecolor=BG)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def box(x, y, w, h, title, sub, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=PANEL, ec=col, lw=1.6))
        ax.text(x + w / 2, y + h * 0.66, title, color=FG, ha="center", va="center",
                fontsize=9.5, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.27, sub, color=MUTED, ha="center", va="center", fontsize=7.6)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.3))

    ax.text(0.1, 4.42, "A  Denoising chain", color=ACC, fontsize=11, fontweight="bold")
    top = [("STFT", "Hann ~32 ms\n75 % overlap"), ("Noise PSD", "smoothed sliding\nminimum + bias"),
           ("A-priori SNR", "decision-directed\n(Ephraim-Malah)"), ("Gain", "Wiener or\nMMSE-LSA"),
           ("Smooth + ISTFT", "2-D gain smoothing\n70 Hz high-pass")]
    w, g = 1.78, 0.28
    for i, (t, s) in enumerate(top):
        x = 0.1 + i * (w + g)
        box(x, 2.85, w, 1.2, t, s, ACC)
        if i:
            arrow(x - g, 3.45, x, 3.45)

    ax.text(0.1, 2.35, "B  Voice analyser (falsetto-robust)", color=WARN, fontsize=11, fontweight="bold")
    bot = [("YIN F0", "60-700 Hz\nparabolic refinement"), ("Cepstral lifter", "cut-off below the\npitch period"),
           ("LPC formants", "F1-F4 + per-band SNR\n(F4 -> F3 -> pitch)"), ("Vocal-tract index", "F3/F4 vs male ref.\n-> length in cm"),
           ("Decision", "tract first, F0 second;\nabstains if noise-masked")]
    for i, (t, s) in enumerate(bot):
        x = 0.1 + i * (w + g)
        box(x, 0.45, w, 1.2, t, s, WARN)
        if i:
            arrow(x - g, 1.05, x, 1.05)
    fig.savefig(OUT / "pipeline.png", dpi=170, facecolor=BG, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def _parse_noise_table():
    """Rows (snr, input, correct, wrong, abstained) from benchmarks/results/voice_under_noise.md."""
    rows = []
    for line in (ROOT / "benchmarks" / "results" / "voice_under_noise.md").read_text().splitlines():
        c = [x.strip() for x in line.strip("|").split("|")]
        if len(c) == 6 and c[0].endswith("dB") and c[1] in ("raw", "denoised"):
            rows.append((float(c[0].replace("dB", "")), c[1], *(float(v.strip("%")) for v in c[2:5])))
    return rows


def fig_robustness():
    """Left: sample-rate bug (fixed 2048-pt FFT) vs fix. Right: analyser under noise."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.2, 4.6), facecolor=BG,
                                 gridspec_kw={"width_ratios": [1, 1.5]})
    srs = [8000, 16000, 44100]
    old, new = [], []
    for sr in srs:
        clean = np.concatenate([np.zeros(int(.9 * sr)), synth.synth_voice(120, "M", sr=sr, seed=2),
                                np.zeros(int(.9 * sr)), synth.synth_voice(125, "M", sr=sr, seed=3),
                                np.zeros(int(.9 * sr))]).astype(np.float32)
        rng = np.random.default_rng(1)
        n = synth._pink_noise(len(clean), rng)
        n *= np.sqrt(np.mean(clean ** 2) / 10 ** 0.5) / np.std(n)
        x = clean + n.astype(np.float32)
        base = si_sdr(x, clean)
        old.append(si_sdr(vc.denoise(x, sr, 1.0, "lsa", n_fft=2048)[0], clean) - base)
        new.append(si_sdr(vc.denoise(x, sr, 1.0, "lsa")[0], clean) - base)
    xs = np.arange(len(srs))
    style(a1, "Sample-rate bug: fixed 2048-pt FFT vs ~32 ms window", "sample rate", "SI-SDR improvement (dB), 5 dB pink noise")
    a1.bar(xs - 0.18, old, 0.36, color=RED, label="v2.0: 2048 samples")
    a1.bar(xs + 0.18, new, 0.36, color=ACC, label="v2.1: ~32 ms")
    for i, (o, n_) in enumerate(zip(old, new)):
        a1.text(i - 0.18, o + (0.15 if o >= 0 else -0.5), f"{o:+.1f}", ha="center", color=FG, fontsize=8)
        a1.text(i + 0.18, n_ + 0.15, f"{n_:+.1f}", ha="center", color=FG, fontsize=8)
    a1.axhline(0, color=MUTED, lw=0.8)
    a1.set_xticks(xs, [f"{s / 1000:g} kHz\n({2048 / s * 1000:.0f} ms)" for s in srs])
    a1.legend(facecolor=PANEL, edgecolor="#2a2f3d", labelcolor=FG, fontsize=8)

    rows = _parse_noise_table()
    snrs = sorted({r[0] for r in rows}, reverse=True)
    style(a2, "Voice analyser under noise: it abstains instead of guessing", "input SNR (whole clean signal)   |   left bar: raw input, right bar (hatched): denoised first",
          "share of utterances (%)")
    w = 0.38
    for off, kind, hatch in ((-w / 2 - 0.01, "raw", ""), (w / 2 + 0.01, "denoised", "//")):
        data = {r[0]: np.array(r[2:]) / sum(r[2:]) * 100 for r in rows if r[1] == kind}   # undo rounding
        bottom = np.zeros(len(snrs))
        for j, (name, col) in enumerate((("correct", ACC), ("wrong", RED), ("abstained", "#4a5068"))):
            vals = np.array([data[s][j] for s in snrs])
            a2.bar(np.arange(len(snrs)) + off, vals, w, bottom=bottom, color=col, hatch=hatch,
                   edgecolor=BG, lw=0.6, label=name if kind == "raw" else None)
            bottom += vals
    a2.set_xticks(np.arange(len(snrs)), [f"{s:+.0f} dB" for s in snrs])
    a2.legend(facecolor=PANEL, edgecolor="#2a2f3d", labelcolor=FG, fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "robustness.png", dpi=170, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    fig_falsetto()
    si, so = fig_denoise()
    fig_pipeline()
    fig_robustness()
    print(f"figures written to {OUT}   (denoise demo: {si:.1f} -> {so:.1f} dB SNR)")
