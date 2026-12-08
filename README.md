<h1 align="center">VoiceClean</h1>
<p align="center"><b>Alpha 1.0</b> · by <b>David García (DavertBlaze)</b> · Medellín, Colombia · 2026</p>

VoiceClean is a NumPy/SciPy toolkit for cleaning speech recordings and analysing voices: a causal
spectral noise reducer (offline **and** streaming), a small voice-chain toolbox (hum, clicks, sibilance,
loudness), honest evaluation metrics, and a falsetto-robust voice analyser with a Tk GUI and a CLI.

> **Status: alpha.** Everything was tested on **synthetic** speech and noise. No real-speech corpus and
> no listening test went into the numbers below, and the GUI could not be run in the build environment
> (no Tk). Read [Status and limits](#status-and-limits) before relying on it.

## Download

Pre-built apps are published on the repository's **Releases** page (Windows x64, macOS Apple Silicon, macOS Intel): unzip the
whole file and run `VoiceClean`. They are **not code-signed**, so Windows SmartScreen / macOS Gatekeeper will warn the first
time; the release notes explain how to open them. To run from source instead, see [Install](#install).

## What is in Alpha 1.0

| Area | What it does |
|---|---|
| Denoiser | MCRA-type causal noise tracker + decision-directed SNR + **OM-LSA** / LSA / Wiener gain; one engine for offline and `StreamingDenoiser` (identical to the offline *causal* mode, 32-46 ms latency; see the phase note below) |
| Multichannel | one gain linked across channels: stereo image kept, out-of-phase pairs not cancelled |
| Metrics | noise removal and speech damage reported **separately**; exact shadow-filter metrics with a reference; musical-noise indicator; speech-leakage check |
| Voice chain | mains-hum removal (auto 50/60 Hz), declick, de-esser, BS.1770 loudness (LUFS), loudness matching, look-ahead limiter, TPDF dither |
| Voice analysis | F0, formants F1-F4, formant dispersion and apparent vocal-tract length, H1-H2, cepstral peak prominence; optional (uncalibrated) male/female label that does not confuse male falsetto with a female voice |
| Interfaces | `voiceclean` CLI (`denoise`, `analyze`, `measure`, `selftest`), Python API, Tk GUI (live analysis runs off the GUI thread) |

## Install

```bash
pip install -e .                 # core: numpy, scipy, soundfile
pip install -e ".[gui]"          # + matplotlib, sounddevice, av (Linux also needs: sudo apt install python3-tk libportaudio2)
pip install -e ".[codecs]"       # only M4A/AAC/MP4/WMA/Opus decoding (PyAV bundles FFmpeg)
pip install -e ".[eval]"         # + STOI, PESQ, noisereduce for the benchmark
pip install -e ".[dev]"          # + pytest, ruff
```

## Use

```bash
voiceclean                                   # GUI
voiceclean denoise talk.wav                  # -> talk_clean.wav (24-bit, channel layout kept)
voiceclean denoise talk.wav --hum auto --declick --deess --lufs -16 --bits 16 -o podcast.wav
voiceclean denoise talk.wav -m lsa -s 0.8    # smoothest setting, gentler
voiceclean measure talk.wav                  # LUFS, true peak, noise floor
voiceclean analyze talk.wav --json --no-label   # measures only, no male/female label
voiceclean selftest
```

```python
import voiceclean as vc
from voiceclean.audio import read_audio, write_audio

x, sr = read_audio("talk.wav", mono=False)           # (n,) or (n, channels)
y, info = vc.denoise(x, sr, strength=1.0, method="omlsa")
print(info["metrics"]["noise_attenuation_db"], info["metrics"]["speech_level_change_db"],
      info["metrics"]["over_suppression"], info["metrics"]["speech_leakage_pct"])

sd = vc.StreamingDenoiser(sr, channels=1)             # real-time / block-based
out = [sd.process(block) for block in blocks] + [sd.flush()]

voice = vc.analyze_voice(x_mono, sr, classify=False)  # voice.f0, voice.vtl_cm, voice.delta_f_hz, voice.cpp_db ...
```

**Input formats.** WAV, FLAC, OGG and AIFF are read with soundfile. **M4A / AAC / MP4 / WMA / Opus** (and anything
FFmpeg understands) are read through PyAV (`pip install av`, included in the `gui` and `codecs` extras) or, failing that,
an `ffmpeg` executable on PATH (or in `$VOICECLEAN_FFMPEG`). Output is WAV or FLAC only; there is no M4A/AAC/MP3 writer.

## Long recordings (30+ minutes)

Files longer than 2 minutes are processed automatically in 30 s blocks with bounded memory (`denoise(..., chunked=None)`;
force with `chunked=True/False`). Measured on this synthetic material (`longbench`-style runs, 1 CPU core):

| | old whole-file path | block path |
|---|---|---|
| 5 min mono, 44.1 kHz: peak memory | 2.7 GB | 0.46 GB |
| 3 min mono: extra peak over the input | 1.6 GB | 0.19 GB |
| 30 min mono: time / peak memory | ~16 GB (extrapolated, grows linearly) | 68 s / 1.1 GB |
| 30 min **stereo**: extra peak over the 0.64 GB input | (not run) | 1.6 GB, ~90 s |

Quality is the same as the whole-file path (identical ΔSI-SDR, +7.06 dB on the test signal; each block is high-passed in zero
phase with 1.5 s of context). In block mode `info['gain']`, `['mask']`, `['spp']` and `['noise_raw']` are `None` (use
`info['noise'] / info['noise_gain']` for the removed signal at its true level). The GUI also draws a decimated spectrogram (it
used to analyse every frame of the file twice) and the voice analysis looks at 120 s of evenly spaced excerpts
(`analyze_voice(max_seconds=...)`; a 30 min file takes about 6 s instead of minutes).

**Phase note (streaming).** `StreamingDenoiser` uses a causal 70 Hz high-pass, which rotates the phase of everything below
~200 Hz. Levels and noise attenuation are unchanged, but a waveform-matching metric like SI-SDR drops by about 10 dB on the
benchmark signal (voice fundamental at 130 Hz) compared with the zero-phase offline path. This was found late and is not yet
fixed for real-time use; pass `hpf=False` and high-pass yourself if it matters.

## How the denoiser works

```
x -> 70 Hz high-pass -> STFT (32-46 ms, 75 % overlap, Hann)
  -> noise tracker (smoothed periodogram, running minimum 1 s, S/Smin speech flag,
                    recursive average frozen where speech is flagged)  -> speech-presence prob.
  -> a-priori SNR (decision-directed, a = 0.94)
  -> gain: Wiener | LSA | OM-LSA (LSA weighted by posterior speech presence, floor -26 dB)
  -> light smoothing across frequency, fast attack / slow release -> ISTFT overlap-add
```

Everything between STFT and ISTFT runs frame by frame with bounded state, so offline and streaming share
the code. The tracker is a re-implementation from the published description of the MCRA family
(Cohen 2003; Rangachari & Loizou 2006), not a port; its constants were tuned on synthetic data.

## Results (synthetic data, `benchmarks/`)

`python benchmarks/evaluate.py`: 10 synthetic utterances × 4 noise types × input SNR −5/0/5/10 dB,
mean improvement over the noisy input. v2.1 is the previous release's algorithm, frozen as
`denoise_legacy.py` and run on identical data. Full tables: `benchmarks/results/synthetic.md`.

| ΔSI-SDR (dB) | spec-sub | v2.1 Wiener | v2.1 LSA | Wiener | LSA | **OM-LSA** |
|---|---|---|---|---|---|---|
| white | +10.8 | +10.4 | +9.9 | +10.6 | +9.8 | +10.8 |
| pink | +7.0 | +8.8 | +9.1 | +9.0 | +9.0 | +9.4 |
| pink, amplitude-modulated | +0.9 | +2.7 | +2.8 | +3.6 | +3.6 | +3.6 |
| 4-talker babble | +0.9 | +0.7 | +0.7 | +1.0 | +1.0 | +1.0 |
| **all** | +4.9 | +5.7 | +5.6 | +6.0 | +5.8 | **+6.2** |
| Δ segmental SNR (all) | +4.7 | +3.6 | +4.0 | +5.1 | +5.0 | +5.2 |
| noise reduction, dB (shadow) | n/a | n/a | n/a | 9.0 | 7.2 | 8.2 |
| speech distortion, dB (shadow; more negative = gentler) | n/a | n/a | n/a | −14.6 | −16.0 | −15.6 |
| musical-noise indicator (kurtosis ratio, ~1 ideal) | n/a | n/a | n/a | 5.6 | **2.0** | 4.4 |

How to read this, without spin:

- **The improvement over v2.1 is real but small.** Paired over the 160 utterance × condition cases, OM-LSA beats
  v2.1 LSA by **+0.55 dB SI-SDR** (95 % CI ±0.07, better in 92 % of cases) and **+1.2 dB segmental SNR**.
- **No classical method does anything for babble** (+1 dB). That needs a learned model; none is included.
- **OM-LSA vs LSA is a trade-off, not a free win.** OM-LSA removes more noise (8.2 vs 7.2 dB) and scores higher
  on SI-SDR, but its musical-noise indicator is 4.4 against 2.0 for plain LSA (and 5.6 for Wiener). That indicator
  is objective, **not** a listening test, and I have not listened to either. If you hear "birdies" in the
  residual, use `-m lsa`. Extra smoothing did not fix it cheaply (it cost 0.4-0.8 dB SI-SDR).
- On white noise a tuned spectral-subtraction baseline ties OM-LSA; it loses clearly on coloured and modulated noise.
- SI-SDR rewards aggressive suppression, which is why the shadow metrics are reported next to it.

**Noise level steps** (`benchmarks/noise_step.py`, pause attenuation in dB after noise gets 10 dB louder at t = 4 s):

| system | before | +0..1 s | +1..2 s | later |
|---|---|---|---|---|
| v2.1 LSA | 20.7 | 5.4 | 19.1 | 21.2 |
| Alpha 1.0 OM-LSA (default) | 22.8 | 4.8 | 18.3 | 24.9 |
| + broadband rule 0.25 s (opt-in) | 22.8 | 8.2 | 19.1 | 24.9 |

The default **does not adapt faster** to a sudden noise increase than v2.1 (about one second of leakage). The
optional rule (`noise.BB_HOLD_S`) does, but it also treats loud vowels and modulated noise as noise
(pink-AM ΔSI-SDR +3.7 → −4.4 dB), so it is off.

**Voice analyser under noise** (`benchmarks/voice_under_noise.md`): at ≥ 30 dB the raw analysis never gave a wrong
label but abstains often; denoising first answers more at 20-40 dB at the cost of a few wrong labels. The app uses
a raw-first rule with a denoised fallback (e.g. +40 dB: 85 % correct / 3 % wrong / 12 % abstained). With the new
denoiser this downstream effect is slightly *worse* than with v2.1 (90 % / 4 % / 6 % at +40 dB).

**The metric I replaced.** v2.1 reported a "dynamic SNR gain" (P95 − P10 of frame levels). It is not an SNR: a gate
that mutes weak frames scored +155 dB on it while *lowering* SI-SDR. Alpha 1.0 reports noise attenuation in pauses,
speech level change, speech leakage into the removed signal, and (with a reference) shadow-filter noise reduction and
speech distortion. They are bounded and the test-suite checks that a gate cannot fool them (reference-free ones remain
estimates).

Speed (1 CPU core of the build sandbox): ~40× real time at 44.1 kHz, offline.

## Voice analysis

Reports F0 (YIN), F1-F4 (LPC on a pitch-independent cepstral envelope), formant dispersion ΔF and the apparent
vocal-tract length `L = c / 2ΔF` (c = 35 000 cm/s), H1-H2, cepstral peak prominence, and band SNRs for F3/F4. When noise
masks F4 or F3 the analyser degrades gracefully (F4 → F3 → pitch only) instead of guessing.

The male/female **label is optional and uncalibrated**: its thresholds were tuned on synthetic speech generated from
the same formant table that defines the index (circular), and "confidence" is a monotone function of an internal score,
not a probability (`VoiceResult.calibrated` is always `False`). Voices overlap heavily across and beyond any binary
division, so treat the continuous measures as the result and the label as a hint. Use `classify=False` / `--no-label`
to switch it off.

## Status and limits

**Verified (automated):** 109 tests pass with `RuntimeWarning` treated as an error, plus the built-in selftest.
They cover: streaming ≡ offline (7e-9), stereo ratio preserved, BS.1770 normative coefficients and the −3.01 LUFS
reference sine at 48/44.1/16 kHz, limiter ceiling, tracker behaviour, metrics a noise gate cannot game, hum/declick/de-ess,
16/24/32-bit I/O, M4A decoding via ffmpeg (a real AAC file) and a stand-in for PyAV, CLI, ring buffer and the live worker thread.

**Not verified:**
- Real speech and real noise. All benchmarks are synthetic; thresholds and tuning are synthetic-calibrated.
- Listening quality. No listening test; musical noise is judged only by an objective indicator.
- The Tk GUI. Tk and audio hardware were unavailable, so the GUI changes were checked only by compiling, by
  resolving every imported name and by a static undefined-name scan.
- PESQ / STOI (optional dependencies absent when the benchmark was produced).
- PyAV itself (the M4A path through PyAV is tested only against a stand-in module; the ffmpeg path is tested with a real AAC file).
- WinRAR/7-Zip opening of the delivered `.rar` (built with a hand-written writer; checked with libarchive and CRC32).

**Known limits / not implemented:** the real-time path's causal high-pass changes LF phase (see above); no dereverberation; no learned (neural) denoiser; the live analyser still re-analyses
its 0.8 s window each step (now off the GUI thread, ~23 ms per step on the sandbox); H1-H2 is not corrected for formant
influence; `BS.1770` meter is a measurement aid, not a certified meter; the technical-brief PDF was not regenerated.

**Roadmap:** calibrate the voice label on real recordings with reported confusion/reliability; evaluate on VoiceBank-DEMAND
or DNS data with PESQ/STOI; optional neural engine (RNNoise / DeepFilterNet via ONNX) behind the same interface;
single-channel WPE dereverberation; H1\*-H2\*; incremental live analysis.

## Layout

```
src/voiceclean/  denoise.py (engine, offline + streaming)  noise.py (tracker)  denoise_legacy.py (frozen v2.1, benchmarks only)
                 metrics.py  loudness.py  dsp_tools.py  voice.py  live.py  audio.py  cli.py  gui.py  selftest.py  synth.py
tests/           109 tests            benchmarks/  evaluate.py  noise_step.py  voice_under_noise.py  results/
scripts/legacy_v2.1/   archived v2.1 figure/PDF generators (not maintained)
packaging/launcher.py  PyInstaller entry point
```

```bash
pytest -q            # needs the [dev] extra
python benchmarks/evaluate.py && python benchmarks/noise_step.py
```

## Building the desktop apps (Windows .exe, macOS .app)

Neither can be cross-built: each must be produced on its own OS. `.github/workflows/build-apps.yml` does it on GitHub's
machines: *Actions -> build-apps -> Run workflow* builds only (download the zips from the run's *Artifacts* and test them);
pushing a tag such as `v1.0.0-alpha.1` builds Windows + macOS (Apple Silicon and Intel) and publishes a pre-release with the
zips and `SHA256SUMS.txt`, using `packaging/RELEASE_NOTES.md` as its description. By hand, on the
target OS with Python 3.12 (python.org build, so Tk is included):

```bash
python -m pip install -e ".[gui]" pyinstaller
python -m PyInstaller --noconfirm --windowed --name VoiceClean --collect-all sounddevice --collect-all soundfile \
    --collect-all av --hidden-import voiceclean.gui --hidden-import matplotlib.backends.backend_tkagg packaging/launcher.py
```

Windows gives `dist/VoiceClean/VoiceClean.exe` (ship the whole folder); macOS gives `dist/VoiceClean.app` (add
`--osx-bundle-identifier ...`, the `NSMicrophoneUsageDescription` key and a signature as in the workflow). Unsigned apps
trigger SmartScreen / Gatekeeper warnings; removing them needs a code-signing certificate (Windows) or an Apple Developer ID
plus notarization (macOS). The workflow has **not been run yet** (its syntax was validated, nothing more), and the apps
have never been launched by the author. The VST3 is a separate C++ port and does not exist yet.

## Credits and license

© 2026 David García (DavertBlaze), Medellín, Colombia. MIT license (see `LICENSE`).
The algorithms follow public literature (Ephraim & Malah 1984/85; Cohen 2003; Rangachari & Loizou 2006; ITU-R BS.1770-4;
de Cheveigné & Kawahara 2002 for YIN); no third-party source code is included.
