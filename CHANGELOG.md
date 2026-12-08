# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/) and the project uses
[Semantic Versioning](https://semver.org/) (pre-releases are marked `-alpha`).

## [Alpha 1.0] - 2026

First release under the name **VoiceClean** (the 2.x "Pro" line is retired and its version numbers are
reset: Alpha 1.0 = `1.0.0a1`). Author: David García (DavertBlaze), Medellín, Colombia.
Everything below was measured; the numbers and the things that were tried and rejected are in the README
and in `benchmarks/results/`.

### Added
- **New causal denoise engine** (`denoise.py`, `noise.py`): MCRA-type noise tracker with per-bin speech
  presence, decision-directed a-priori SNR, and an **OM-LSA** gain (`method="omlsa"`, new default) next to
  `lsa` and `wiener`. One frame-by-frame engine serves both the offline `denoise()` and the new
  **`StreamingDenoiser`** (block-based, 32 ms latency, identical output to offline to 7e-9).
- **Multichannel audio** with one gain linked across channels (stereo image preserved; out-of-phase pairs
  no longer cancel as they did with the old mono mix-down). Output keeps the channel layout.
- **Honest metrics** (`metrics.py`): `noise_speech_split` (noise attenuation and speech level change
  reported separately, bounded), `speech_leakage_pct` (voiced speech inside the removed signal),
  `shadow_metrics` (exact noise reduction / speech distortion via the shadow-filter method) and
  `kurtosis_ratio` (musical-noise indicator).
- **Loudness** (`loudness.py`): BS.1770-4 / EBU R128 integrated LUFS with gating (normative 48 kHz
  coefficients, re-discretised for other rates), loudness matching, normalisation to a target, 4x
  true-peak estimate and a look-ahead peak limiter. The GUI's A/B is now loudness-matched.
- **Voice-chain tools** (`dsp_tools.py`): mains-hum removal (auto 50/60 Hz, follows drift, notches only
  prominent harmonics), declick, split-band de-esser. CLI: `--hum`, `--declick`, `--deess`, `--lufs`.
- **I/O**: multichannel read/write, 16/24/32-bit output, TPDF dither at 16 bit, built-in WAV writer when
  `soundfile` is missing. CLI: `--bits`, `--mono`, `--ceiling`; new `voiceclean measure`.
- **Voice analysis**: formant dispersion `delta_f_hz` and a physical vocal-tract length `c / 2dF`, cepstral
  peak prominence `cpp_db`, `stable_frames`, an optional label (`classify=False`, `--no-label`, GUI toggle),
  an explicit `calibrated=False` flag, and the raw-first / denoised-fallback rule (`pick_best`).
- `LiveWorker`: live analysis runs in a background thread and the GUI only polls it; `LiveAnalyzer` uses a
  ring buffer instead of shifting the whole buffer on every audio block.
- Benchmarks: frozen v2.1 denoiser (`denoise_legacy.py`) for A/B; shadow-metric tables; `noise_step.py`.
- 109 tests (was 35), including: streaming == offline, stereo/out-of-phase, BS.1770 coefficients and
  reference sine, limiter ceiling, metrics that a noise gate cannot game, hum/declick/de-ess behaviour.

### Added (post-release)
- `packaging/launcher.py` and `.github/workflows/build-apps.yml`: builds the Windows `.exe` folder and the macOS `.app`
  (ad-hoc signed, microphone permission text; Apple Silicon and Intel) on GitHub-hosted runners, and publishes them as a
  pre-release with SHA256 sums when a `v*` tag is pushed. Syntax-checked only; not yet run.

### Fixed (post-release)
- **30+ minute recordings froze the app.** The engine built time-frequency matrices of the whole file (~2.7 GB for 5 min,
  ~16 GB extrapolated for 30 min), the GUI computed full-length spectrograms twice, and the voice analysis walked every frame.
  Now: automatic 30 s block processing above 2 min (flat memory, same quality), decimated spectrograms, block-wise level
  statistics (the metrics were also converting the entire file to float64), and a 120 s excerpt cap for voice analysis.
  30 min mono: 68 s, 1.1 GB peak; 30 min stereo: 1.6 GB extra.
- Found while doing this: the causal high-pass in `StreamingDenoiser` costs ~10 dB of SI-SDR (phase, not level); documented,
  `hpf=False` option added, block mode uses a zero-phase high-pass per block. Real-time fix still open.
- **M4A / AAC / MP4 / WMA / Opus could not be opened** (libsndfile does not decode them). `read_audio` now falls back
  to PyAV and then to an `ffmpeg` executable, with an actionable error if neither exists; the GUI file dialog lists
  these formats; `pip install av` is part of the `gui` extra (new `codecs` extra).

### Changed
- Default method is `omlsa`, default strength 1.0 (the value benchmarked; was 1.4). GUI labels state the
  trade-off ("most noise removed" vs "smoothest, least musical noise").
- The high-pass now runs *before* the noise tracker (zero-phase offline, causal in streaming).
- `snr_gain_db` / `snr_before_db` / `snr_after_db` are **removed** from `info["metrics"]`; use
  `noise_attenuation_db`, `speech_level_change_db`, `speech_leakage_pct`, `over_suppression`.
  (`noise_floor_*` stay, clamped at -100 dBFS.)
- "Noise only" in `info` now also has `noise_raw` at its true level (`noise` stays normalised for listening).
- CLI and GUI analyse the *original* signal first and fall back to the denoised one only when it is
  inconclusive. The label's "confidence" is shown as "score strength (uncalibrated)".
- GUI can save without `soundfile` (WAV); optional "save at -16 LUFS".

### Fixed
- The 2.1 "dynamic SNR gain" rewarded noise gates without bound (+155 dB for a gate that lowers SI-SDR).
- A speech onset leaked ~3 % of its energy into the noise estimate (+15 dB for a 40 dB burst); frozen now.
- `speech_level_change_db` was stuck at 0.0 at low SNR because of a fixed "+15 dB" frame rule; thresholds are
  now relative to the file's dynamic range.
- Two-channel input was rejected / averaged to mono.

### Tried and rejected (measured, kept out of the defaults)
- **Broadband-change rule** in the noise tracker: faster after a +10 dB noise step (8.2 vs 4.8 dB of pause
  attenuation in the first second) but pink-AM dSI-SDR falls from +3.7 to -4.4 dB. Kept as opt-in.
- **16 kHz / order-16 voice analysis**: F3 became more accurate but moved male-falsetto cases into
  `UNCERTAIN` because the thresholds were calibrated on the 10 kHz analyser (clean-input accuracy 100 % -> 80 %).
  Reverted to 10 kHz.
- **Steady-vowel selection** for the formant medians: -4 % clean-input accuracy on the synthetic set; now
  opt-in (`stable_only=True`).
- More gain smoothing to reduce OM-LSA's musical-noise indicator: cost 0.4-0.8 dB SI-SDR for little gain.

### Removed
- The v2.1 technical-brief PDF and figures (they described v2.1); their generator scripts are archived in
  `scripts/legacy_v2.1/`. `.venv`, `__pycache__` and `egg-info` are no longer shipped.

## [2.1.0-alpha] - - 2026-11-26

Driven by a new benchmark harness that exposed defects in 2.0 (details in the README).

### Fixed
- **Denoiser depended on the sample rate.** A fixed 2048-sample FFT was a 256 ms window at 8 kHz
  (+0.8 dB SI-SDR instead of +5.8). The window is now ~32 ms at any rate (`stft_params`);
  44.1/48 kHz behaviour is unchanged.
- **Start-up artefact in the noise tracker:** the first ~0.75 s kept ~15 dB more residual noise than
  later pauses (smoothing filter started from zero; STFT zero-padding frames biased the sliding
  minimum). The tracker is now shared as `denoise.noise_psd` and used by the benchmark baseline too.
- `denoise()` crashed on empty or very short input; it now pads internally and returns the input
  length, and raises `ValueError` for empty / non-1-D / non-finite input or unknown options.
- Output level followed the loudest noise peak (a single click moved the speech level by 3 dB).
  Default is now no re-scaling; the old behaviour is `level_match="peak"`.
- Voice analyser gave confident wrong labels when noise masked F3/F4. It now measures per-band SNR
  and degrades F4 -> F3 -> pitch-only. F3-only evidence also yields to a contradicting F0 sooner.
- Pitch-only results no longer return `FEMALE` (male falsetto overlaps the female pitch range);
  they are `MALE` or `UNCERTAIN`.

### Changed
- **Single-file `app.py` replaced by an installable `src/voiceclean/` package** (`voiceclean`
  command, `python -m voiceclean`); GUI isolated in `voiceclean.gui`. `requirements*.txt` replaced
  by `pyproject.toml` extras (`gui`, `eval`, `dev`).
- Noise tracker is documented as a *simplified* sliding-minimum tracker, not full minimum statistics.
- `VoiceResult.band_snr_db` (F3-band, F4-band SNR) added.
- WAV read/write falls back to SciPy when `soundfile` is unavailable.

### Added
- `voiceclean.metrics`: SI-SDR, SNR, segmental SNR, optional STOI / wide-band PESQ.
- `benchmarks/evaluate.py` (vs. a tuned spectral-subtraction baseline; synthetic or real corpora)
  and `benchmarks/voice_under_noise.py`, with committed results.
- Selftest covers 8 / 16 / 44.1 kHz; 35 pytest tests including a regression for every fix above.
- CI: lint for hard errors, coverage, selftest and benchmark smoke test.

## [2.0.0-alpha] - 2026-11-12

### Fixed
- **Male falsetto was classified as female.** The decision relied mainly on F0, which is
  high in falsetto. It now relies primarily on an estimate of vocal-tract length derived
  from F3/F4, with F0 as a secondary cue whose weight collapses when it contradicts the
  vocal tract.
- Pitch tracker capped at 400 Hz (octave errors / missed notes in falsetto). Replaced by
  YIN with a 60-700 Hz range and parabolic refinement.
- LPC formant tracking locked onto harmonics of high-pitched voices. LPC is now fitted
  to a cepstrally smoothed spectrum whose lifter follows the pitch period.
- Vowel-dependent bias in the vocal-tract index (F1/F2 swing +-50 % with the vowel);
  only F3/F4 are used now.

### Added
- MMSE-LSA (Ephraim-Malah) gain as an alternative to the Wiener gain.
- Objective metrics: noise-floor reduction, dynamic SNR gain, real-time factor.
- Voice report: F1-F4, vocal-tract length (cm), H1-H2, phonation (modal / falsetto / breathy).
- Live analyzer: pitch track with male/female bands, phonation badge, vocal-tract length.
- Waveform comparison panel, menu bar and keyboard shortcuts, clipping warning while recording.
- Export: 24-bit WAV/FLAC, JSON analysis report, PNG figure.
- Command-line interface (`denoise`, `analyze`, `selftest`).
- Synthetic voice generator, self-test and a pytest suite; GitHub Actions CI.

### Changed
- Minimum-statistics noise bias tuned from 2.0 to 1.2 on the synthetic benchmark.
- Code reorganised: dataclasses, type hints, logging, GUI-independent DSP core.

## [1.0.0]
- Initial release: spectral-subtraction/Wiener denoiser, LPC formant analysis, live analyzer.
