# Voice analyser under noise (synthetic speech, VoiceClean Alpha 1.0)

27 synthetic utterances (male modal, male falsetto, female modal; 3 F0 values x 3 seeds) x white and pink
noise x 3 independent noise draws = 162 analyses per cell. SNR is over the whole clean signal; in this
synthetic speech the spectrum falls steeply, so F3/F4 are masked at much higher overall SNRs than in a
typical real recording. "denoised" = after the Alpha 1.0 LSA denoiser; "raw-first" = the rule used by the CLI
and GUI (`voice.pick_best`: analyse the original signal, fall back to the denoised one only when the raw
analysis abstains). A confident wrong answer is worse than an abstention.

Reproduce: `python benchmarks/voice_under_noise.py` (about 5 min; run with `--snrs` in two batches on slow machines).

| SNR | input | correct | wrong | abstained | median F0 err |
|---|---|---|---|---|---|
| +60 dB | raw | 100% | 0% | 0% | 0.5 % |
| +60 dB | denoised | 98% | 2% | 0% | 0.5 % |
| +60 dB | raw-first (CLI/GUI rule) | 100% | 0% | 0% | 0.5 % |
| +40 dB | raw | 70% | 0% | 30% | 0.5 % |
| +40 dB | denoised | 85% | 3% | 12% | 0.5 % |
| +40 dB | raw-first (CLI/GUI rule) | 85% | 3% | 12% | 0.5 % |
| +30 dB | raw | 67% | 0% | 33% | 0.5 % |
| +30 dB | denoised | 67% | 4% | 30% | 0.6 % |
| +30 dB | raw-first (CLI/GUI rule) | 67% | 4% | 30% | 0.6 % |
| +20 dB | raw | 22% | 0% | 78% | 0.5 % |
| +20 dB | denoised | 60% | 0% | 40% | 0.6 % |
| +20 dB | raw-first (CLI/GUI rule) | 60% | 0% | 40% | 0.6 % |
| +10 dB | raw | 22% | 0% | 78% | 0.6 % |
| +10 dB | denoised | 22% | 0% | 78% | 0.6 % |
| +10 dB | raw-first (CLI/GUI rule) | 22% | 0% | 78% | 0.6 % |
| +0 dB | raw | 22% | 1% | 77% | 0.4 % |
| +0 dB | denoised | 21% | 0% | 79% | 0.5 % |
| +0 dB | raw-first (CLI/GUI rule) | 22% | 1% | 77% | 0.5 % |

Reading it honestly:

- Raw analysis never produced a wrong answer at >= 30 dB, but abstains a lot (it cannot see F3/F4 under noise).
- Denoising first gives more answers at 20-40 dB, but shifts F3/F4 slightly, which costs a few wrong answers.
  With the Alpha 1.0 denoiser this downstream effect is *slightly worse* than with the v2.1 denoiser (v2.1 numbers from
  the previous release's file: +40 dB denoised 90 % correct / 4 % wrong, +20 dB 65 % correct; Alpha 1.0: 85 % / 3 %, 60 %).
  This was not tuned for; it is why the app analyses the raw signal first.
- Everything here is synthetic speech. None of it says anything about real voices.
