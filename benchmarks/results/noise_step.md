# Noise-step benchmark (+10 dB at t = 4 s, pink noise, synthetic speech)

Attenuation of the noise-only pauses in dB; higher is better.

| system | before step | +0..1 s | +1..2 s | +2..3.5 s | pink-AM dSI-SDR |
|---|---|---|---|---|---|
| v2.1 lsa (frozen) | 20.7 | 5.4 | 19.1 | 21.2 | n/a |
| Alpha 1.0 omlsa (default) | 22.8 | 4.8 | 18.3 | 24.9 | +3.7 |
| Alpha 1.0 + broadband rule (0.6 s) | 22.8 | 4.8 | 19.1 | 24.9 | +3.5 |
| Alpha 1.0 + broadband rule (0.25 s) | 22.8 | 8.2 | 19.1 | 24.9 | -4.4 |

The broadband-change rule (`noise.BB_HOLD_S`, off by default) speeds up the first second after a step but also treats loud vowels and amplitude-modulated noise as 'noise change' and damages them; the default is therefore *off*.
