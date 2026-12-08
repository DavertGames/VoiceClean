"""Causal noise-PSD tracker with a per-bin speech-presence indicator (MCRA family).

The tracker follows the structure of *Minima-Controlled Recursive Averaging*
(Cohen 2003; Rangachari & Loizou 2006):

1. the periodogram is smoothed over frequency and recursively over time;
2. a running minimum of that smoothed spectrum gives a (biased-low) noise reference;
3. the ratio ``S / S_min`` flags bins where speech is likely present;
4. the noise PSD is a recursive average of the periodogram whose update speed is slowed
   down by the speech-presence probability, so it is *frozen* under speech and follows the
   noise within a few frames in the pauses.

Additions over the textbook scheme:

* a bin flagged *in the current frame* is frozen outright, and periodogram values are clipped
  to ``OUTLIER`` x the current noise before they are averaged in (without this, ~3 % of a speech
  onset leaked into the estimate: +15 dB for a 40 dB burst);
* an optional **broadband-change rule** (off by default, ``BB_HOLD_S``): a noise step *up*
  keeps ``S / S_min`` high in every bin until the old minimum expires (~1 s). Releasing the speech
  flag when >``BB_FRACTION`` of the bins stay flagged does speed up the step response, but on
  the synthetic benchmark it also absorbed loud vowels and amplitude-modulated noise as "noise"
  (pink-AM dSI-SDR +3.7 -> -4.4 dB), so it is opt-in. See ``benchmarks/results/noise_step.md``.
* the whole thing is strictly causal (frame by frame, bounded state), so the same code runs
  offline and in :class:`voiceclean.denoise.StreamingDenoiser`.

This is a re-implementation from the published description, not a port of any reference
code, and its constants were tuned on synthetic data (see the README).
"""
from __future__ import annotations

import numpy as np

# --- constants (tuned on synthetic data; see benchmarks/) -----------------------------------
MIN_WIN_S = 1.0             # length of the running minimum (s)
ALPHA_S = 0.8               # time smoothing of the periodogram
ALPHA_P = 0.2               # smoothing of the speech indicator
ALPHA_D_MIN = 0.85          # noise-update smoothing when speech is certainly absent
DELTA = 4.0                 # S / S_min above this => "speech" (noise-only median is ~2.1, 95th pct ~4.0)
BB_FRACTION = 0.80          # a frame is "broadband" when this share of bins is flagged...
BB_HOLD_S = None            # ...for this long => treat it as a noise change (None = rule off, default)
OUTLIER = 12.0              # a periodogram value is clipped to OUTLIER * noise before it is averaged in
_FREQ_KERNEL = np.array([0.25, 0.5, 0.25])


def _smooth_freq(p: np.ndarray) -> np.ndarray:
    q = np.concatenate(([p[0]], p, [p[-1]]))
    return _FREQ_KERNEL[0] * q[:-2] + _FREQ_KERNEL[1] * q[1:-1] + _FREQ_KERNEL[2] * q[2:]


class NoiseTracker:
    """Frame-by-frame noise PSD tracker. ``update(power) -> (noise_psd, speech_prob)``."""

    def __init__(self, n_bins: int, sr: int, hop: int, min_win_s: float = MIN_WIN_S,
                 delta: float | None = None):
        self.n_bins = int(n_bins)
        self.delta = float(DELTA if delta is None else delta)
        self.depth = max(8, int(round(min_win_s * sr / hop)))
        self.bb_hold = None if BB_HOLD_S is None else max(2, int(round(BB_HOLD_S * sr / hop)))
        self.lam = None                       # noise PSD
        self.s = None                         # smoothed periodogram
        self.p = None                         # smoothed speech indicator
        self.ring = None                      # last `depth` values of s (running-minimum memory)
        self.pos = 0
        self.bb_count = 0

    @property
    def ready(self) -> bool:
        return self.lam is not None

    def init(self, power: np.ndarray) -> None:
        """Start from a spectrum that is assumed to be noise only."""
        p0 = np.maximum(_smooth_freq(np.asarray(power, dtype=np.float64)), 1e-12)
        self.lam = p0.copy()
        self.s = p0.copy()
        self.p = np.zeros(self.n_bins)
        self.ring = np.tile(p0, (self.depth, 1))
        self.pos = 0
        self.bb_count = 0

    def update(self, power: np.ndarray, force_noise: bool = False):
        """Process one periodogram. ``force_noise`` pins the speech indicator to 0 (start-up)."""
        power = np.asarray(power, dtype=np.float64)
        if self.lam is None:
            self.init(power)
        s = ALPHA_S * self.s + (1 - ALPHA_S) * _smooth_freq(power)
        self.s = s
        self.ring[self.pos] = s
        self.pos = (self.pos + 1) % self.depth
        s_min = np.maximum(self.ring.min(axis=0), 1e-12)

        flag = (s / s_min) > self.delta
        if force_noise:
            flag = np.zeros_like(flag)
        else:
            if self.bb_hold is not None:
                self.bb_count = self.bb_count + 1 if flag.mean() > BB_FRACTION else 0
                if self.bb_count >= self.bb_hold:         # broadband change => noise, not speech
                    flag = np.zeros_like(flag)
        self.p = ALPHA_P * self.p + (1 - ALPHA_P) * flag
        # A bin flagged *in this frame* is frozen outright (the smoothed probability alone lets ~3 %
        # of a speech onset leak into the noise estimate: +15 dB for a 40 dB burst).
        p_eff = np.maximum(self.p, flag)
        a_d = ALPHA_D_MIN + (1 - ALPHA_D_MIN) * p_eff
        upd = np.minimum(power, OUTLIER * self.lam)
        self.lam = np.maximum(a_d * self.lam + (1 - a_d) * upd, 1e-12)
        return self.lam, p_eff
