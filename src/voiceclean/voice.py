"""Voice analysis: F0 (YIN), formants (cepstrally smoothed LPC), vocal-tract length, phonation.

The analyser estimates *acoustic vocal-tract characteristics*. It is a signal-analysis
tool, not a determination of anyone's gender identity.

Alpha 1.0 reports continuous physical measures first (F0 distribution, formant dispersion
``delta_f_hz``, apparent vocal-tract length, H1-H2, cepstral peak prominence); the male/female
label is an optional, **uncalibrated** convenience (``classify=False`` turns it off). Its
thresholds were tuned on synthetic speech only and the reported "confidence" is a monotone
function of an internal score, not a probability.
"""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy import signal
from scipy.linalg import solve_toeplitz

TS_ANALYSIS = 10_000        # sample rate used for pitch / formant analysis (thresholds are calibrated for it)

# Analysis framing @ TS_ANALYSIS (51 ms frames, 12.8 ms hop)
FRAME, HOP_A, NFFT_A = 512, 128, 1024
LPC_ORDER = 12
F0_MIN, F0_MAX = 60.0, 700.0          # wide enough for male falsetto

# Anatomical reference values (Peterson & Barney 1952, Hillenbrand et al. 1995)
FORMANT_REF_MALE = np.array([500.0, 1500.0, 2450.0, 3500.0])   # vowel-averaged F1..F4
# F1/F2 swing by +-50 % with the vowel, F3 by ~15 %, F4 by <3 % -> only F3/F4 are used.
VT_WEIGHT_F3, VT_WEIGHT_F4 = 0.30, 0.70      # weights when F4 is tracked (else F3 only)
VTL_REF_MALE_CM = 17.5
SPEED_OF_SOUND_CM_S = 35_000.0   # in the warm, humid vocal tract
STABLE_TOL = 0.06           # relative F2/F3 change between adjacent frames still counted as a steady vowel
VTL_RATIO_MID = 1.07        # measured on synthetic speech: male ~0.99, female ~1.15
VTL_SCALE_F4 = 0.05         # decision slope with F3+F4
VTL_SCALE_F3 = 0.08         # F3 only: noisier, so softer slope
F0_REF_HZ = 165.0           # classical male/female pitch boundary
FALSETTO_F0_MIN = 200.0     # above typical modal male speaking range
F3_BAND_HZ = (2000.0, 3300.0)        # where F3 lives
F4_BAND_HZ = (3300.0, 4800.0)        # where F4 lives
BAND_SNR_MIN_DB = 5.0       # below this a formant band is masked by noise (calibrated on synthetic speech:
                            # accuracy is ~50 % under 5 dB and >90 % above it)


@dataclass
class VoiceResult:
    label: str                       # MALE / FEMALE / UNCERTAIN
    confidence: float                # %
    score: float                     # + = female, - = male
    f0: float
    f0_range: tuple = (0.0, 0.0)     # P5 .. P95
    formants: list = field(default_factory=lambda: [None] * 4)
    vtl_cm: Optional[float] = None   # estimated vocal-tract length
    vt_ratio: Optional[float] = None
    phonation: str = "Modal"         # Modal / Falsetto / Breathy
    h1h2: Optional[float] = None
    note: str = ""
    frames: int = 0
    band_snr_db: Optional[tuple] = None   # (F3-band, F4-band) SNR; None when no pause allowed measuring it
    delta_f_hz: Optional[float] = None    # formant dispersion (uniform-tube fit of F3/F4); VTL = c / 2 dF
    cpp_db: Optional[float] = None        # cepstral peak prominence (higher = more periodic / less breathy)
    stable_frames: int = 0                # frames used for the formant medians (steady vowel nuclei)
    classified: bool = True               # False when the label was switched off
    calibrated: bool = False              # the label/confidence have NOT been calibrated on real speech

    f1 = property(lambda s: s.formants[0])
    f2 = property(lambda s: s.formants[1])
    f3 = property(lambda s: s.formants[2])
    f4 = property(lambda s: s.formants[3])

    @property
    def falsetto(self) -> bool:
        return self.phonation == "Falsetto"

    @property
    def headline(self) -> str:
        tag = " (falsetto)" if self.falsetto else ""
        return f"{self.label}{tag}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["f0_range"] = list(self.f0_range)
        if self.band_snr_db is not None:
            d["band_snr_db"] = list(self.band_snr_db)
        return d


@dataclass
class FrameFeatures:
    f0: np.ndarray
    formants: np.ndarray            # (n, 4), NaN where F4 is missing
    h1h2: np.ndarray
    poly: Optional[np.ndarray] = None   # last LPC polynomial (for the live envelope)
    band_snr_db: Optional[tuple] = None   # (F3-band, F4-band) speech-to-noise ratio; None: no pause to measure
    cpp: Optional[np.ndarray] = None
    stable: Optional[np.ndarray] = None   # bool per formant row: steady vowel nucleus

    @property
    def n_voiced(self) -> int:
        return len(self.f0)


def _yin(frame: np.ndarray, fs: int, thr: float = 0.25):
    """YIN pitch estimator for one frame. Returns F0 in Hz or None (unvoiced)."""
    n = len(frame)
    tau_max = int(fs / F0_MIN)
    tau_min = max(int(fs / F0_MAX), 2)
    w = n - tau_max
    if w < tau_max // 2:
        return None
    cs = np.concatenate(([0.0], np.cumsum(frame ** 2)))
    e0 = cs[w]
    nfft = 1 << int(np.ceil(np.log2(n + w)))
    r = np.fft.irfft(np.fft.rfft(frame, nfft) * np.conj(np.fft.rfft(frame[:w], nfft)),
                     nfft)[: tau_max + 1]
    taus = np.arange(tau_max + 1)
    d = e0 + (cs[w + taus] - cs[taus]) - 2.0 * r
    cm = np.ones(tau_max + 1)
    cum = np.cumsum(d[1:])
    cm[1:] = d[1:] * taus[1:] / np.maximum(cum, 1e-12)

    seg = cm[tau_min: tau_max + 1]
    below = np.where(seg < 0.15)[0]
    if len(below):                                  # first dip below threshold
        k = int(below[0])
        while k + 1 < len(seg) and seg[k + 1] < seg[k]:
            k += 1
    else:
        k = int(np.argmin(seg))
    if seg[k] > thr:
        return None
    tau = tau_min + k
    if 1 <= tau < tau_max:                          # parabolic refinement
        a, b, c = cm[tau - 1], cm[tau], cm[tau + 1]
        den = a - 2 * b + c
        if abs(den) > 1e-12:
            tau = tau + 0.5 * (a - c) / den
    return fs / tau if tau > 0 else None


def _h1h2(frame: np.ndarray, f0: float, fs: int) -> Optional[float]:
    """Uncorrected H1-H2 (dB): large (>10) in falsetto / breathy phonation."""
    if f0 < 90 or 2.2 * f0 > fs / 2:
        return None
    w = np.hanning(len(frame))
    spec = np.abs(np.fft.rfft(frame * w, 4096))
    fr = np.fft.rfftfreq(4096, 1.0 / fs)

    def peak(fc):
        m = (fr >= 0.88 * fc) & (fr <= 1.12 * fc)
        return 20 * np.log10(spec[m].max() + 1e-12) if m.any() else None

    h1, h2 = peak(f0), peak(2 * f0)
    return None if h1 is None or h2 is None else float(h1 - h2)


def _cpp(frame: np.ndarray, fs: int, f0: float) -> Optional[float]:
    """Cepstral peak prominence (dB): cepstral peak near the pitch period over a regression line."""
    w = np.hanning(len(frame))
    spec_db = 10 * np.log10(np.abs(np.fft.rfft(frame * w, NFFT_A)) ** 2 + 1e-12)
    cep = np.abs(np.fft.irfft(spec_db, NFFT_A))
    lo, hi = int(fs / F0_MAX), int(fs / F0_MIN)
    if hi >= NFFT_A // 2 or hi - lo < 8:
        return None
    q = np.arange(lo, hi + 1)
    slope, icpt = np.polyfit(q, cep[lo:hi + 1], 1)
    a, b = max(int(fs / (1.2 * f0)), lo), min(int(fs / (0.8 * f0)), hi)
    if b <= a:
        return None
    k = a + int(np.argmax(cep[a:b + 1]))
    return float(cep[k] - (slope * k + icpt))


def formant_dispersion(formants) -> Optional[float]:
    """Formant dispersion dF (Hz): least-squares slope of F_n against (n - 1/2) through the origin,
    using F3 and F4 (F3 alone when F4 is missing). Uniform-tube model: F_n = (n - 1/2) dF, and the
    apparent vocal-tract length is ``L = c / (2 dF)``. F1/F2 are excluded (vowel dependent)."""
    if formants is None or len(formants) < 3:
        return None
    pts = [(n + 1 - 0.5, float(formants[n])) for n in (2, 3)
           if n < len(formants) and formants[n] is not None and np.isfinite(formants[n])]
    if not pts:
        return None
    num = sum(k * f for k, f in pts)
    den = sum(k * k for k, _ in pts)
    return float(num / den)


def _envelope_poly(seg: np.ndarray, fs: int, f0: float, order: int = LPC_ORDER):
    """All-pole model of the *vocal-tract envelope*, independent of pitch.

    Plain LPC on a high-pitched voice (falsetto, F0 > 250 Hz) places poles on
    individual harmonics and returns wrong formants. Here the log spectrum is
    low-quefrency liftered with a cut-off below the pitch period, which removes
    the harmonic comb; the smoothed power spectrum is then converted to an
    autocorrelation and fitted with Levinson/Toeplitz LPC.
    """
    seg = seg * np.hanning(len(seg))
    power = np.abs(np.fft.rfft(seg, NFFT_A)) ** 2 + 1e-10
    cep = np.fft.irfft(np.log(power), NFFT_A)
    q = int(np.clip(0.8 * fs / f0, 12, 70))
    lifter = np.zeros(NFFT_A)
    lifter[:q] = 1.0
    lifter[-(q - 1):] = 1.0
    smooth = np.exp(np.fft.rfft(cep * lifter).real)
    r = np.fft.irfft(smooth, NFFT_A)[: order + 1]
    if r[0] < 1e-12:
        return None
    r = r.copy()
    r[0] *= 1.0001
    try:
        a = solve_toeplitz(r[:order], r[1: order + 1])
    except Exception:
        return None
    return np.concatenate(([1.0], -a))


def _poly_formants(poly: np.ndarray, fs: int):
    """Formant candidates (Hz) from the roots of an LPC polynomial."""
    roots = np.roots(poly)
    roots = roots[np.imag(roots) > 0.01]
    freqs = np.arctan2(np.imag(roots), np.real(roots)) * fs / (2 * np.pi)
    bws = -np.log(np.abs(roots)) * fs / np.pi
    return sorted(f for f, b in zip(freqs, bws) if 150 < f < fs / 2 - 150 and b < 600)


def _assign_formants(cands: Sequence[float]):
    """Pick F1-F3 (+ optional F4) from candidates using typical speech ranges."""
    f1 = next((f for f in cands if 200 <= f <= 1100), None)
    if f1 is None:
        return None
    f2 = next((f for f in cands if f > f1 + 250 and 700 <= f <= 3000), None)
    if f2 is None:
        return None
    f3 = next((f for f in cands if f > f2 + 250 and 1800 <= f <= 3900), None)
    if f3 is None:
        return None
    f4 = next((f for f in cands if f > f3 + 300 and 2800 <= f <= 4800), None)
    return np.array([f1, f2, f3, np.nan if f4 is None else f4])


def _noise_power_spectrum(xp: np.ndarray, idx: np.ndarray, rms: np.ndarray,
                          min_gap_db: float = 6.0) -> Optional[np.ndarray]:
    """Mean periodogram of the quietest ~10 % of frames, or ``None`` if there is no real pause.

    It is the noise reference for the formant-band SNR (``FrameFeatures.band_snr_db``).
    (Subtracting it from the spectrum before the LPC fit was tried and gave no measurable
    benefit, so it was not kept: noise that is above the F3/F4 peaks cannot be restored.)
    """
    quiet = np.argsort(rms)[: max(3, len(rms) // 10)]
    if 20 * np.log10((np.percentile(rms, 95) + 1e-12) / (np.mean(rms[quiet]) + 1e-12)) < min_gap_db:
        return None
    win = np.hanning(FRAME)
    return np.mean([np.abs(np.fft.rfft(xp[idx[i]] * win, NFFT_A)) ** 2 for i in quiet], axis=0)


def extract_features(x: np.ndarray, fs: int = TS_ANALYSIS) -> FrameFeatures:
    """Frame-wise F0 (YIN), formants (smoothed-envelope LPC) and H1-H2.

    Also measures the speech-to-noise ratio in the F3 and F4 bands (``band_snr_db``) from
    the quietest frames, so the classifier can tell when noise masks a formant.
    """
    empty = FrameFeatures(np.array([]), np.empty((0, 4)), np.array([]), None, None, np.array([]),
                          np.zeros(0, bool))
    x = np.asarray(x, dtype=np.float64)
    n_fr = (len(x) - FRAME) // HOP_A + 1
    if n_fr < 16:
        return empty
    xp = signal.lfilter([1.0, -0.97], [1.0], x)
    idx = np.arange(FRAME)[None, :] + HOP_A * np.arange(n_fr)[:, None]
    frames = x[idx]
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    thr = max(0.12 * np.percentile(rms, 95), 1e-6)
    noise_pow = _noise_power_spectrum(xp, idx, rms)

    bands = [tuple(int(f / fs * NFFT_A) for f in b) for b in (F3_BAND_HZ, F4_BAND_HZ)]
    win_a = np.hanning(FRAME)
    band_pw = []                                # (F3-band, F4-band) power of every voiced frame
    recs = []                                   # (f0, formants|None, h1h2|None, poly|None, frame idx, cpp|None)
    for i in range(n_fr):
        if rms[i] < thr:
            continue
        fr = frames[i] - frames[i].mean()
        f0 = _yin(fr, fs)
        if f0 is None:
            continue
        if noise_pow is not None:
            pw_i = np.abs(np.fft.rfft(xp[idx[i]] * win_a, NFFT_A)) ** 2
            band_pw.append([np.mean(pw_i[a:b]) for a, b in bands])
        poly = _envelope_poly(xp[idx[i]], fs, f0)
        trio = _assign_formants(_poly_formants(poly, fs)) if poly is not None else None
        recs.append((f0, trio, _h1h2(frames[i], f0, fs), poly if trio is not None else None, i,
                     _cpp(fr, fs, f0)))
    if not recs:
        return empty

    med = float(np.median([r[0] for r in recs]))           # drop octave jumps / outliers
    recs = [r for r in recs if abs(np.log2(r[0] / med)) < 0.5]
    f0s = np.array([r[0] for r in recs])
    with_f = [r for r in recs if r[1] is not None]
    F = np.array([r[1] for r in with_f]).reshape(-1, 4)
    pos = {r[4]: j for j, r in enumerate(with_f)}
    stable = np.zeros(len(with_f), bool)
    for j, r in enumerate(with_f):               # steady nucleus: F2 and F3 barely move vs. adjacent frames
        nb = [pos[k] for k in (r[4] - 1, r[4] + 1) if k in pos]
        if nb and all(abs(F[j, c] - F[m, c]) / F[j, c] < STABLE_TOL for m in nb for c in (1, 2)):
            stable[j] = True
    H = np.array([r[2] for r in recs if r[2] is not None])
    C = np.array([r[5] for r in recs if r[5] is not None])
    polys = [r[3] for r in recs if r[3] is not None]
    band_snr = None
    if noise_pow is not None and band_pw:
        med = np.median(np.array(band_pw), axis=0)
        band_snr = tuple(float(10 * np.log10(max(m, 1e-20) / (np.mean(noise_pow[a:b]) + 1e-20)))
                         for m, (a, b) in zip(med, bands))
    return FrameFeatures(f0s, F, H, polys[-1] if polys else None, band_snr, C, stable)


def vocal_tract_ratio(formants) -> Optional[float]:
    """Vocal-tract index: measured F3/F4 over the male reference (~1.00 male, ~1.15 female).

    F1/F2 are ignored on purpose: they depend on the vowel far more than on the
    speaker. F4 is almost vowel-independent and tracks tract length best; F3 is
    the fallback. Needs at least F3.
    """
    if formants is None:
        return None
    F = np.array([np.nan if v is None else v for v in formants], dtype=float)
    if len(F) < 3 or not np.isfinite(F[2]):
        return None
    r3 = F[2] / FORMANT_REF_MALE[2]
    if len(F) >= 4 and np.isfinite(F[3]):
        return float(VT_WEIGHT_F3 * r3 + VT_WEIGHT_F4 * F[3] / FORMANT_REF_MALE[3])
    return float(r3)


def _join(a: str, b: str) -> str:
    return f"{a}; {b}" if a else b


def classify_voice(f0: float, formants=None, h1h2: Optional[float] = None,
                   frames: int = 0, f0_range=None,
                   band_snr_db: Optional[tuple] = None) -> VoiceResult:
    """Male / female decision, robust to falsetto.

    * Vocal-tract ratio (anatomy)  : primary cue when formants are tracked.
    * F0 (behaviour)               : secondary cue; its weight collapses when it
                                     contradicts a clear vocal-tract result.
    * H1-H2                        : supporting evidence for falsetto / breathy.
    * band_snr_db = (F3, F4 SNR)   : graceful degradation when noise masks a formant band
                                     (< ``BAND_SNR_MIN_DB``): F4 masked -> decide from F3
                                     only; F3 masked -> discard the tract, pitch-only.
    Pitch alone can never yield FEMALE (male falsetto overlaps the female range), so a
    pitch-only decision is either MALE (low F0) or UNCERTAIN.
    Reference: adult speech F0 male ~85-155 Hz, female ~165-255 Hz.
    """
    s_f0 = float(np.clip(12 * np.log2(max(f0, 1.0) / F0_REF_HZ) / 3.0, -3, 3))  # + = female
    note, phonation, conflict = "", "Modal", False
    masked = f4_masked = False
    if band_snr_db is not None:
        s3, s4 = band_snr_db
        masked = s3 < BAND_SNR_MIN_DB
        f4_masked = (not masked) and s4 < BAND_SNR_MIN_DB
        if f4_masked and formants is not None and len(formants) >= 4:
            formants = [*list(formants)[:3], None]          # F4 is noise: fall back to F3 only
            note = (f"F4 masked by noise (SNR {s4:.0f} dB < {BAND_SNR_MIN_DB:.0f} dB): "
                    "vocal-tract index from F3 only")
    ratio = None if masked else vocal_tract_ratio(formants)

    if ratio is not None:
        has_f4 = len(formants) >= 4 and formants[3] is not None and np.isfinite(formants[3])
        scale = VTL_SCALE_F4 if has_f4 else VTL_SCALE_F3
        s_vt = float(np.clip((ratio - VTL_RATIO_MID) / scale, -3, 3))
        # F3-only evidence is weaker (and its slope softer), so a smaller tract signal already
        # counts as a conflict with a contradicting F0 -> F0 weight collapses.
        conflict = abs(s_vt) > (0.7 if has_f4 else 0.3) and abs(s_f0) > 0.7 and s_vt * s_f0 < 0
        w_vt, w_f0 = (0.85, 0.15) if conflict else (0.65, 0.35)
        score = w_vt * s_vt + w_f0 * s_f0
        thr = 0.25
        conf = 50.0 + 50.0 * np.tanh(abs(score))
        dfm = formant_dispersion(formants)
        vtl = SPEED_OF_SOUND_CM_S / (2.0 * dfm) if dfm else VTL_REF_MALE_CM / ratio
        if s_vt < -0.5 and f0 > FALSETTO_F0_MIN:
            phonation = "Falsetto"
            note = _join(note, "Long (male) vocal tract with high pitch -> falsetto register")
            if h1h2 is not None and h1h2 > 8:
                conf += 4.0                          # steep tilt confirms falsetto
        elif s_vt > 0.5 and f0 < 140:
            note = _join(note, "Short (female) vocal tract with low pitch")
        if conflict:
            conf = min(conf, 92.0)
    else:
        score = 0.6 * s_f0
        thr = 0.45
        conf = min(70.0, 50.0 + 50.0 * np.tanh(abs(score)))
        vtl = None
        dfm = None
        note = ("Pitch-only estimate (formants not tracked) - falsetto cannot be excluded"
                if not masked else
                f"Noise masks F3 (SNR {band_snr_db[0]:.0f} dB < {BAND_SNR_MIN_DB:.0f} dB): "
                "vocal-tract estimate discarded, pitch-only result")

    if phonation == "Modal" and h1h2 is not None and h1h2 > 12 and f0 > 160:
        phonation = "Breathy"

    if ratio is None:                                # pitch alone never asserts FEMALE
        label = "MALE" if score < -thr else "UNCERTAIN"
    else:
        label = "FEMALE" if score > thr else "MALE" if score < -thr else "UNCERTAIN"
    rng = tuple(f0_range) if f0_range is not None else (f0, f0)
    return VoiceResult(label=label, confidence=float(min(conf, 99.0)), score=float(score),
                       f0=float(f0), f0_range=(float(rng[0]), float(rng[1])),
                       formants=[None if (v is None or not np.isfinite(v)) else float(v)
                                 for v in (list(formants) if formants is not None else [None] * 4)],
                       vtl_cm=None if vtl is None else float(vtl),
                       vt_ratio=ratio, phonation=phonation, delta_f_hz=dfm,
                       h1h2=None if h1h2 is None else float(h1h2), note=note, frames=frames,
                       band_snr_db=None if band_snr_db is None else tuple(float(v) for v in band_snr_db))


def _median_formants(F: np.ndarray, min_frames: int):
    if len(F) < min_frames:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(F, axis=0)


def analyze_voice(y: np.ndarray, sr: int, min_voiced: int = 12, classify: bool = True,
                  stable_only: bool = False, max_seconds: float = 120.0) -> Optional[VoiceResult]:
    """Offline analysis of a whole recording. Returns a :class:`VoiceResult` or ``None``.

    classify    : ``False`` keeps all measures but replaces the male/female label by
                  ``"NOT CLASSIFIED"`` (confidence 0).
    max_seconds : analysis cost grows linearly with duration (pure-Python frame loop), so a recording longer
                  than this is analysed from evenly spaced 10 s excerpts totalling ``max_seconds``. The
                  statistics are medians, so a 2-minute sample of a 30-minute talk is representative;
                  ``VoiceResult.frames`` counts the frames actually analysed.
    stable_only : (experimental, off by default) take the formant medians over steady vowel
                  nuclei when at least 8 exist. On the synthetic benchmark it did not help (4 %
                  more abstentions on clean input), and there is no real speech here to justify it.
                  ``VoiceResult.stable_frames`` reports how many such frames exist either way.
    """
    y = np.asarray(y)
    if max_seconds and len(y) > max_seconds * sr:
        seg = int(10 * sr)
        starts = np.linspace(0, len(y) - seg, max(int(max_seconds // 10), 1)).astype(np.int64)
        y = np.concatenate([y[s:s + seg] for s in starts])
    x = signal.resample_poly(y, TS_ANALYSIS, sr) if sr != TS_ANALYSIS else y
    ft = extract_features(x)
    if ft.n_voiced < min_voiced:
        return None
    f0 = float(np.median(ft.f0))
    Fall = ft.formants
    n_stable = int(ft.stable.sum()) if ft.stable is not None and len(ft.stable) == len(Fall) else 0
    use = Fall[ft.stable] if stable_only and n_stable >= 8 else Fall
    F = _median_formants(use, 8)
    h = float(np.median(ft.h1h2)) if len(ft.h1h2) >= 5 else None
    p5, p95 = np.percentile(ft.f0, [5, 95])
    res = classify_voice(f0, F, h, frames=ft.n_voiced, f0_range=(p5, p95), band_snr_db=ft.band_snr_db)
    res.cpp_db = float(np.median(ft.cpp)) if ft.cpp is not None and len(ft.cpp) >= 5 else None
    res.stable_frames = n_stable
    if not classify:
        res.label, res.confidence, res.score, res.classified = "NOT CLASSIFIED", 0.0, 0.0, False
        res.note = _join(res.note, "label switched off; use the continuous measures")
    return res


def pick_best(raw: Optional[VoiceResult], denoised: Optional[VoiceResult]) -> Optional[VoiceResult]:
    """Raw-first rule: use the analysis of the *original* signal unless it is inconclusive.

    Denoising shifts F3/F4 a little, so on clean-enough recordings the raw analysis is the more
    reliable one; when the raw analysis abstains (``None`` / ``UNCERTAIN``) because noise masks
    the formants, the denoised signal is the only way to get an answer. (Measured in
    ``benchmarks/voice_under_noise.py``.)
    """
    if raw is not None and raw.label != "UNCERTAIN":
        return raw
    if denoised is not None:
        denoised.note = _join(denoised.note, "analysed after denoising (the original signal was inconclusive)")
        return denoised
    return raw


def analyze_voice_best(raw: np.ndarray, denoised: np.ndarray, sr: int, **kw) -> Optional[VoiceResult]:
    """:func:`analyze_voice` with the raw-first / denoised-fallback rule of :func:`pick_best`."""
    r = analyze_voice(raw, sr, **kw)
    if r is not None and r.label != "UNCERTAIN":
        return r
    return pick_best(r, analyze_voice(denoised, sr, **kw))
