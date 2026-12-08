"""Voice analyser: classification, falsetto, noise reliability gate (synthetic signals)."""
import numpy as np
from scipy import signal

from voiceclean import analyze_voice, classify_voice
from voiceclean.live import LiveAnalyzer
from voiceclean.synth import synth_voice
from voiceclean.voice import TS_ANALYSIS, VTL_RATIO_MID, extract_features

SR = 16000


def _label(f0, sex, falsetto):
    return analyze_voice(synth_voice(f0, sex, falsetto, sr=SR), SR)


def _with_noise(x, snr_db, seed=0):
    rng = np.random.default_rng(seed)
    gap = np.zeros(int(0.9 * SR), dtype=np.float32)
    x = np.concatenate([gap, x, gap])
    n = rng.standard_normal(len(x))
    n *= np.sqrt(np.mean(x ** 2) / 10 ** (snr_db / 10)) / np.std(n)
    return (x + n).astype(np.float32)


def test_yin_tracks_pitch_across_modal_and_falsetto_range():
    for f0 in (90, 120, 200, 300, 450, 600):
        x = synth_voice(f0, "M", f0 > 250, sr=TS_ANALYSIS)        # features are extracted at TS_ANALYSIS
        ft = extract_features(x)
        assert ft.n_voiced > 20
        assert abs(np.median(ft.f0) - f0) / f0 < 0.03, f0


def test_male_modal_is_male():
    for f0 in (100, 130, 160):
        v = _label(f0, "M", False)
        assert v is not None and v.label == "MALE" and not v.falsetto


def test_male_falsetto_is_still_male():
    """Regression: high F0 + long vocal tract must NOT be classified as female."""
    for f0 in (280, 360, 460):
        v = _label(f0, "M", True)
        assert v is not None
        assert v.label == "MALE", f"F0={f0}: got {v.label}"
        assert v.falsetto


def test_female_modal_is_female():
    for f0 in (170, 210, 260):
        v = _label(f0, "F", False)
        assert v is not None and v.label == "FEMALE"


def test_vocal_tract_ratio_orders_speakers():
    male, female = _label(120, "M", False), _label(210, "F", False)
    assert male.vt_ratio < VTL_RATIO_MID < female.vt_ratio
    assert male.vtl_cm > female.vtl_cm


def test_pitch_only_is_flagged_capped_and_never_female():
    """Pitch alone cannot separate male falsetto from female speech -> never asserts FEMALE."""
    for f0 in (180.0, 300.0, 460.0):
        v = classify_voice(f0, None)
        assert v.confidence <= 70.0 and "Pitch-only" in v.note
        assert v.label == "UNCERTAIN", f0
    assert classify_voice(100.0, None).label == "MALE"


def test_masked_formants_are_discarded_not_trusted():
    """Regression: noise that buries F3/F4 used to yield confident wrong answers."""
    v = classify_voice(210.0, [600.0, 1300.0, 2800.0, 4000.0], band_snr_db=(2.0, 1.0))
    assert v.vt_ratio is None and v.label == "UNCERTAIN" and "masks F3" in v.note
    v = classify_voice(460.0, [520.0, 1100.0, 2510.0, 4200.0], band_snr_db=(8.0, 0.0))
    assert "F4 masked" in v.note and v.label != "FEMALE"     # F3-only + conflicting F0 -> abstain


def test_noisy_audio_never_gives_confident_wrong_label():
    wrong = 0
    for sex, fal, f0, truth in [("M", False, 130, "MALE"), ("M", True, 360, "MALE"),
                                ("F", False, 210, "FEMALE"), ("F", False, 260, "FEMALE")]:
        for snr in (30, 20, 10):
            v = analyze_voice(_with_noise(synth_voice(f0, sex, fal, sr=SR), snr), SR)
            if v is not None and v.label not in (truth, "UNCERTAIN"):
                wrong += 1
    assert wrong == 0


def test_f0_stays_accurate_in_noise():
    v = analyze_voice(_with_noise(synth_voice(210, "F", False, sr=SR), 10), SR)
    assert v is not None and abs(v.f0 - 210) / 210 < 0.03


def test_band_snr_is_reported_and_high_without_noise():
    v = _label(120, "M", False)
    assert v.band_snr_db is not None and min(v.band_snr_db) > 30
    assert "band_snr_db" in v.to_dict()


def test_analyze_returns_none_for_silence_and_short_input():
    assert analyze_voice(np.zeros(SR, dtype=np.float32), SR) is None
    assert analyze_voice(np.zeros(100, dtype=np.float32), SR) is None


def test_live_analyzer_detects_male_falsetto_stream():
    x = synth_voice(340, "M", True, sr=SR)
    an = LiveAnalyzer(SR)
    res = None
    for k in range(0, len(x) - 1024, 1024):       # emulate the audio callback
        an.push(x[k:k + 1024])
        if (k // 1024) % 2 == 0:                  # ~GUI refresh cadence
            res = an.update()
    assert res is not None and res["voice"] is not None
    assert res["voice"].label == "MALE" and res["voice"].falsetto
    assert TS_ANALYSIS == 10_000
