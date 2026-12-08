"""Voice-chain tools: hum removal, declick, de-esser."""
import numpy as np
import pytest
from scipy import signal

from voiceclean.dsp_tools import declick, deess, detect_hum, remove_hum
from voiceclean.metrics import si_sdr
from voiceclean.synth import synth_voice

SR = 16000


def _speech(n=6):
    return np.concatenate([synth_voice(130, "M", sr=SR, seed=i) for i in range(n)]).astype(np.float64)


def _hum(t, mains, amps=(0.05, 0.03, 0.04, 0.015)):
    return sum(a * np.sin(2 * np.pi * mains * k * t + k) for k, a in enumerate(amps, 1))


@pytest.mark.parametrize("mains", [50.0, 60.0, 60.15])
def test_hum_is_detected_and_removed_even_with_mains_drift(mains):
    sp = _speech()
    t = np.arange(len(sp)) / SR
    x = sp + _hum(t, mains) + 0.003 * np.random.default_rng(0).standard_normal(len(sp))
    y, info = remove_hum(x, SR)
    assert info["applied"] and info["mains"] == (50.0 if mains < 55 else 60.0)
    assert si_sdr(y, sp) > si_sdr(x, sp) + 6.0


def test_no_hum_means_no_notches_and_an_unchanged_signal():
    sp = _speech()
    x = sp + 0.003 * np.random.default_rng(0).standard_normal(len(sp))
    y, info = remove_hum(x, SR)
    assert not info["applied"] and np.array_equal(y, x)
    assert detect_hum(x, SR)[0] in (None, 50.0, 60.0)                        # detection is informational


def test_hum_removal_skips_too_short_input():
    y, info = remove_hum(np.zeros(1000), SR)
    assert not info["applied"] and len(y) == 1000


def test_declick_repairs_clicks_without_touching_clean_speech():
    sp = _speech()
    rng = np.random.default_rng(0)
    x = sp.copy()
    for p in rng.integers(2000, len(sp) - 2000, 25):
        x[p:p + rng.integers(1, 4)] += rng.choice([-1, 1]) * rng.uniform(0.3, 0.8)
    y, info = declick(x, SR)
    assert info["applied"] and info["n_clicks"] >= 22
    assert si_sdr(y, sp) > si_sdr(x, sp) + 8.0
    y0, info0 = declick(sp, SR)
    assert not info0["applied"] and np.array_equal(y0, sp)                  # no false positives on voiced speech


def test_declick_leaves_long_events_alone():
    sp = _speech(2)
    x = sp.copy()
    x[5000:5000 + int(0.02 * SR)] += 0.8                                     # 20 ms plateau is not a click
    y, info = declick(x, SR, max_gap_ms=3.0)
    assert np.allclose(y[5200:5000 + int(0.02 * SR) - 200], x[5200:5000 + int(0.02 * SR) - 200])


def test_deess_attenuates_only_the_sibilant_burst():
    rng = np.random.default_rng(0)
    sp = _speech(3)[: 2 * SR]
    burst = signal.sosfilt(signal.butter(4, [5500, 7500], "bandpass", fs=SR, output="sos"),
                           rng.standard_normal(int(0.25 * SR))) * 0.4
    v = sp.copy()
    s0 = SR
    v[s0:s0 + len(burst)] += burst
    y, info = deess(v, SR)
    hp = signal.butter(4, 4500, "highpass", fs=SR, output="sos")
    seg = slice(s0, s0 + len(burst))
    e = lambda a: np.sqrt(np.mean(signal.sosfilt(hp, a)[seg] ** 2))        # noqa: E731
    assert info["applied"] and 20 * np.log10(e(v) / e(y)) > 3.0
    assert np.max(np.abs(y[: SR // 2] - v[: SR // 2])) < 1e-6               # vowels before the burst: untouched
    y2, info2 = deess(sp, SR)
    assert not info2["applied"] and np.allclose(y2, sp, atol=1e-9)          # g = 1  =>  identity


def test_deess_is_a_noop_when_the_sample_rate_is_too_low():
    y, info = deess(_speech(1), 8000)
    assert not info["applied"] and "reason" in info


def test_tools_reject_invalid_input():
    for fn in (remove_hum, declick, deess):
        with pytest.raises(ValueError):
            fn(np.zeros(0), SR)
        with pytest.raises(ValueError):
            fn(np.full(SR, np.nan), SR)
        with pytest.raises(ValueError):
            fn(np.zeros((10, 2)), SR)
