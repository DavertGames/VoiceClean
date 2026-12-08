"""Loudness (BS.1770), matching, normalisation and the look-ahead limiter."""
import numpy as np
import pytest

from voiceclean.loudness import (integrated_lufs, k_weighting_ba, limit_peak, match_loudness,
                                 normalize_loudness, true_peak_db)


def _sine(sr, db=0.0, f=997.0, secs=5.0):
    t = np.arange(int(sr * secs)) / sr
    return 10 ** (db / 20) * np.sin(2 * np.pi * f * t)


def test_k_weighting_reproduces_the_normative_48k_coefficients():
    (b1, a1), (b2, a2) = k_weighting_ba(48000)
    assert np.allclose(b1, [1.53512485958697, -2.69169618940638, 1.19839281085285], atol=1e-12)
    assert np.allclose(a1, [1.0, -1.69065929318241, 0.73248077421585], atol=1e-12)
    assert np.allclose(b2, [1.0, -2.0, 1.0]) and np.allclose(a2, [1.0, -1.99004745483398, 0.99007225036621])


@pytest.mark.parametrize("sr", [48000, 44100, 16000])
def test_full_scale_997hz_sine_reads_minus_3_lufs(sr):
    assert abs(integrated_lufs(_sine(sr), sr) - (-3.01)) < 0.1


def test_loudness_scales_with_level_and_ignores_digital_silence_by_gating():
    sr = 48000
    x = _sine(sr, -23.0)
    assert abs(integrated_lufs(x, sr) - (-26.01)) < 0.1
    short = np.concatenate([x, np.zeros(sr * 2), x])
    long_ = np.concatenate([x, np.zeros(sr * 30), x])
    # gating: the amount of digital silence is irrelevant (only the two edge blocks matter, < 0.2 LU)
    assert abs(integrated_lufs(short, sr) - integrated_lufs(long_, sr)) < 0.01
    assert abs(integrated_lufs(long_, sr) - integrated_lufs(x, sr)) < 0.2


def test_channels_add_in_power_and_short_or_silent_input_is_minus_inf():
    sr = 48000
    mono = _sine(sr, -20.0)
    assert abs(integrated_lufs(np.stack([mono, mono], axis=1), sr) - integrated_lufs(mono, sr) - 3.01) < 0.05
    assert integrated_lufs(np.zeros(sr * 2), sr) == float("-inf")
    assert integrated_lufs(mono[: sr // 10], sr) == float("-inf")


def test_match_loudness_makes_two_signals_equally_loud():
    sr = 48000
    rng = np.random.default_rng(0)
    a, b = 0.2 * rng.standard_normal(sr * 4), 0.02 * rng.standard_normal(sr * 4)
    g = match_loudness(a, b, sr)
    assert abs(integrated_lufs(b * g, sr) - integrated_lufs(a, sr)) < 0.05
    assert match_loudness(a, np.zeros(100), sr) == 1.0                      # silent input: no gain blow-up


def test_limiter_never_exceeds_the_ceiling_and_leaves_quiet_signals_alone():
    sr = 48000
    rng = np.random.default_rng(1)
    x = 0.3 * rng.standard_normal(sr * 3)
    x[50000], x[90000:90010] = 2.5, -3.0
    y = limit_peak(x, sr, -1.0)
    assert np.max(np.abs(y)) <= 10 ** (-1 / 20) + 1e-6
    quiet = 0.1 * rng.standard_normal(sr)
    assert np.allclose(limit_peak(quiet, sr, -1.0), quiet, atol=1e-7)
    st = limit_peak(np.stack([x, 0.5 * x], axis=1), sr, -1.0)               # gain linked across channels
    assert st.shape == (len(x), 2) and np.max(np.abs(st)) <= 10 ** (-1 / 20) + 1e-6


def test_true_peak_is_at_least_the_sample_peak():
    sr = 48000
    t = np.arange(sr) / sr
    x = 0.9 * np.sin(2 * np.pi * 11025 * t + 0.4)        # inter-sample peaks
    assert true_peak_db(x) >= 20 * np.log10(np.max(np.abs(x))) - 1e-6


def test_normalize_hits_the_target_unless_the_ceiling_intervenes():
    sr = 48000
    rng = np.random.default_rng(2)
    x = 0.05 * rng.standard_normal(sr * 5)
    y, info = normalize_loudness(x, sr, -16.0, -1.0)
    assert abs(info["after_lufs"] - (-16.0)) < 0.1 and not info["limited"]
    hot = np.concatenate([0.05 * rng.standard_normal(sr * 5), [3.0]])
    y2, info2 = normalize_loudness(hot, sr, -10.0, -1.0)
    assert info2["limited"] and np.max(np.abs(y2)) <= 10 ** (-1 / 20) + 1e-6
    y3, info3 = normalize_loudness(np.zeros(sr), sr, -16.0)
    assert info3["gain_db"] == 0.0 and not np.any(y3)


def test_bad_shapes_are_rejected():
    with pytest.raises(ValueError):
        integrated_lufs(np.zeros((0, 2)), 48000)
