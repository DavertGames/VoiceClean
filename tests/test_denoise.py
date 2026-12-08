"""Denoiser: quality, sample-rate independence, level handling, edge cases."""
import numpy as np
import pytest

from voiceclean import denoise, stft_params
from voiceclean.metrics import si_sdr
from voiceclean.selftest import _scenario


def _mix(sr, snr_db=5.0):
    clean, noise = _scenario(sr, snr_db)
    return clean, (clean + noise).astype(np.float32)


def test_improves_si_sdr_for_both_methods():
    clean, noisy = _mix(16000)
    for method in ("wiener", "lsa"):
        y, info = denoise(noisy, 16000, 1.0, method)
        assert y.shape == noisy.shape and y.dtype == np.float32 and np.all(np.isfinite(y))
        assert si_sdr(y, clean) - si_sdr(noisy, clean) > 3.0, method
        assert info["metrics"]["noise_floor_reduction_db"] > 3.0


def test_sample_rate_independent():
    """Regression: a fixed 2048-sample FFT made the denoiser *worse than nothing* at 8 kHz."""
    for sr in (8000, 16000, 44100):
        clean, noisy = _mix(sr)
        y, info = denoise(noisy, sr, 1.0, "lsa")
        assert si_sdr(y, clean) - si_sdr(noisy, clean) > 2.0, sr
        assert 0.02 < info["metrics"]["n_fft"] / sr < 0.05      # ~32 ms window at every rate


def test_stft_params_keeps_44k_behaviour_and_scales_down():
    assert stft_params(44100) == (2048, 512)
    assert stft_params(48000) == (2048, 512)
    assert stft_params(16000) == (512, 128)
    assert stft_params(8000) == (256, 64)


def _speech_gain_db(y, clean, mask):
    return 20 * np.log10(np.dot(y[mask], clean[mask]) / np.dot(clean[mask], clean[mask]))


def test_output_level_does_not_depend_on_noise_peaks():
    """Regression: v2.0 rescaled the output peak to the input peak, so one click in the
    noise changed the speech level (-3 dB in this scenario). The default must not."""
    clean, noisy = _mix(16000, snr_db=5.0)
    clicked = noisy.copy()
    clicked[5000] = 0.95                                        # a click in the pause before speech
    mask = np.ones(len(clean), bool)
    mask[4900:5100] = False
    shift = {}
    for mode in ("none", "peak"):
        g = [_speech_gain_db(denoise(sig, 16000, 1.0, "lsa", level_match=mode)[0], clean, mask)
             for sig in (noisy, clicked)]
        shift[mode] = abs(g[1] - g[0])
    assert shift["none"] < 0.3 and shift["peak"] > 1.5


def test_never_clips():
    rng = np.random.default_rng(0)
    x = np.clip(rng.standard_normal(32000) * 2, -1, 1).astype(np.float32)
    y, _ = denoise(x, 16000, 2.0, "lsa")
    assert np.max(np.abs(y)) <= 0.99 + 1e-6


def test_short_and_silent_inputs_keep_their_length():
    rng = np.random.default_rng(0)
    for n in (1, 5, 800, 4800):
        y, _ = denoise((rng.standard_normal(n) * 0.1).astype(np.float32), 16000, 1.0, "lsa")
        assert y.shape == (n,) and np.all(np.isfinite(y))
    y, _ = denoise(np.zeros(16000, dtype=np.float32), 16000)
    assert not np.any(y)


def test_rejects_bad_input():
    with pytest.raises(ValueError, match="empty"):
        denoise(np.zeros(0), 16000)
    with pytest.raises(ValueError, match="mono"):
        denoise(np.zeros((10, 2, 2)), 16000)             # 3-D is invalid; (n, channels) is accepted
    with pytest.raises(ValueError, match="NaN"):
        denoise(np.full(100, np.nan), 16000)
    with pytest.raises(ValueError, match="method"):
        denoise(np.zeros(16000), 16000, 1.0, "bogus")
    with pytest.raises(ValueError, match="level_match"):
        denoise(np.zeros(16000), 16000, 1.0, "lsa", level_match="loud")


def test_noise_only_output_is_complementary():
    clean, noisy = _mix(16000)
    _, info = denoise(noisy, 16000, 1.0, "wiener")
    assert info["noise"].shape == noisy.shape and np.max(np.abs(info["noise"])) <= 0.81


def test_deterministic():
    _, noisy = _mix(16000)
    a, _ = denoise(noisy, 16000, 1.0, "lsa")
    b, _ = denoise(noisy, 16000, 1.0, "lsa")
    assert np.array_equal(a, b)


def test_no_start_up_artifact_in_the_first_pause():
    """Regression: the recursive smoother started from zero, so the noise estimate was ~7x too low
    for the first 0.75 s and that pause kept ~15 dB more residual noise than later pauses."""
    sr = 16000
    clean, noisy = _mix(sr, 5.0)
    y, _ = denoise(noisy, sr, 1.0, "lsa")
    level = lambda a, b: 10 * np.log10(np.mean(y[int(a * sr):int(b * sr)] ** 2) + 1e-20)
    first, later = level(0.1, 0.7), level(3.7, 4.4)             # both are noise-only pauses
    assert abs(first - later) < 4.0, (first, later)
