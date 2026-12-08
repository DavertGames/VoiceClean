"""Alpha 1.0 denoise engine: causal tracker, streaming parity, multichannel, transparency."""
import numpy as np
import pytest

from voiceclean import StreamingDenoiser, denoise
from voiceclean.denoise import apply_mask
from voiceclean.denoise_legacy import denoise as legacy_denoise
from voiceclean.metrics import si_sdr
from voiceclean.noise import NoiseTracker
from voiceclean.selftest import _scenario


def _mix(sr=16000, snr=5.0):
    clean, noise = _scenario(sr, snr)
    return clean, (clean + noise).astype(np.float32)


def test_streaming_matches_offline_for_any_block_size():
    clean, noisy = _mix()
    xd = (noisy.astype(np.float64) - noisy.mean()).astype(np.float32)
    ref, _ = denoise(xd, 16000, 1.0, "omlsa", warm_start=False, zero_phase=False)
    for blk in (64, 480, 777, 4096):
        sd = StreamingDenoiser(16000)
        out = np.concatenate([sd.process(xd[i:i + blk]) for i in range(0, len(xd), blk)] + [sd.flush()])
        assert len(out) == len(xd), blk
        assert np.max(np.abs(out - ref)) < 1e-6, blk


def test_streaming_validates_input_and_reports_latency():
    sd = StreamingDenoiser(48000, channels=2)
    assert sd.latency_samples == 2048 and 0.03 < sd.latency_samples / 48000 < 0.05
    with pytest.raises(ValueError, match="channel"):
        sd.process(np.zeros(100))
    with pytest.raises(ValueError, match="NaN"):
        sd.process(np.full((100, 2), np.nan))
    with pytest.raises(ValueError, match="method"):
        StreamingDenoiser(16000, method="bogus")


def test_multichannel_gain_is_linked_and_preserves_the_stereo_image():
    clean, noisy = _mix()
    st = np.stack([noisy, 0.5 * noisy], axis=1)
    y, _ = denoise(st, 16000, 1.0, "omlsa")
    assert y.shape == st.shape
    ratio_in = np.std(st[:, 0]) / np.std(st[:, 1])
    ratio_out = np.std(y[:, 0]) / np.std(y[:, 1])
    assert abs(20 * np.log10(ratio_out / ratio_in)) < 0.05


def test_out_of_phase_pair_is_not_cancelled():
    """Averaging channels to mono would erase this signal; linked-gain processing must not."""
    clean, noisy = _mix()
    y, _ = denoise(np.stack([noisy, -noisy], axis=1), 16000, 1.0, "omlsa")
    assert np.std(y[:, 0]) > 0.3 * np.std(clean) and np.allclose(y[:, 0], -y[:, 1], atol=1e-5)


def test_new_engine_is_not_worse_than_the_frozen_v21_reference():
    clean, noisy = _mix()
    new, _ = denoise(noisy, 16000, 1.0, "omlsa")
    old, _ = legacy_denoise(noisy, 16000, 1.0, "lsa")
    g_new, g_old = si_sdr(new, clean) - si_sdr(noisy, clean), si_sdr(old, clean) - si_sdr(noisy, clean)
    assert g_new > 3.0 and g_new > g_old - 0.5


def test_clean_speech_passes_through_almost_unchanged():
    clean, _ = _mix()
    probe = (clean + 1e-4 * np.random.default_rng(0).standard_normal(len(clean))).astype(np.float32)
    y, info = denoise(probe, 16000, 1.0, "omlsa")
    assert si_sdr(y, clean) > 25.0
    assert abs(info["metrics"]["speech_level_change_db"]) < 0.5


def test_unity_mask_reconstructs_the_signal_and_masking_is_linear():
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal(9000), rng.standard_normal(9000)
    from voiceclean.denoise import _geometry
    n_bins, n_frames = 257, _geometry(9000, 512, 128)[1]
    unity = np.ones((n_bins, n_frames))
    assert np.max(np.abs(apply_mask(a, 16000, unity) - a)) < 1e-9          # COLA at 75 % overlap
    g = np.random.default_rng(2).uniform(0.1, 1, (n_bins, n_frames))
    assert np.allclose(apply_mask(a + b, 16000, g), apply_mask(a, 16000, g) + apply_mask(b, 16000, g))


def test_tracker_follows_stationary_noise_and_freezes_under_speech_onsets():
    rng = np.random.default_rng(0)
    n_bins, lam = 257, 1.0
    tr = NoiseTracker(n_bins, 16000, 128)
    noise = lambda: lam * rng.exponential(1.0, n_bins)                      # periodogram of Gaussian noise  # noqa: E731
    tr.init(noise())
    for _ in range(300):
        est, _ = tr.update(noise(), force_noise=False)
    assert abs(10 * np.log10(np.mean(est) / lam)) < 1.5
    for _ in range(12):                                                     # 0.1 s burst, +40 dB
        est, _ = tr.update(1e4 * noise(), force_noise=False)
    assert 10 * np.log10(np.mean(est) / lam) < 6.0                          # v2.1-style leak was ~+15 dB


def test_tracker_follows_a_noise_decrease_quickly():
    rng = np.random.default_rng(3)
    tr = NoiseTracker(129, 16000, 128)
    tr.init(10.0 * rng.exponential(1.0, 129))
    for _ in range(150):
        tr.update(10.0 * rng.exponential(1.0, 129))
    for _ in range(40):                                                     # 0.32 s after a -10 dB step
        est, _ = tr.update(1.0 * rng.exponential(1.0, 129))
    assert 10 * np.log10(np.mean(est)) < 3.0


def test_info_contains_full_gain_and_true_level_noise():
    clean, noisy = _mix()
    y, info = denoise(noisy, 16000, 1.0, "omlsa")
    assert info["gain"].shape[0] == 257 and info["gain"].max() <= 1.0 and info["gain"].min() > 0
    assert len(info["noise_raw"]) == len(noisy)
    from scipy import signal
    sos = signal.butter(4, 70.0, btype="highpass", fs=16000, output="sos")
    filtered = signal.sosfiltfilt(sos, noisy.astype(np.float64) - noisy.mean(),
                                  padlen=min(3 * (2 * sos.shape[0] + 1), len(noisy) - 1))
    assert np.allclose(info["noise_raw"] + y, filtered, atol=1e-4)               # kept + removed = (high-passed) input
