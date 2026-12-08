"""Long recordings (30+ minutes): bounded-memory processing, light plotting, bounded analysis time."""
import importlib
import tracemalloc

import numpy as np
import pytest
from scipy import signal

from voiceclean import StreamingDenoiser, analyze_voice, denoise
from voiceclean import metrics as M
from voiceclean.audio import frame_levels_db, spectrogram_db, waveform_envelope
from voiceclean.selftest import _scenario
from voiceclean.synth import synth_voice

DEN = importlib.import_module("voiceclean.denoise")          # the module (the package attribute is the function)
SR = 16000


def _sig(snr=5.0):
    clean, noise = _scenario(SR, snr)
    return clean, (clean + noise).astype(np.float32)


def test_short_input_stays_on_the_offline_path_by_default():
    _, x = _sig()
    assert denoise(x, SR)[1]["metrics"]["mode"] == "offline"


def test_long_input_switches_to_chunks_and_returns_a_consistent_result(monkeypatch):
    clean, x = _sig()
    monkeypatch.setattr(DEN, "LONG_AUDIO_S", 3.0)
    monkeypatch.setattr(DEN, "CHUNK_S", 2.0)
    y, info = denoise(x, SR, 1.0, "omlsa")
    assert info["metrics"]["mode"] == "chunked" and len(y) == len(x) and y.dtype == np.float32
    assert info["gain"] is None and info["mask"] is None and info["spp"] is None
    assert info["noise_pw"].shape == info["mean_pw"].shape == info["freqs"].shape == (257,)
    assert info["noise_raw"] is None and info["noise_gain"] > 0
    assert np.allclose(info["noise"] / info["noise_gain"], x - y, atol=1e-4)     # removed signal, true level
    assert abs(float(np.max(np.abs(info["noise"]))) - 0.8) < 1e-3


def test_chunked_quality_matches_the_offline_path():
    from voiceclean.metrics import si_sdr
    clean, x = _sig()
    off, io = denoise(x, SR, 1.0, "omlsa", chunked=False)
    chk, ic = denoise(x, SR, 1.0, "omlsa", chunked=True)
    g_off, g_chk = si_sdr(off, clean) - si_sdr(x, clean), si_sdr(chk, clean) - si_sdr(x, clean)
    assert g_off > 3.0 and abs(g_off - g_chk) < 0.5
    assert abs(io["metrics"]["noise_attenuation_db"] - ic["metrics"]["noise_attenuation_db"]) < 2.0
    assert abs(io["metrics"]["speech_level_change_db"] - ic["metrics"]["speech_level_change_db"]) < 1.0


def test_chunk_size_does_not_change_the_output(monkeypatch):
    _, x = _sig()
    outs = []
    for chunk in (1.0, 3.7):
        monkeypatch.setattr(DEN, "CHUNK_S", chunk)
        outs.append(denoise(x, SR, 1.0, "omlsa", chunked=True)[0])
    assert np.max(np.abs(outs[0] - outs[1])) < 1e-6


def test_chunked_handles_tiny_stereo_peak_matching_and_bad_input():
    _, x = _sig()
    y, _ = denoise(x[:100], SR, chunked=True)                               # shorter than one analysis window
    assert len(y) == 100 and np.all(np.isfinite(y))
    st = np.stack([x, 0.5 * x], axis=1)
    ys, _ = denoise(st, SR, chunked=True)
    assert ys.shape == st.shape and abs(20 * np.log10(np.std(ys[:, 0]) / np.std(ys[:, 1])) - 6.02) < 0.05
    yp, _ = denoise(x, SR, level_match="peak", chunked=True)
    assert abs(np.max(np.abs(yp)) - min(np.max(np.abs(x)), 0.99)) < 1e-3
    bad = x.copy()
    bad[10] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        denoise(bad, SR, chunked=True)


def test_chunked_peak_memory_is_a_fraction_of_the_offline_path():
    _, x = _sig()
    x = np.tile(x, 8)                                                       # about a minute
    peaks = {}
    for mode in (False, True):
        tracemalloc.start()
        denoise(x, SR, chunked=mode)
        peaks[mode] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    assert peaks[True] < 0.35 * peaks[False]


def test_prime_initialises_the_noise_estimate_and_mean_power_accumulates():
    rng = np.random.default_rng(0)
    sigma = 0.01
    noise = (sigma * rng.standard_normal(SR * 2)).astype(np.float32)
    sd = StreamingDenoiser(SR)
    assert sd.prime(noise[:100]) is False                                   # too short: no-op, no crash
    assert sd.prime(noise[:SR]) is True
    expected = sigma ** 2 * float(np.sum(signal.get_window("hann", 512) ** 2))   # E|X|^2 of a windowed frame
    got = float(np.mean(sd.engine.tracker.lam[10:-10]))
    assert abs(10 * np.log10(got / expected)) < 1.5
    assert float(np.sum(sd.mean_power)) == 0.0
    sd.process(noise)
    assert float(np.mean(sd.mean_power[10:-10])) > 0 and abs(10 * np.log10(np.mean(sd.mean_power[10:-10]) / expected)) < 1.5


def test_spectrogram_is_decimated_for_long_audio_and_unchanged_for_short():
    t = np.arange(SR * 30) / SR
    sine = 0.5 * np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    f, tt, S = spectrogram_db(sine, SR, max_cols=10 ** 6)                  # regular STFT
    f2, t2, S2 = spectrogram_db(sine, SR, max_cols=300)                    # decimated
    assert S.shape[1] > 300 and S2.shape == (257, 300) and np.all(np.diff(t2) > 0) and t2[-1] <= 30
    assert abs(S.max() - S2.max()) < 1.0 and abs(f[np.argmax(S.max(axis=1))] - f2[np.argmax(S2.max(axis=1))]) < 40
    short = sine[: SR * 2]
    assert spectrogram_db(short, SR)[2].shape == spectrogram_db(short, SR, max_cols=10 ** 6)[2].shape
    big = np.zeros(SR * 600, np.float32)                                   # 10 minutes
    assert spectrogram_db(big, SR)[2].shape[1] == 1600


def test_waveform_envelope_and_frame_levels_are_exact_and_blockwise(monkeypatch):
    rng = np.random.default_rng(1)
    x = rng.standard_normal(SR * 3).astype(np.float32)
    idx, env = waveform_envelope(x, 100)
    m = len(x) // 100
    assert np.allclose(env, np.abs(x[:m * 100]).reshape(100, m).max(axis=1))
    ref = frame_levels_db(x, SR)
    ref2 = M._frame_db(x, SR)
    monkeypatch.setattr(M, "FRAME_DB_BLOCK", 7)
    assert np.allclose(M._frame_db(x, SR), ref2, atol=1e-12)
    assert np.allclose(frame_levels_db(x, SR), ref)


def test_voice_analysis_time_is_bounded_for_long_recordings():
    v = np.concatenate([synth_voice(130, "M", sr=SR, seed=i) for i in range(8)]).astype(np.float32)
    long = np.tile(v, 8)                                                    # several minutes
    full = analyze_voice(long, SR, max_seconds=0)
    cut = analyze_voice(long, SR, max_seconds=30)
    assert cut.frames < 0.4 * full.frames and cut.frames * 0.0128 < 40
    assert cut.label == full.label == "MALE" and abs(cut.f0 - full.f0) < 2
    assert abs(cut.vtl_cm - full.vtl_cm) < 0.5
