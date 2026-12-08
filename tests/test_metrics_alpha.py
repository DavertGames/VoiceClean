"""Alpha 1.0 metrics: they must not be gameable the way the v2.1 'dynamic SNR gain' was."""
import numpy as np

from voiceclean import denoise
from voiceclean import metrics as M
from voiceclean.audio import estimate_snr_db
from voiceclean.selftest import _scenario

SR = 16000


def _case(snr=5.0):
    clean, noise = _scenario(SR, snr)
    return clean, noise, (clean + noise).astype(np.float32)


def _gate(x, mute_loud: bool, pct: float):
    """Crude noise gate: mutes 32 ms frames whose energy is below (default) / above the percentile."""
    n = int(0.032 * SR)
    fr = np.add.reduceat(x.astype(np.float64) ** 2, np.arange(0, len(x), n))
    thr = np.percentile(fr, pct)
    y = x.astype(np.float64).copy()
    for k, e in enumerate(fr):
        if (e >= thr) == mute_loud:
            y[k * n:(k + 1) * n] = 0
    return y


def test_old_dynamic_snr_is_gameable_but_the_new_metrics_are_not():
    clean, noise, x = _case()
    y_good, info = denoise(x, SR, 1.0, "omlsa")
    y_gate = _gate(x, mute_loud=False, pct=70)          # mutes the quietest 70 % of frames, weak speech included
    # v2.1 metric: the gate "improves SNR" by >100 dB, far more than the real denoiser...
    assert estimate_snr_db(y_gate, SR) - estimate_snr_db(x, SR) > 100
    # ...yet it recovers the speech *worse* than the denoiser (and even worse than doing nothing)
    assert M.si_sdr(y_gate, clean) < M.si_sdr(x, clean) < M.si_sdr(y_good, clean)
    # Alpha 1.0 reports the damage instead of rewarding it
    split_gate = M.noise_speech_split(x, y_gate, SR)
    split_good = M.noise_speech_split(x, y_good, SR)
    assert split_gate["over_suppression"] and split_gate["speech_level_change_db"] < -20
    assert not split_good["over_suppression"] and split_good["speech_level_change_db"] > -4


def test_speech_leakage_exposes_a_gate_that_removes_speech():
    clean, noise, x = _case()
    _, info = denoise(x, SR, 1.0, "omlsa")
    y_gate = _gate(x, mute_loud=True, pct=70)           # removes the loudest 30 % of frames = the speech
    assert M.speech_leakage_pct(x, info["noise_raw"], SR) < 5.0
    assert M.speech_leakage_pct(x, x - y_gate, SR) > 50.0


def test_noise_speech_split_is_bounded_and_separates_the_two_effects():
    clean, noise, x = _case()
    y, _ = denoise(x, SR, 1.0, "omlsa")
    m = M.noise_speech_split(x, y, SR)
    assert m["noise_attenuation_db"] > 8.0 and abs(m["speech_level_change_db"]) < 3.0
    assert not m["over_suppression"]
    silent = M.noise_speech_split(x, np.zeros_like(x), SR)
    assert silent["noise_floor_after_db"] >= M.LEVEL_FLOOR_DB                # clamped, not -180 dB
    assert silent["noise_floor_reduction_db"] < 100.0 and silent["over_suppression"]
    assert silent["speech_level_change_db"] < -60                              # total mute is reported as such


def test_shadow_metrics_separate_noise_reduction_from_speech_distortion():
    clean, noise, x = _case()
    _, info = denoise(x, SR, 1.0, "omlsa")
    sh = M.shadow_metrics(clean, noise, info["gain"], SR)
    assert sh["noise_reduction_db"] > 3.0 and sh["speech_distortion_db"] < -5.0
    assert sh["snr_improvement_db"] > 3.0
    unity = M.shadow_metrics(clean, noise, np.ones_like(info["gain"]), SR)
    assert abs(unity["noise_reduction_db"]) < 0.2 and unity["speech_distortion_db"] < -40


def test_stronger_setting_buys_noise_reduction_with_speech_distortion():
    clean, noise, x = _case()
    res = {}
    for s in (0.5, 2.0):
        _, info = denoise(x, SR, s, "omlsa")
        res[s] = M.shadow_metrics(clean, noise, info["gain"], SR)
    assert res[2.0]["noise_reduction_db"] > res[0.5]["noise_reduction_db"]
    assert res[2.0]["speech_distortion_db"] > res[0.5]["speech_distortion_db"]


def test_kurtosis_ratio_is_one_for_identical_noise_and_grows_for_isolated_peaks():
    rng = np.random.default_rng(0)
    n = rng.standard_normal(SR * 4)
    assert abs(M.kurtosis_ratio(n, n, SR) - 1.0) < 1e-9
    spiky = n.copy()
    spiky[::SR // 10] *= 30                                                   # sparse bursts
    assert M.kurtosis_ratio(n, spiky, SR) > 1.5


def test_speech_leakage_is_none_without_voiced_speech():
    rng = np.random.default_rng(0)
    n = rng.standard_normal(SR * 2)
    assert M.speech_leakage_pct(n, n, SR) is None
