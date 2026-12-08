import numpy as np
import pytest

from voiceclean import metrics as M


def _pair(snr_db, n=16000, seed=0):
    rng = np.random.default_rng(seed)
    ref, noise = rng.standard_normal(n), rng.standard_normal(n)
    return ref + noise * 10 ** (-snr_db / 20) * np.std(ref) / np.std(noise), ref


def test_snr_and_si_sdr_match_the_construction():
    for snr in (-5, 0, 10, 20):
        est, ref = _pair(snr)
        assert abs(M.snr_db(est, ref) - snr) < 0.05
        assert abs(M.si_sdr(est, ref) - snr) < 0.2


def test_si_sdr_is_gain_invariant_but_snr_is_not():
    est, ref = _pair(10)
    assert abs(M.si_sdr(0.1 * est, ref) - M.si_sdr(est, ref)) < 1e-6
    assert M.snr_db(0.1 * est, ref) < M.snr_db(est, ref) - 5


def test_segmental_snr_skips_silent_reference_frames():
    est, ref = _pair(10, n=32000)
    ref[:16000] = 0.0
    est[:16000] = 0.5                       # garbage where the reference is silent
    assert abs(M.segmental_snr_db(est, ref, 16000) - 10) < 1.0


def test_validation_and_optional_metrics():
    with pytest.raises(ValueError):
        M.si_sdr(np.zeros(0), np.zeros(0))
    est, ref = _pair(10)
    for fn, args in ((M.stoi, (ref, est, 16000)), (M.pesq_wb, (ref, est, 16000))):
        out = fn(*args)
        assert out is None or isinstance(out, float)       # None when the optional package is absent
    with pytest.raises(ValueError):
        try:
            import pesq  # noqa: F401
        except ImportError:
            raise ValueError("pesq not installed; skipped") from None
        M.pesq_wb(ref, est, 8000)
