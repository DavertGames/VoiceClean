"""The benchmark harness itself must keep working (it produces the numbers in the README)."""
import numpy as np

import evaluate as E
from voiceclean import metrics as M


def test_spectral_subtraction_baseline_improves_stationary_noise():
    sr = 16000
    clean = E.synthetic_utterances(sr, 1)[0][1]
    rng = np.random.default_rng(0)
    noisy = E.mix(clean, E.make_noise("pink", len(clean), sr, rng), 5)
    y = E.spectral_subtraction(noisy, sr)
    assert y.shape == noisy.shape and M.si_sdr(y, clean) > M.si_sdr(noisy, clean) + 2


def test_mix_hits_requested_snr():
    sr = 16000
    clean = E.synthetic_utterances(sr, 1)[0][1]
    noise = E.make_noise("white", len(clean), sr, np.random.default_rng(1))
    assert abs(M.snr_db(E.mix(clean, noise, 7.0), clean) - 7.0) < 0.1


def test_quick_run_writes_report(tmp_path):
    assert E.main(["--quick", "--out", str(tmp_path / "r")]) == 0
    md = (tmp_path / "r.md").read_text()
    assert "ΔSI-SDR" in md and (tmp_path / "r.csv").exists()
