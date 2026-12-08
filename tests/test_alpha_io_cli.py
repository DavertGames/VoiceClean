"""Alpha 1.0 file I/O (multichannel, bit depth) and the new CLI options."""
import json

import numpy as np
import pytest

from voiceclean.audio import read_audio, write_audio
from voiceclean.cli import format_metrics, format_voice, main
from voiceclean.loudness import integrated_lufs
from voiceclean.selftest import _scenario

SR = 16000


def _stereo():
    t = np.arange(SR) / SR
    return np.stack([0.5 * np.sin(2 * np.pi * 440 * t), 0.25 * np.sin(2 * np.pi * 660 * t)], axis=1).astype(np.float32)


@pytest.mark.parametrize("bits,tol", [(16, 1e-4), (24, 1e-6), (32, 1e-9)])
def test_stereo_roundtrip_at_every_bit_depth(tmp_path, bits, tol):
    p = str(tmp_path / "s.wav")
    st = _stereo()
    write_audio(p, st, SR, bit_depth=bits)
    r, sr = read_audio(p, mono=False)
    assert sr == SR and r.shape == st.shape and np.max(np.abs(r - st)) < tol
    m, _ = read_audio(p)                                                    # default: mono downmix
    assert m.shape == (len(st),)


def test_mono_file_stays_one_dimensional_and_bad_bit_depth_is_rejected(tmp_path):
    p = str(tmp_path / "m.wav")
    write_audio(p, _stereo()[:, 0], SR)
    assert read_audio(p, mono=False)[0].ndim == 1
    with pytest.raises(ValueError, match="bit_depth"):
        write_audio(p, _stereo(), SR, bit_depth=20)
    with pytest.raises(ValueError):
        write_audio(p, np.zeros(0), SR)


def test_16bit_output_is_dithered_and_clipped_safely(tmp_path):
    p = str(tmp_path / "q.wav")
    tone = (10 ** (-90 / 20) * np.sin(2 * np.pi * 1000 * np.arange(SR * 2) / SR)).astype(np.float32)
    write_audio(p, tone, SR, bit_depth=16, dither=False)
    undithered = len(np.unique(read_audio(p)[0]))
    write_audio(p, tone, SR, bit_depth=16, dither=True)
    assert len(np.unique(read_audio(p)[0])) > undithered                     # TPDF dither decorrelates quantisation
    write_audio(p, np.array([2.0, -2.0, 0.5], dtype=np.float32), SR, bit_depth=16)
    r, _ = read_audio(p)
    assert np.max(np.abs(r)) <= 1.0


def _noisy_file(tmp_path, stereo=False, hum=False):
    clean, noise = _scenario(SR, 8.0)
    x = (clean + noise).astype(np.float32)
    if hum:
        x = x + (0.05 * np.sin(2 * np.pi * 60 * np.arange(len(x)) / SR)).astype(np.float32)
    if stereo:
        x = np.stack([x, 0.7 * x], axis=1)
    p = str(tmp_path / "in.wav")
    write_audio(p, x, SR, bit_depth=32)
    return p


def test_cli_full_chain_hits_the_lufs_target_and_keeps_stereo(tmp_path, capsys):
    p = _noisy_file(tmp_path, stereo=True, hum=True)
    out = str(tmp_path / "out.wav")
    rc = main(["denoise", p, "-o", out, "--hum", "auto", "--declick", "--deess", "--lufs", "-20", "--bits", "24"])
    text = capsys.readouterr().out
    assert rc == 0 and "hum: notched" in text and "declick:" in text and "loudness:" in text
    y, sr = read_audio(out, mono=False)
    assert y.shape[1] == 2 and abs(integrated_lufs(y, sr) - (-20.0)) < 0.5
    assert "Noise attenuation" in text and "speech level" in text


def test_cli_mono_flag_and_defaults(tmp_path, capsys):
    p = _noisy_file(tmp_path, stereo=True)
    out = str(tmp_path / "m.wav")
    assert main(["denoise", p, "-o", out, "--mono", "--no-label"]) == 0
    assert read_audio(out, mono=False)[0].ndim == 1
    text = capsys.readouterr().out
    assert "VOICE measures" in text and "MALE" not in text and "FEMALE" not in text


def test_cli_analyze_no_label_json(tmp_path, capsys):
    from voiceclean.synth import synth_voice
    p = str(tmp_path / "v.wav")
    write_audio(p, synth_voice(130, "M", sr=SR), SR)
    assert main(["analyze", p, "--json", "--no-label"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["classified"] is False and d["label"] == "NOT CLASSIFIED" and d["vtl_cm"] > 15
    assert main(["analyze", p, "--json"]) == 0
    d2 = json.loads(capsys.readouterr().out)
    assert d2["classified"] is True and d2["calibrated"] is False


def test_cli_measure(tmp_path, capsys):
    p = _noisy_file(tmp_path)
    assert main(["measure", p, "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["sample_rate"] == SR and d["integrated_lufs"] < 0 and d["true_peak_dbtp"] <= 0.5


def test_cli_errors_return_exit_code_2(tmp_path, capsys):
    assert main(["denoise", str(tmp_path / "missing.wav")]) == 2
    assert main(["measure", str(tmp_path / "missing.wav")]) == 2
    assert "error:" in capsys.readouterr().err


def test_formatters_warn_about_over_suppression():
    base = {"noise_attenuation_db": 30.0, "speech_level_change_db": -9.0, "noise_floor_before_db": -40.0,
            "noise_floor_after_db": -70.0, "method": "omlsa", "strength": 1.0,
            "processing_time_s": 1.0, "realtime_factor": 20.0, "over_suppression": True,
            "speech_leakage_pct": 40.0}
    assert "WARNING" in format_metrics(base)
    assert "leaking" in format_metrics({**base, "over_suppression": False})
    assert "not enough" in format_voice(None)
