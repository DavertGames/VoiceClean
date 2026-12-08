import json

import numpy as np
import pytest

from voiceclean import read_audio, write_audio
from voiceclean.cli import main
from voiceclean.synth import synth_voice


def test_roundtrip_preserves_audio(tmp_path):
    x = synth_voice(130, "M", sr=16000)
    p = tmp_path / "a.wav"
    write_audio(str(p), x, 16000)
    y, sr = read_audio(str(p))
    assert sr == 16000 and len(y) == len(x)
    assert np.max(np.abs(y - x)) < 1e-3                    # 24-bit PCM or float32


def test_read_downmixes_stereo(tmp_path):
    from scipy.io import wavfile
    x = (np.random.default_rng(0).standard_normal((8000, 2)) * 8000).astype(np.int16)
    wavfile.write(tmp_path / "s.wav", 8000, x)
    y, sr = read_audio(str(tmp_path / "s.wav"))
    assert y.ndim == 1 and len(y) == 8000 and sr == 8000 and np.max(np.abs(y)) <= 1.0


def test_cli_denoise_and_analyze(tmp_path, capsys):
    src, out = tmp_path / "in.wav", tmp_path / "out.wav"
    write_audio(str(src), synth_voice(130, "M", sr=16000), 16000)
    assert main(["denoise", str(src), "-o", str(out), "-m", "lsa"]) == 0
    assert out.exists()
    capsys.readouterr()
    assert main(["analyze", str(out), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["label"] == "MALE" and "band_snr_db" in data


def test_cli_reports_errors_with_exit_code_2(tmp_path, capsys):
    assert main(["analyze", str(tmp_path / "missing.wav")]) == 2
    assert "error" in capsys.readouterr().err


def test_cli_selftest_passes():
    assert main(["selftest"]) == 0


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and "VoiceClean" in capsys.readouterr().out
