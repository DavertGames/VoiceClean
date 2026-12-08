"""M4A / AAC and other compressed formats: decoder fallbacks (soundfile -> PyAV -> ffmpeg)."""
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest

from voiceclean import audio
from voiceclean.audio import read_audio, write_audio
from voiceclean.cli import main

HAS_FFMPEG = shutil.which("ffmpeg") is not None
SR = 44100


def _stereo(secs=2.0):
    t = np.arange(int(SR * secs)) / SR
    return np.stack([0.5 * np.sin(2 * np.pi * 440 * t), 0.25 * np.sin(2 * np.pi * 660 * t)], axis=1).astype(np.float32)


def _make_m4a(tmp_path):
    wav, m4a = str(tmp_path / "a.wav"), str(tmp_path / "a.m4a")
    write_audio(wav, _stereo(), SR, 32)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav, "-c:a", "aac", "-b:a", "128k", m4a], check=True)
    return m4a


@pytest.mark.skipif(not HAS_FFMPEG, reason="needs an ffmpeg executable")
def test_m4a_is_decoded_through_ffmpeg_with_correct_content(tmp_path):
    x, sr = read_audio(_make_m4a(tmp_path), mono=False)
    assert sr == SR and x.ndim == 2 and x.shape[1] == 2 and abs(len(x) / sr - 2.0) < 0.1
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    for ch, f0 in ((0, 440), (1, 660)):
        peak = freqs[np.argmax(np.abs(np.fft.rfft(x[:, ch] * np.hanning(len(x)))))]
        assert abs(peak - f0) < 3
    assert abs(x[:, 0].std() - 0.5 / np.sqrt(2)) < 0.02                       # AAC is lossy, not wildly off
    mono, _ = read_audio(_make_m4a(tmp_path))
    assert mono.shape == (len(x),)


@pytest.mark.skipif(not HAS_FFMPEG, reason="needs an ffmpeg executable")
def test_cli_processes_an_m4a_end_to_end(tmp_path, capsys):
    src, out = _make_m4a(tmp_path), str(tmp_path / "out.wav")
    assert main(["measure", src, "--json"]) == 0
    assert '"sample_rate": 44100' in capsys.readouterr().out
    assert main(["denoise", src, "-o", out, "--no-label"]) == 0
    y, sr = read_audio(out, mono=False)
    assert sr == SR and y.shape[1] == 2 and len(y) > SR


def test_wav_never_touches_the_compressed_format_decoders(tmp_path, monkeypatch):
    def boom(path):
        raise AssertionError("fallback decoder used for a WAV file")
    monkeypatch.setattr(audio, "_read_av", boom)
    monkeypatch.setattr(audio, "_read_ffmpeg", boom)
    p = str(tmp_path / "a.wav")
    write_audio(p, _stereo(0.3), SR, 24)
    assert read_audio(p, mono=False)[0].shape[1] == 2


def test_pyav_path_returns_planar_float_as_samples_by_channels(tmp_path):
    """Uses a stand-in for the `av` module (PyAV is not installed in CI): checks our glue code."""
    left = np.linspace(-0.5, 0.5, 3000, dtype=np.float32)
    right = left[::-1].copy()

    class Frame:
        def __init__(self, a):
            self.a = a

        def to_ndarray(self):
            return self.a

    class Container:
        streams = [types.SimpleNamespace(type="audio", rate=22050, codec_context=types.SimpleNamespace(sample_rate=22050))]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def decode(self, stream):
            return [Frame(np.stack([left[:1500], right[:1500]])), Frame(np.stack([left[1500:], right[1500:]]))]

    class Resampler:
        def __init__(self, **kw):
            assert kw["format"] == "fltp"

        def resample(self, frame):
            return [frame] if frame is not None else []

    fake = types.ModuleType("av")
    fake.open = lambda p: Container()
    fake.AudioResampler = Resampler
    f = tmp_path / "x.m4a"
    f.write_bytes(b"x")
    saved = sys.modules.get("av")
    sys.modules["av"] = fake
    try:
        x, sr = audio._read_av(str(f))
        y, sr2 = read_audio(str(f), mono=False)                            # soundfile/ffmpeg fail, av succeeds
    finally:
        if saved is None:
            sys.modules.pop("av", None)
        else:
            sys.modules["av"] = saved
    assert sr == 22050 and x.shape == (3000, 2)
    assert np.allclose(x[:, 0], left) and np.allclose(x[:, 1], right)
    assert y.shape == (3000, 2) and sr2 == 22050


def test_missing_decoders_give_an_actionable_error(tmp_path, monkeypatch):
    f = tmp_path / "x.m4a"
    f.write_bytes(b"not audio")
    monkeypatch.setattr(audio, "_find_ffmpeg", lambda: None)
    saved = sys.modules.get("av")
    sys.modules["av"] = None                                                # makes `import av` raise ImportError
    try:
        with pytest.raises(RuntimeError, match="pip install av"):
            read_audio(str(f))
    finally:
        if saved is None:
            sys.modules.pop("av", None)
        else:
            sys.modules["av"] = saved


def test_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_audio(str(tmp_path / "nope.m4a"))
