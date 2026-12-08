"""VoiceClean: spectral noise reduction, voice-chain tools and falsetto-robust voice analysis (NumPy/SciPy)."""
import logging

__version__ = "1.0.0a1"                 # PEP 440 form of "Alpha 1.0"
RELEASE = "Alpha 1.0"
APP_NAME = "VoiceClean"
AUTHOR = "David García (DavertBlaze)"
LOCATION = "Medellín, Colombia"
YEAR = 2026

LOG = logging.getLogger("voiceclean")

from .audio import read_audio, stft_params, to_mono, write_audio  # noqa: E402
from .denoise import StreamingDenoiser, denoise  # noqa: E402
from .voice import VoiceResult, analyze_voice, classify_voice  # noqa: E402

__all__ = [
    "APP_NAME", "AUTHOR", "LOCATION", "LOG", "RELEASE", "YEAR", "__version__",
    "VoiceResult", "analyze_voice", "classify_voice",
    "denoise", "StreamingDenoiser", "stft_params",
    "read_audio", "write_audio", "to_mono",
]
