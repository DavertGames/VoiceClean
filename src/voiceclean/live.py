"""Real-time analyser (GUI independent, therefore unit-testable) and a background worker for it."""
from __future__ import annotations

import threading
from collections import deque

import numpy as np
from scipy import signal

from .voice import TS_ANALYSIS, _median_formants, classify_voice, extract_features

UPDATE_S = 0.12             # live analyzer refresh period (s)


class LiveAnalyzer:
    """Real-time voice analyser.

    push(block)  <- called from the audio callback thread (O(len(block)): ring buffer)
    update()     <- one analysis step; run it from :class:`LiveWorker`, not from the GUI thread
    Tracks: signal level, noise floor (10th percentile of the last 10 s), SNR,
    pitch contour, F1-F4, phonation and the male/female decision (median ~3.5 s).
    """
    WINDOW_S = 0.8

    def __init__(self, sr: int, classify: bool = True):
        self.sr = int(sr)
        self.classify = bool(classify)
        self.buf = np.zeros(int(self.sr * self.WINDOW_S), dtype=np.float32)     # ring buffer
        self.write = 0                                                          # next write position
        self.lock = threading.Lock()
        n_hist = int(10.0 / UPDATE_S)
        self.level_hist = deque(maxlen=n_hist)
        self.noise_hist = deque(maxlen=n_hist)
        self.f0_hist = deque(maxlen=n_hist)
        self.summ = deque(maxlen=30)            # (f0, formants|None, h1h2|None, band_snr|None)
        self.idx = 0
        self.last_voice_idx = -10 ** 9

    def push(self, block) -> None:
        block = np.asarray(block, dtype=np.float32).ravel()
        n = len(block)
        size = len(self.buf)
        with self.lock:
            if n >= size:
                self.buf[:] = block[-size:]
                self.write = 0
            else:
                end = self.write + n
                if end <= size:
                    self.buf[self.write:end] = block
                else:
                    k = size - self.write
                    self.buf[self.write:] = block[:k]
                    self.buf[:n - k] = block[k:]
                self.write = end % size

    def _snapshot(self) -> np.ndarray:
        """The last ``WINDOW_S`` seconds in chronological order (copy)."""
        with self.lock:
            return np.concatenate([self.buf[self.write:], self.buf[:self.write]])

    def update(self) -> dict:
        self.idx += 1
        x = self._snapshot()
        seg = x[-int(0.15 * self.sr):].astype(np.float64)
        level = float(20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9))
        self.level_hist.append(level)
        lv = np.array(self.level_hist)
        noise = float(np.percentile(lv, 10))
        self.noise_hist.append(noise)
        snr = level - noise

        xr = signal.resample_poly(x, TS_ANALYSIS, self.sr) if self.sr != TS_ANALYSIS else x
        xr = np.asarray(xr, dtype=np.float64)

        # --- spectrum (last 1024 samples @ TS_ANALYSIS) --------------------
        seg2 = xr[-1024:]
        win = np.hanning(len(seg2))
        mag = np.abs(np.fft.rfft(seg2 * win)) / (win.sum() / 2)
        spec_db = np.convolve(20 * np.log10(mag + 1e-9), np.ones(3) / 3, mode="same")
        spec_f = np.fft.rfftfreq(len(seg2), 1.0 / TS_ANALYSIS)

        # --- voice analysis, only when the signal clearly rises above noise -
        gate = level > -65 and (snr >= 6.0 or (len(lv) < 20 and level > -50))
        ft = extract_features(xr) if gate else None
        speaking = ft is not None and ft.n_voiced >= 5
        frame_f0 = float("nan")
        if speaking:
            self.last_voice_idx = self.idx
            frame_f0 = float(np.median(ft.f0))
            h = float(np.median(ft.h1h2)) if len(ft.h1h2) >= 2 else None
            self.summ.append((frame_f0, _median_formants(ft.formants, 3), h, ft.band_snr_db))
        self.f0_hist.append(frame_f0)
        if self.idx - self.last_voice_idx > int(3.0 / UPDATE_S):
            self.summ.clear()

        voice = None
        if len(self.summ) >= 4:
            f0 = float(np.median([s[0] for s in self.summ]))
            Fs = [s[1] for s in self.summ if s[1] is not None]
            Hs = [s[2] for s in self.summ if s[2] is not None]
            F = _median_formants(np.array(Fs), 3) if Fs else None
            h = float(np.median(Hs)) if Hs else None
            f0s = [s[0] for s in self.summ]
            bs = [s[3] for s in self.summ if s[3] is not None]
            band = tuple(float(v) for v in np.median(np.array(bs), axis=0)) if bs else None
            voice = classify_voice(f0, F, h, frames=len(self.summ),
                                   f0_range=(float(np.min(f0s)), float(np.max(f0s))),
                                   band_snr_db=band)
            if not self.classify:
                voice.label, voice.confidence, voice.score, voice.classified = "NOT CLASSIFIED", 0.0, 0.0, False

        env_f = env_db = None
        if speaking and ft.poly is not None:
            w, hh = signal.freqz([1.0], ft.poly, worN=256, fs=TS_ANALYSIS)
            env_db = 20 * np.log10(np.abs(hh) + 1e-12)
            band = spec_f < 4000
            env_db = env_db + (np.max(spec_db[band]) - np.max(env_db)) - 4
            env_f = w
        return {"level": level, "noise": noise, "snr": snr, "speaking": speaking,
                "voice": voice, "spec_f": spec_f, "spec_db": spec_db,
                "env_f": env_f, "env_db": env_db,
                "hist_level": np.array(self.level_hist), "hist_noise": np.array(self.noise_hist),
                "hist_f0": np.array(self.f0_hist)}


class LiveWorker:
    """Runs ``analyzer.update()`` every ``UPDATE_S`` seconds in a daemon thread.

    The GUI only calls :meth:`latest` (non-blocking), so a slow analysis step can never freeze
    the interface; a failed step is logged and the previous result is kept.
    """

    def __init__(self, analyzer: LiveAnalyzer, interval: float = UPDATE_S):
        self.analyzer = analyzer
        self.interval = float(interval)
        self._result = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="voiceclean-live", daemon=True)
        self.last_step_s = 0.0

    def start(self) -> "LiveWorker":
        self._thread.start()
        return self

    def _run(self) -> None:
        import logging
        import time
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                res = self.analyzer.update()
                with self._lock:
                    self._result = res
            except Exception:                       # keep the worker alive
                logging.getLogger("voiceclean.live").exception("live analysis step failed")
            self.last_step_s = time.perf_counter() - t0
            self._stop.wait(max(0.0, self.interval - self.last_step_s))

    def latest(self):
        with self._lock:
            return self._result

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
