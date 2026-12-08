"""Alpha 1.0 voice analysis: physical measures, steady-vowel selection, optional label, live worker."""
import time

import numpy as np

from voiceclean.live import LiveAnalyzer, LiveWorker
from voiceclean.synth import synth_voice
from voiceclean.voice import TS_ANALYSIS, analyze_voice, extract_features, formant_dispersion

SR = 16000


def test_formant_dispersion_follows_the_uniform_tube_model():
    # A tube of length L has F_n = (n - 1/2) c / 2L, so dF = c / 2L and VTL = c / 2dF.
    c, length = 35000.0, 17.5
    dF = c / (2 * length)
    f = [(n - 0.5) * dF for n in (1, 2, 3, 4)]
    assert abs(formant_dispersion(f) - dF) < 1e-6
    assert formant_dispersion([500, 1500, None, None]) is None
    assert formant_dispersion(None) is None
    assert abs(formant_dispersion([500, 1500, 2500, None]) - 1000) < 1e-9   # F3 alone is enough


def test_vocal_tract_length_separates_voices_and_ignores_falsetto():
    male = analyze_voice(synth_voice(130, "M", sr=SR), SR)
    falsetto = analyze_voice(synth_voice(360, "M", True, sr=SR), SR)
    female = analyze_voice(synth_voice(210, "F", sr=SR), SR)
    assert 16.5 < male.vtl_cm < 19.0 and 14.5 < female.vtl_cm < 16.5
    assert female.vtl_cm < male.vtl_cm - 1.5
    assert abs(falsetto.vtl_cm - male.vtl_cm) < 1.5                          # F0 tripled, tract unchanged
    assert female.delta_f_hz > male.delta_f_hz


def test_cpp_is_reported_and_higher_for_a_cleaner_periodic_signal():
    v = synth_voice(130, "M", sr=SR)
    clean = analyze_voice(v, SR)
    noisy = analyze_voice(v + 0.03 * np.random.default_rng(0).standard_normal(len(v)).astype(np.float32), SR)
    assert clean.cpp_db is not None and noisy.cpp_db is not None
    assert clean.cpp_db > noisy.cpp_db


def test_steady_vowel_frames_are_counted_and_used():
    ft = extract_features(synth_voice(130, "M", sr=TS_ANALYSIS).astype(np.float64))
    assert ft.stable is not None and len(ft.stable) == len(ft.formants)
    assert ft.stable.mean() > 0.9                                            # synthetic vowels are steady
    res = analyze_voice(synth_voice(130, "M", sr=SR), SR)
    assert res.stable_frames >= 8


def test_label_can_be_switched_off_but_measures_stay():
    on = analyze_voice(synth_voice(130, "M", sr=SR), SR)
    off = analyze_voice(synth_voice(130, "M", sr=SR), SR, classify=False)
    assert on.classified and on.label == "MALE" and on.calibrated is False
    assert off.label == "NOT CLASSIFIED" and off.classified is False and off.confidence == 0.0
    assert off.vtl_cm == on.vtl_cm and off.f0 == on.f0                       # measures are identical


def test_ring_buffer_is_chronological_across_wraparounds():
    an = LiveAnalyzer(16000)
    size = len(an.buf)
    rng = np.random.default_rng(0)
    stream = rng.standard_normal(size * 3 + 123).astype(np.float32)
    pos = 0
    for n in (1, 777, size - 1, 5000, 3, size // 2, 2500):                    # irregular blocks, many wraps
        if pos + n > len(stream):
            break
        an.push(stream[pos:pos + n])
        pos += n
    an.push(stream[pos:pos + 1000])
    pos += 1000
    assert np.array_equal(an._snapshot(), stream[pos - size:pos])
    an.push(stream[:size * 2])                                                # block bigger than the buffer
    assert np.array_equal(an._snapshot(), stream[size:size * 2])


def test_live_analyzer_can_skip_the_label():
    an = LiveAnalyzer(SR, classify=False)
    v = synth_voice(130, "M", sr=SR)
    for i in range(0, len(v) - 1920, 1920):
        an.push(v[i:i + 1920])
    r = an.update()
    assert r["voice"] is None or r["voice"].label == "NOT CLASSIFIED"


def test_live_worker_runs_off_thread_and_stops_cleanly():
    an = LiveAnalyzer(SR)
    v = synth_voice(130, "M", sr=SR)
    for i in range(0, len(v) - 1920, 1920):
        an.push(v[i:i + 1920])
    worker = LiveWorker(an, interval=0.05).start()
    try:
        deadline = time.time() + 5
        while worker.latest() is None and time.time() < deadline:
            time.sleep(0.02)
        assert worker.latest() is not None                                    # result produced by the thread
    finally:
        worker.stop()
    assert not worker._thread.is_alive()


def test_live_worker_survives_a_failing_step():
    class Boom:
        calls = 0

        def update(self):
            Boom.calls += 1
            raise RuntimeError("boom")

    worker = LiveWorker(Boom(), interval=0.02).start()
    time.sleep(0.2)
    worker.stop()
    assert Boom.calls >= 3 and worker.latest() is None
