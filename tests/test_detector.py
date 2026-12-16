import numpy as np
import pytest

from jumprope.detector import JumpDetector

SAMPLE_RATE = 16000


def make_thump(sample_rate: int = SAMPLE_RATE, freq: float = 220.0, duration: float = 0.05, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(sample_rate * duration)) / sample_rate
    envelope = np.exp(-t * 40.0)
    return (amp * envelope * np.sin(2 * np.pi * freq * t)).astype(np.float64)


def make_signal(n_jumps: int, interval: float = 0.5, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    rng = np.random.default_rng(42)
    total = int(sample_rate * (n_jumps * interval + 0.5))
    signal = 0.002 * rng.standard_normal(total)
    for i in range(n_jumps):
        start = int(i * interval * sample_rate)
        thump = make_thump(sample_rate)
        signal[start : start + thump.size] += thump
    return signal


def feed_in_chunks(detector: JumpDetector, signal: np.ndarray, chunk_size: int = 512) -> None:
    for start in range(0, signal.size, chunk_size):
        detector.process(signal[start : start + chunk_size])


def test_counts_each_thump_as_one_jump():
    detector = JumpDetector(sample_rate=SAMPLE_RATE)
    feed_in_chunks(detector, make_signal(20, interval=0.5))
    assert detector.count() == 20


def test_refractory_prevents_double_counting():
    detector = JumpDetector(sample_rate=SAMPLE_RATE, refractory_s=0.28)
    feed_in_chunks(detector, make_signal(10, interval=0.5))
    assert detector.count() == 10


def test_quiet_signal_produces_no_jumps():
    rng = np.random.default_rng(1)
    detector = JumpDetector(sample_rate=SAMPLE_RATE)
    feed_in_chunks(detector, 0.002 * rng.standard_normal(SAMPLE_RATE * 3))
    assert detector.count() == 0


def test_jumps_per_minute_and_frequency():
    detector = JumpDetector(sample_rate=SAMPLE_RATE)
    feed_in_chunks(detector, make_signal(30, interval=0.5))
    assert detector.frequency_hz(window_s=30.0) == pytest.approx(2.0, abs=0.05)
    assert detector.jumps_per_minute(window_s=30.0) == pytest.approx(120.0, abs=5.0)


def test_reset_clears_state():
    detector = JumpDetector(sample_rate=SAMPLE_RATE)
    feed_in_chunks(detector, make_signal(5, interval=0.5))
    detector.reset()
    assert detector.count() == 0
    assert detector.jumps_per_minute() == 0.0


def test_detects_quiet_thumps_from_laptop_mic():
    rng = np.random.default_rng(7)
    interval = 0.5
    total = int(SAMPLE_RATE * (15 * interval + 0.5))
    signal = 0.0008 * rng.standard_normal(total)
    for i in range(15):
        start = int(i * interval * SAMPLE_RATE)
        thump = make_thump(amp=0.04)
        signal[start : start + thump.size] += thump
    detector = JumpDetector(sample_rate=SAMPLE_RATE)
    feed_in_chunks(detector, signal)
    assert detector.count() == 15


def test_calibrate_returns_sane_factor():
    detector = JumpDetector(sample_rate=SAMPLE_RATE)
    factor = detector.calibrate(make_signal(10, interval=0.5))
    assert 2.0 <= factor <= 8.0
