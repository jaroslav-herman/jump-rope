"""Jump detection from microphone audio.

The detector isolates the low-frequency thump of a jump rope hitting the
floor with a bandpass filter, tracks a rolling noise floor, and counts an
impact whenever the short-time energy rises well above that floor. A
refractory period prevents a single rope pass from being counted twice.

The class is pure signal processing: it accepts numpy chunks and returns
jump timestamps, so it can be unit-tested without a microphone.
"""

from collections import deque

import numpy as np
from scipy.signal import butter, lfilter


class JumpDetector:
    def __init__(
        self,
        sample_rate: int = 16000,
        low_hz: float = 60.0,
        high_hz: float = 900.0,
        threshold_factor: float = 3.0,
        min_threshold: float = 0.002,
        refractory_s: float = 0.28,
        noise_window_s: float = 2.0,
        frame_ms: float = 10.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.threshold_factor = threshold_factor
        self.min_threshold = min_threshold
        self.refractory_s = refractory_s
        self.frame_len = max(1, int(sample_rate * frame_ms / 1000.0))
        self.noise_window = max(1, int(noise_window_s * 1000.0 / frame_ms))

        nyquist = sample_rate / 2.0
        low = min(low_hz, nyquist * 0.95)
        high = min(high_hz, nyquist * 0.95)
        if low >= high:
            high = nyquist * 0.95
        self._b, self._a = butter(4, [low / nyquist, high / nyquist], btype="band")
        self._zi = np.zeros(max(len(self._a), len(self._b)) - 1)

        self._noise_energies: deque[float] = deque(maxlen=self.noise_window)
        self._last_jump_time = -np.inf
        self._time = 0.0
        self._buffer = np.empty(0, dtype=np.float64)
        self.jump_times: list[float] = []

    def reset(self) -> None:
        self._zi = np.zeros(max(len(self._a), len(self._b)) - 1)
        self._noise_energies.clear()
        self._last_jump_time = -np.inf
        self._time = 0.0
        self._buffer = np.empty(0, dtype=np.float64)
        self.jump_times = []

    def _noise_floor(self) -> float:
        if not self._noise_energies:
            return 0.0
        return float(np.median(self._noise_energies))

    def process(self, chunk: np.ndarray) -> list[float]:
        """Process a chunk of mono float audio; return jump times (seconds) detected in it."""
        data = np.asarray(chunk, dtype=np.float64).ravel()
        if data.size == 0:
            return []
        self._buffer = np.concatenate([self._buffer, data])

        new_jumps: list[float] = []
        while self._buffer.size >= self.frame_len:
            frame = self._buffer[: self.frame_len]
            self._buffer = self._buffer[self.frame_len :]

            filtered, self._zi = lfilter(self._b, self._a, frame, zi=self._zi)
            energy = float(np.max(np.abs(filtered)))
            now = self._time
            self._time += self.frame_len / self.sample_rate

            threshold = max(self.min_threshold, self.threshold_factor * self._noise_floor())
            if energy > threshold and (now - self._last_jump_time) >= self.refractory_s:
                self._last_jump_time = now
                self.jump_times.append(now)
                new_jumps.append(now)
            else:
                self._noise_energies.append(energy)

        return new_jumps

    def count(self) -> int:
        return len(self.jump_times)

    def _recent_jumps(self, window_s: float) -> list[float]:
        if not self.jump_times:
            return []
        cutoff = self._time - window_s
        return [t for t in self.jump_times if t >= cutoff]

    def jumps_per_minute(self, window_s: float = 10.0) -> float:
        recent = self._recent_jumps(window_s)
        if len(recent) < 2:
            return 0.0
        span = max(self._time - window_s, recent[0])
        duration = self._time - span
        if duration <= 0:
            return 0.0
        return len(recent) * 60.0 / duration

    def frequency_hz(self, window_s: float = 10.0) -> float:
        recent = self._recent_jumps(window_s)
        if len(recent) < 2:
            return 0.0
        intervals = np.diff(recent)
        if intervals.size == 0:
            return 0.0
        return float(1.0 / np.mean(intervals))

    def calibrate(self, chunk: np.ndarray) -> float:
        """Measure the typical thump level in a calibration chunk and set the threshold factor."""
        data = np.asarray(chunk, dtype=np.float64).ravel()
        if data.size == 0:
            return self.threshold_factor
        filtered = lfilter(self._b, self._a, data)
        n_frames = data.size // self.frame_len
        frames = filtered[: n_frames * self.frame_len].reshape(n_frames, self.frame_len)
        energies = np.max(np.abs(frames), axis=1)
        peak = float(np.percentile(energies, 99))
        floor = float(np.median(energies))
        if floor <= 0:
            return self.threshold_factor
        factor = max(2.0, min(8.0, peak / floor * 0.5))
        self.threshold_factor = factor
        return factor
