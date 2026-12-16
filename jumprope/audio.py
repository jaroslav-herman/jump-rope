"""Microphone capture via sounddevice.

MicStream runs a PortAudio input stream on a background thread and hands
mono float32 chunks to a callback. It is decoupled from the detector so the
UI can own the threading/Qt boundary.
"""

from __future__ import annotations

import queue
import threading
from typing import Callable, Optional

import numpy as np
import sounddevice as sd


class MicStream:
    def __init__(
        self,
        sample_rate: int = 16000,
        block_size: int = 512,
        device: Optional[int] = None,
        on_chunk: Optional[Callable[[np.ndarray], None]] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.device = device
        self.on_chunk = on_chunk
        self._stream: Optional[sd.InputStream] = None
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        with self._lock:
            return self._stream is not None and self._stream.active

    def _callback(self, indata, frames, time_info, status) -> None:
        if self.on_chunk is not None:
            self.on_chunk(indata[:, 0].copy())

    def start(self) -> None:
        with self._lock:
            if self._stream is not None:
                return
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                device=self.device,
                channels=1,
                dtype="float32",
                callback=self._callback,
            )
            self._stream.start()

    def stop(self) -> None:
        with self._lock:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
                self._stream = None

    @staticmethod
    def list_devices() -> list[dict]:
        devices = sd.query_devices()
        result = []
        for idx, dev in enumerate(devices):
            if dev["max_input_channels"] > 0:
                result.append(
                    {
                        "index": idx,
                        "name": dev["name"],
                        "channels": dev["max_input_channels"],
                        "default_samplerate": dev["default_samplerate"],
                    }
                )
        return result


class ChunkQueue:
    """Thread-safe bounded queue used to pass mic chunks from the audio
    callback thread to the UI thread."""

    def __init__(self, maxsize: int = 200) -> None:
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=maxsize)

    def push(self, chunk: np.ndarray) -> None:
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            pass

    def get(self, timeout: float = 0.05) -> Optional[np.ndarray]:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None
