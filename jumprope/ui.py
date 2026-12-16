"""PySide6 main window for the jump-rope counter."""

from __future__ import annotations

import time
from collections import deque

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
   QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .audio import ChunkQueue, MicStream
from .detector import JumpDetector


class WaveformWidget(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._samples: deque[float] = deque(maxlen=800)
        self.setMinimumHeight(80)

    def push(self, chunk: np.ndarray) -> None:
        self._samples.extend(chunk[-200:].tolist())
        self.update()

    def clear(self) -> None:
        self._samples.clear()
        self.update()

    def paintEvent(self, event) -> None:
        from PySide6.QtGui import QPainter, QPen

        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.black)
        if len(self._samples) < 2:
            return
        pen = QPen(Qt.green, 1)
        painter.setPen(pen)
        w = self.width()
        h = self.height()
        mid = h / 2
        data = list(self._samples)
        step = max(1, len(data) // w)
        for x in range(0, w):
            i = min(len(data) - 1, x * step)
            y = mid - data[i] * mid * 0.9
            painter.drawLine(x, int(mid), x, int(y))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Jump Rope Counter")
        self.resize(520, 560)

        self.detector = JumpDetector()
        self.chunk_queue = ChunkQueue()
        self.stream = MicStream(on_chunk=self.chunk_queue.push)
        self.running = False
        self.started_at: float | None = None
        self.waveform_history: deque[np.ndarray] = deque(maxlen=50)
        self.calibrating = False
        self.calibration_jumps = 0

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        device_row = QHBoxLayout()
        device_row.addWidget(QLabel("Microphone:"))
        self.device_combo = QComboBox()
        self._devices = MicStream.list_devices()
        for dev in self._devices:
            self.device_combo.addItem(dev["name"], dev["index"])
        device_row.addWidget(self.device_combo)
        layout.addLayout(device_row)

        self.waveform = WaveformWidget()
        layout.addWidget(self.waveform)

        self.count_label = QLabel("0")
        self.count_label.setAlignment(Qt.AlignCenter)
        font = self.count_label.font()
        font.setPointSize(48)
        font.setBold(True)
        self.count_label.setFont(font)
        layout.addWidget(self.count_label)

        stats_row = QHBoxLayout()
        self.jpm_label = QLabel("0 jumps/min")
        self.hz_label = QLabel("0.0 Hz")
        self.time_label = QLabel("0:00")
        for lbl in (self.jpm_label, self.hz_label, self.time_label):
            lbl.setAlignment(Qt.AlignCenter)
            stats_row.addWidget(lbl)
        layout.addLayout(stats_row)

        goal_row = QHBoxLayout()
        goal_row.addWidget(QLabel("Goal:"))
        self.goal_spin = QSpinBox()
        self.goal_spin.setRange(0, 10000)
        self.goal_spin.setValue(100)
        goal_row.addWidget(self.goal_spin)
        goal_row.addWidget(QLabel("jumps"))
        self.goal_progress = QProgressBar()
        goal_row.addWidget(self.goal_progress)
        layout.addLayout(goal_row)

        sens_row = QHBoxLayout()
        sens_row.addWidget(QLabel("Sensitivity:"))
        self.sens_slider = QSlider(Qt.Horizontal)
        self.sens_slider.setRange(15, 80)
        self.sens_slider.setValue(30)
        self.sens_slider.valueChanged.connect(
            lambda v: setattr(self.detector, "threshold_factor", v / 10.0)
        )
        sens_row.addWidget(self.sens_slider)
        self.sens_value = QLabel("3.0x")
        self.sens_slider.valueChanged.connect(lambda v: self.sens_value.setText(f"{v / 10.0:.1f}x"))
        sens_row.addWidget(self.sens_value)
        layout.addLayout(sens_row)

        btn_row = QHBoxLayout()
        self.start_btn = QPushButton("Start")
        self.start_btn.clicked.connect(self.toggle_session)
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.clicked.connect(self.reset)
        self.calib_btn = QPushButton("Calibrate (jump 10x)")
        self.calib_btn.clicked.connect(self.start_calibration)
        btn_row.addWidget(self.start_btn)
        btn_row.addWidget(self.reset_btn)
        btn_row.addWidget(self.calib_btn)
        layout.addLayout(btn_row)

        self.status_label = QLabel("Ready. Place the laptop near your jumping spot.")
        self.status_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.status_label)

        self.timer = QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self._tick)
        self.timer.start()

    def toggle_session(self) -> None:
        if self.running:
            self._stop()
        else:
            self._start()

    def _start(self) -> None:
        self.detector.reset()
        self.detector.threshold_factor = self.sens_slider.value() / 10.0
        self.waveform.clear()
        self.stream.device = self.device_combo.currentData()
        try:
            self.stream.start()
        except Exception as exc:
            QMessageBox.critical(self, "Microphone error", str(exc))
            return
        self.running = True
        self.started_at = time.monotonic()
        self.start_btn.setText("Stop")
        self.status_label.setText("Listening... jump!")

    def _stop(self) -> None:
        self.stream.stop()
        self.running = False
        self.start_btn.setText("Start")
        count = self.detector.count()
        self.status_label.setText(f"Session saved: {count} jumps.")

    def reset(self) -> None:
        if self.running:
            self._stop()
        self.detector.reset()
        self.waveform.clear()
        self.count_label.setText("0")
        self.jpm_label.setText("0 jumps/min")
        self.hz_label.setText("0.0 Hz")
        self.time_label.setText("0:00")
        self.goal_progress.setValue(0)
        self.status_label.setText("Ready. Place the laptop near your jumping spot.")

    def start_calibration(self) -> None:
        if self.running:
            self._stop()
        self.detector.reset()
        self.calibrating = True
        self.calibration_jumps = 0
        self.stream.device = self.device_combo.currentData()
        try:
            self.stream.start()
        except Exception as exc:
            QMessageBox.critical(self, "Microphone error", str(exc))
            self.calibrating = False
            return
        self.status_label.setText("Calibration: jump exactly 10 times, then wait 2 s.")

    def _tick(self) -> None:
        while True:
            chunk = self.chunk_queue.get(timeout=0.001)
            if chunk is None:
                break
            self.waveform.push(chunk)
            jumps = self.detector.process(chunk)
            if self.calibrating:
                self.calibration_jumps += len(jumps)
                if self.calibration_jumps >= 10:
                    self.calibrating = False
                    self.stream.stop()
                    factor = self.detector.threshold_factor
                    self.sens_slider.setValue(int(factor * 10))
                    self.status_label.setText(
                        f"Calibrated! Sensitivity set to {factor:.1f}x. Press Start."
                    )
            elif jumps:
                self.count_label.setText(str(self.detector.count()))

        if self.running and self.started_at is not None:
            elapsed = time.monotonic() - self.started_at
            minutes = int(elapsed // 60)
            seconds = int(elapsed % 60)
            self.time_label.setText(f"{minutes}:{seconds:02d}")
            self.jpm_label.setText(f"{self.detector.jumps_per_minute():.0f} jumps/min")
            self.hz_label.setText(f"{self.detector.frequency_hz():.2f} Hz")
            goal = self.goal_spin.value()
            if goal > 0:
                self.goal_progress.setValue(min(100, int(100 * self.detector.count() / goal)))
