# jump-rope

Desktop app that uses your microphone to count jump-rope jumps and measure jump frequency during training.

## How it works

The app listens to the microphone, isolates the low-frequency thump of the rope hitting the floor, and counts each impact as one jump. From the impact timestamps it derives total jumps, jumps per minute, and jump frequency (Hz).

## Stack

- Python 3.10+
- PySide6 (desktop UI)
- sounddevice + numpy + scipy (audio capture and analysis)

## Run

```bash
pip install -r requirements.txt
python main.py
```

## Test

```bash
python -m pytest tests/
```
