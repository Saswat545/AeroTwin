"""Serialize measured signals and diagnoses for the API and portable replay."""

import json
from pathlib import Path

import numpy as np
from scipy import signal

from .data import Measurement
from .geometry import SENSORS
from .model import perturb


def traces(record: Measurement, detector, actuator: int, receiver: int):
    matches = np.flatnonzero(np.all(record.paths == (actuator, receiver), axis=1))
    if not len(matches):
        raise ValueError("Choose an available actuator-to-receiver path")
    idx = matches[0]
    filtered = record.filtered()
    reference = detector.reference.expected(filtered.waveform, record.temperature, record.fs, detector.mode)[idx]
    observed = filtered.waveform[idx]
    residual = observed - reference
    size = len(observed)
    # At least ~6 samples per carrier cycle in the preview.
    step = max(1, min(size // 420, int(record.fs / (6 * record.frequency))))
    indices = np.arange(0, size, step)
    freq = np.fft.rfftfreq(size, 1 / record.fs)
    fft = np.abs(np.fft.rfft(observed)) * 2 / size
    display = freq <= record.frequency * 2
    f, t, stft = signal.stft(observed, fs=record.fs, nperseg=256, noverlap=192)
    stft_band = f <= record.frequency * 2
    def sample(wave):
        return wave[indices].round(8).astype(float).tolist()
    return dict(actuator=actuator, receiver=receiver, time_us=(indices / record.fs * 1e6).round(3).tolist(),
                raw=sample(record.waveform[idx]), filtered=sample(observed), reference=sample(reference),
                fixed_reference=sample(detector.reference.waveforms[0, idx]),
                residual=sample(residual), envelope=sample(np.abs(signal.hilbert(observed))),
                frequency_khz=(freq[display] / 1000).round(3).tolist(),
                spectrum=fft[display].round(8).tolist(),
                stft={"frequency_khz": (f[stft_band] / 1000).round(3).tolist(), "time_us": (t * 1e6).round(3).tolist(),
                      "magnitude": np.abs(stft[stft_band]).round(7).astype(float).tolist()})


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


def export(records, registry, benchmark, output):
    output.mkdir(parents=True, exist_ok=True)
    primary = benchmark.get("primary_model", "AeroTwin")
    detector = registry[primary]
    lookup = {r.id: r for r in records}
    replay_partitions = benchmark.get("replay_partitions", benchmark["partitions"])
    matched = replay_partitions["test"]
    selected = []
    for label in benchmark["labels"]:
        candidates = [r for r in matched if r["label"] == label]
        selected.append(lookup[candidates[len(candidates) // 2]["id"]])
    hottest = max(replay_partitions["hot"], key=lambda r: r["temperature_c"], default=None)
    if hottest:
        selected.append(lookup[hottest["id"]])
    selected.sort(key=lambda r: r.timestamp)
    write_json(output / "index.json", {"dataset": benchmark["source"], "sensors": SENSORS,
                                     "measurements": [r.metadata() for r in selected],
                                     "models": list(registry), "primary_model": primary})
    write_json(output / "benchmark.json", benchmark)
    for record in selected:
        diagnosis = detector.diagnose(record)
        scenarios = {
            "Noise 10 dB": detector.diagnose(perturb(record, snr=10, seed=42)),
            "Dropout 3": detector.diagnose(perturb(record, missing=(1, 4, 8))),
            "Dropout 6": detector.diagnose(perturb(record, missing=(1, 3, 5, 7, 9, 11))),
        }
        paths = [(int(a), int(b)) for a, b in record.paths if a <= 6 < b and (a + b) % 2 == 0]
        write_json(output / f"{record.id}.json", {
            "diagnosis": diagnosis, "scenarios": scenarios,
            "models": {name: model.diagnose(record, mapping=False) for name, model in registry.items()},
            "traces": [traces(record, detector, *path) for path in paths],
        })
