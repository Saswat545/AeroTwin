"""Validate and normalize pitch-catch measurements from the OGW archive."""

import json
import re
from dataclasses import dataclass, replace
from hashlib import file_digest
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.signal import resample_poly

from .geometry import DAMAGE, SENSORS
from .signals import bandpass


@dataclass(frozen=True)
class Measurement:
    id: str
    label: str
    timestamp: str
    arm: int
    archive_index: int
    temperature: float
    fs: float
    frequency: float
    paths: np.ndarray
    waveform: np.ndarray

    def metadata(self):
        return dict(id=self.id, label=self.label, timestamp=self.timestamp,
                    acquisition_run=f"{self.label}/cycle-{self.arm // 2 + 1}",
                    arm=self.arm, archive_index=self.archive_index,
                    temperature_c=self.temperature, sampling_rate_hz=self.fs,
                    frequency_hz=self.frequency, path_count=len(self.paths),
                    damage_mm=DAMAGE.get(self.label))

    def filtered(self):
        return replace(self, waveform=bandpass(self.waveform, self.fs, self.frequency).astype("float32"))


def inspect(path: Path):
    result = {}
    with h5py.File(path, "r") as file:
        def visit(name, item):
            if isinstance(item, h5py.Dataset):
                result[name] = {"shape": list(item.shape), "dtype": str(item.dtype)}
        file.visititems(visit)
    return result


def read_hdf5(path: Path, entry: dict):
    with h5py.File(path, "r") as file:
        command = file["command/pitchcatch"]
        paths = np.asarray(command["channels"], dtype=int) + 1
        fs = float(np.asarray(command["sampling_frequency"]).item())
        frequency = float(np.asarray(command["signal_frequency"]).item())
        temperature = float(np.asarray(file["Temperature/values"]).mean())
        waveform = np.array(file["pitchcatch/catch"], dtype="float32")
    timestamp = path.parent.name
    if not re.fullmatch(r"\d{8}T\d{6}", timestamp):
        raise ValueError(f"Invalid acquisition timestamp in {path}")
    if paths.ndim != 2 or paths.shape[1] != 2 or waveform.ndim != 2 or len(paths) != len(waveform):
        raise ValueError(f"Unexpected OGW pitch-catch shapes in {path}: {paths.shape}, {waveform.shape}")
    if (not np.isfinite(waveform).all() or not np.isfinite([fs, frequency, temperature]).all()
            or fs <= 12 * frequency or frequency <= 0 or not np.isin(paths, list(SENSORS)).all()):
        raise ValueError(f"Invalid signal or metadata in {path}")
    unique_paths = np.unique(paths, axis=0)
    if len(unique_paths) != 66 or not np.all(unique_paths[:, 0] < unique_paths[:, 1]):
        raise ValueError(f"Expected one pitch-catch orientation per sensor pair in {path}")
    averaged = np.stack([waveform[np.all(paths == pair, axis=1)].mean(axis=0) for pair in unique_paths])
    samples = resample_poly(averaged, 1, 4, axis=-1)
    return Measurement(
        f"{entry['label']}-{timestamp}-{frequency / 1000:g}k", entry["label"], timestamp,
        entry["arm"], entry["archive_index"], temperature, fs / 4, frequency,
        unique_paths, samples.astype("float32"),
    )


def prepare(manifest: Path, output: Path):
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    if not entries:
        raise ValueError("Empty acquisition manifest")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".part")
    try:
        with pq.ParquetWriter(temporary, SCHEMA, compression="zstd") as writer:
            for entry in entries:
                path = manifest.parent / entry["member"]
                with path.open("rb") as handle:
                    if file_digest(handle, "sha256").hexdigest() != entry["sha256"]:
                        raise ValueError(f"SHA-256 mismatch in {path}")
                record = read_hdf5(path, entry)
                rows = []
                metadata = record.metadata()
                for (actuator, receiver), waveform in zip(record.paths, record.waveform, strict=True):
                    rows.append(dict(metadata, measurement_id=f"{record.id}-T{actuator}-T{receiver}",
                                     actuator_id=int(actuator), receiver_id=int(receiver), waveform=waveform))
                writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


SCHEMA = pa.schema([
    ("measurement_id", pa.string()), ("id", pa.string()), ("label", pa.string()),
    ("timestamp", pa.string()), ("acquisition_run", pa.string()), ("arm", pa.int8()),
    ("archive_index", pa.int16()), ("temperature_c", pa.float64()),
    ("sampling_rate_hz", pa.float64()), ("frequency_hz", pa.float64()),
    ("actuator_id", pa.int8()), ("receiver_id", pa.int8()), ("waveform", pa.list_(pa.float32())),
    ("damage_mm", pa.list_(pa.int16())),
])


def load(path: Path):
    parquet = pq.ParquetFile(path)
    for index in range(parquet.num_row_groups):
        table = parquet.read_row_group(index).combine_chunks()
        row = table.drop(["waveform"]).slice(0, 1).to_pylist()[0]
        waveforms = table["waveform"].chunk(0).values.to_numpy().reshape(len(table), -1)
        paths = np.column_stack([table["actuator_id"].to_numpy(), table["receiver_id"].to_numpy()])
        yield Measurement(row["id"], row["label"], row["timestamp"], row["arm"], row["archive_index"],
                          row["temperature_c"], row["sampling_rate_hz"], row["frequency_hz"], paths, waveforms)
