import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient

from aerotwin.api import create_app
from aerotwin.data import Measurement, load, prepare
from aerotwin.experiment import partition
from aerotwin.geometry import SENSORS, rapid
from aerotwin.model import LABELS, conformal_quantile, perturb
from aerotwin.signals import Reference, lag_samples, shift_rows


def path_array():
    return np.array([(a, b) for a in SENSORS for b in SENSORS if a < b])


def test_hdf5_checksum_and_parquet_roundtrip(tmp_path):
    from hashlib import sha256
    member = "study/20200101T015959/pc_f40kHz.h5"
    h5 = tmp_path / member
    h5.parent.mkdir(parents=True)
    with h5py.File(h5, "w") as file:
        group = file.create_group("command/pitchcatch")
        group["channels"] = path_array() - 1
        group["sampling_frequency"] = [10_000_000]
        group["signal_frequency"] = [40_000]
        file["Temperature/values"] = [37, 39]
        file["pitchcatch/catch"] = np.ones((66, 512))
    row = dict(member=member, sha256=sha256(h5.read_bytes()).hexdigest(),
               label="D12", arm=1, archive_index=80)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([row]))
    dataset = tmp_path / "output.parquet"
    prepare(manifest, dataset)
    record, = load(dataset)
    assert record.temperature == 38
    assert record.fs == 2_500_000
    assert record.metadata()["damage_mm"] == (195, 330)
    assert record.waveform.shape == (66, 128)
    np.testing.assert_array_equal(record.paths, path_array())
    row["sha256"] = "bad"
    manifest.write_text(json.dumps([row]))
    with pytest.raises(ValueError, match="SHA-256"):
        prepare(manifest, dataset)
    assert dataset.exists()


def test_lag_alignment_regression_and_perturbation():
    impulse = np.zeros((1, 128))
    impulse[:, 25] = 1
    delayed = shift_rows(impulse, [6])
    assert lag_samples(delayed, impulse, 12).tolist() == [6]
    reference = Reference.fit([20, 40], np.stack([impulse, 3 * impulse]))
    np.testing.assert_allclose(reference.expected(impulse, 30, 2_500_000, "regression"), 2 * impulse)
    paths = path_array()
    sample = Measurement("demo", "Undamaged", "20200101T000000", 0, 0, 30, 2_500_000, 40_000,
                         paths, np.tile(impulse, (len(paths), 1)))
    noisy = perturb(sample, snr=10, missing=(1,), seed=12)
    assert np.count_nonzero(np.linalg.norm(noisy.waveform, axis=1)) == 55
    retained = (paths[:, 0] != 1) & (paths[:, 1] != 1)
    power = np.sum(sample.waveform[retained] ** 2)
    noise = np.sum((noisy.waveform[retained] - sample.waveform[retained]) ** 2)
    assert 10 * np.log10(power / noise) == pytest.approx(10)


def test_partition_and_finite_sample_threshold():
    records = [Measurement(f"{label}-{arm}-{i}", label, "20200101T000000", arm, i,
                           25 + i * 5, 2_500_000, 40_000, path_array(), np.empty((0, 0)))
               for label in LABELS for arm in range(4 if label == "Undamaged" else 2)
               for i in range(8)]
    parts = partition(records, 52)
    assignments = [r.id for split in parts.values() for r in split]
    assert len(assignments) == len(set(assignments)) == len(records)
    assert all(row.temperature <= 52 and row.arm == 0 for row in parts["train"])
    assert all(row.arm == 1 for row in parts["test"])
    assert all(row.arm > 1 for row in parts["second_healthy_cycle"])
    assert conformal_quantile([.3, .4], .1) == 1
    assert conformal_quantile(np.arange(10) / 10, .1) == pytest.approx(.9)


def test_rapid_has_bounded_intensity_and_missing_paths():
    paths = path_array()
    result = rapid(paths, np.linspace(0, 1, len(paths)))
    assert np.array(result["intensity"]).shape == (51, 51)
    assert np.max(result["intensity"]) == pytest.approx(1)
    assert rapid(paths[:0], np.array([]))["peak_mm"] is None


def test_api_empty_deployment(tmp_path):
    app = create_app(tmp_path / "missing.parquet", tmp_path, tmp_path)
    with TestClient(app) as client:
        assert client.get("/api/v1/health").json() == {"status": "ok", "ready": False, "acquisitions": 0}
        assert client.post("/api/v1/simulate", json={"id": "anything", "missing": [13]}).status_code == 422
        assert client.get("/api/v1/measurements/unknown").status_code == 404
        assert client.get("/api/v1/twin/state").json()["latest"] is None


def test_api_real_experiment(tmp_path):
    dataset = Path("data/processed/ogw2.parquet")
    out = Path("artifacts/local")
    if not dataset.exists() or not (out / "model.joblib").exists():
        pytest.skip("Local OGW benchmark artifacts absent")
    # Use a temporary event database across the real-data endpoint checks.
    for item in ("model.joblib", "benchmark.json"):
        (tmp_path / item).write_bytes((out / item).read_bytes())
    with TestClient(create_app(dataset, tmp_path, tmp_path)) as client:
        rows = client.get("/api/v1/measurements").json()
        id = rows[0]["id"]
        assert len(rows) == 96
        assert client.post("/api/v1/predict", json={"id": id}).status_code == 200
        assert client.get("/api/v1/twin/state").json()["latest"]["id"] == id
        assert len(client.post("/api/v1/localize", json={"id": id}).json()["intensity"]) == 51
        trace = client.post("/api/v1/signals/process", json={"id": id}).json()
        assert len(trace["time_us"]) == len(trace["reference"]) > 300
        dropped = client.post("/api/v1/simulate", json={"id": id, "missing": [1, 2, 3, 4, 5, 6]}).json()
        assert dropped["active_paths"] == 15 and dropped["status"] == "Insufficient evidence"
        with client.websocket_connect("/ws/replay?limit=1") as socket:
            assert socket.receive_json()["id"] == id
