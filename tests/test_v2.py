import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from aerotwin.api import create_app
from aerotwin.archives import RangeFile, download
from aerotwin.benchmark_v2 import localization_table, reserve_cooling_calibration, split_v2
from aerotwin.data import Measurement
from aerotwin.geometry import DAMAGE, SENSORS, rapid
from aerotwin.model import LABELS
from aerotwin.signals import Reference
from aerotwin.v2 import DetectorV2, calibrate


def test_expanded_split_separates_warming_roles_and_holds_out_cooling():
    config = json.loads(Path("configs/experiment-v2.json").read_text())
    rows = [Measurement(f"{label}-{arm}-{i}", label, "20190101T123456", arm, i, 20 + i / 2,
                        2_500_000, 40_000, np.empty((0, 2)), np.empty((0, 0)))
            for label in LABELS for arm in range(4 if label == "Undamaged" else 2) for i in range(80)]
    parts = split_v2(rows, config)
    ids = [r.id for batch in parts.values() for r in batch]
    assert len(set(ids)) == len(ids) == len(rows)
    assert all(r.arm == 0 and r.archive_index % 16 in config["calibration_slots"] for r in parts["calibration"])
    assert all(r.arm == 0 and r.archive_index % 16 in config["fit_slots"] for r in parts["train"])
    assert all(r.arm == 1 and r.temperature <= 52 for r in parts["test"])
    assert all(r.arm >= 2 for r in parts["second_healthy_cycle"])
    with pytest.raises(ValueError, match="Duplicate acquisition"):
        split_v2(rows + rows[:1], config)


def test_normalized_rapid_keeps_uniform_indicators_flat_under_path_dropout():
    paths = np.array([(a, b) for a in SENSORS for b in SENSORS if a < b and 2 not in (a, b)])
    image = rapid(paths, np.ones(len(paths)), reliability=np.linspace(.4, .9, len(paths)))
    intensity = np.asarray(image["intensity"])
    assert np.any(intensity == 0) and np.any(intensity > 0)
    np.testing.assert_allclose(intensity[intensity > 0], 1)
    sparse = rapid(paths[:2], np.ones(2), reliability=np.ones(2))
    assert sparse["peak_mm"] is None


def test_cooling_calibration_never_uses_published_test_rows():
    from types import SimpleNamespace

    rows = [SimpleNamespace(id=f"{label}-{i}", label=label, archive_index=i)
            for label in LABELS for i in range(18)]
    published = {f"{label}-{i}" for label in LABELS for i in range(0, 18, 3)}
    calibration, test = reserve_cooling_calibration(rows, published, 9)
    assert {r.id for r in calibration}.isdisjoint(published)
    assert published <= {r.id for r in test}
    assert {r.id for r in calibration}.isdisjoint(r.id for r in test)
    assert len(calibration) == len(test) == 45


def test_interpolation_clamps_to_healthy_temperature_range():
    thermal = Reference.fit([40, 20], np.array([[[3.0]], [[1.0]]]))
    assert thermal.expected(None, 30, None, "interpolated").item() == 2
    assert thermal.expected(None, 10, None, "interpolated").item() == 1
    assert thermal.expected(None, 50, None, "interpolated").item() == 3


def test_outcome_specific_thresholds_and_small_calibration_fallback(monkeypatch):
    from types import SimpleNamespace
    from aerotwin import v2

    records = [SimpleNamespace(label=label, p=p) for label, p in
               [(LABELS[0], p) for p in np.linspace(.1, .5, 9)] + [("D04", p) for p in np.linspace(.6, .9, 12)]]
    model = SimpleNamespace(reference=None, observe=lambda record: record,
                            probability=lambda signature, _: signature.p)
    monkeypatch.setattr(v2, "path_signatures", lambda record, _: (record, True))
    counts = calibrate(model, records, .1)
    assert counts == {"healthy": 9, "damage": 12}
    assert model.thresholds["healthy"] == .5
    assert model.thresholds["damage"] == pytest.approx(.4)
    assert DetectorV2.prediction_set(model, .45) == ["healthy"]
    assert DetectorV2.prediction_set(model, .75) == ["damage"]
    calibrate(model, records[1:], .1)
    assert model.thresholds["healthy"] == 1


def test_localization_keeps_missing_predictions_in_target_fraction():
    from types import SimpleNamespace

    rows = [SimpleNamespace(id=str(i), label="D04") for i in range(2)]
    scores = localization_table(rows, [{"map": {"peak_mm": DAMAGE["D04"]}}, {}], "map")
    assert scores["localized"] == 1
    assert scores["n"] == 2
    assert scores["mean_mm"] == 0
    assert scores["fraction_within_50_mm"] == .5


def test_range_reader_reuses_archive_tail(monkeypatch):
    raw = bytes(i % 127 for i in range(900_010))
    reader = RangeFile(1, len(raw))
    calls = []

    def fetch(start, length):
        calls.append(start)
        reader.start, reader.buffer = start, raw[start:start + length]

    monkeypatch.setattr(reader, "prefetch", fetch)
    assert reader.seek(-22, 2) == len(raw) - 22
    assert reader.read(22) == raw[-22:]
    reader.seek(-500_000, 2)
    assert reader.read(17) == raw[-500_000:-499_983]
    assert len(calls) == 1
    reader.seek(15)
    assert reader.read(18) == raw[15:33]


def test_archive_download_respects_pinned_member_and_checksum(tmp_path, monkeypatch):
    from aerotwin import archives

    payload = BytesIO()
    name = "study/20190101T000000/pc_f40kHz.h5"
    with ZipFile(payload, "w") as archive:
        for i in range(322):
            archive.writestr(f"study/20190101T{i:06}/pc_f40kHz.h5", b"example")
        crc = f"{archive.getinfo(name).CRC:08x}"
    raw = payload.getvalue()

    def open_fixture(_label, _directory=None):
        handle = BytesIO(raw)
        handle.start, handle.buffer = 0, raw
        return ZipFile(handle)

    monkeypatch.setattr(archives, "ARCHIVES", {"Undamaged": (1, len(raw))})
    monkeypatch.setattr(archives, "open_archive", open_fixture)
    row = dict(label="Undamaged", member=name, arm=0, archive_index=0, file_id=1, crc32=crc,
               sha256=sha256(b"example").hexdigest())
    pinned = tmp_path / "pinned.json"
    pinned.write_text(json.dumps([row]))
    result = download(tmp_path / "raw", locked_manifest=pinned, workers=2)
    assert json.loads(result.read_text()) == [row]
    assert list((tmp_path / "raw").rglob("*.h5")) == [tmp_path / "raw" / name]
    pinned.write_text(json.dumps([dict(row, sha256="broken")]))
    with pytest.raises(ValueError, match="Pinned checksum"):
        download(tmp_path / "raw", locked_manifest=pinned, workers=2)


def test_v2_measurement_service_selects_localization_method(tmp_path):
    dataset = Path("data/processed/ogw2-v2.parquet")
    artifacts = Path("artifacts/local/v2")
    if not dataset.exists() or not (artifacts / "model.joblib").exists():
        pytest.skip("Local V2 artifacts absent")
    for name in ("model.joblib", "benchmark.json"):
        (tmp_path / name).write_bytes((artifacts / name).read_bytes())
    with TestClient(create_app(dataset, tmp_path, tmp_path)) as client:
        first = client.get("/api/v1/measurements?label=D12&limit=1").json()[0]["id"]
        default = client.post("/api/v1/localize", json={"id": first})
        assert default.json()["method"] == "coordinate regression"
        rapid_result = client.post("/api/v1/localize", json={"id": first, "method": "continuous"})
        assert rapid_result.json()["method"] == "continuous"
        result = client.post("/api/v1/predict", json={"id": first, "include_maps": True}).json()
        assert result["model"] == "AeroTwin V2"
        assert result["known_site_map"]["method"] == "known sites"
        assert "known_site_map" not in client.get("/api/v1/twin/state").json()["latest"]
