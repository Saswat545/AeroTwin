"""FastAPI service for locally trained AeroTwin models."""

import asyncio
import json
import logging
import os
import sqlite3
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, FiniteFloat
from starlette.concurrency import run_in_threadpool

from .data import load
from .geometry import SENSORS
from .model import perturb
from .replay import traces

LOG = logging.getLogger("uvicorn.error")
Sensor = Annotated[int, Field(ge=1, le=12)]


class Prediction(BaseModel):
    id: str = Field(min_length=1, max_length=100)
    model: str | None = Field(default=None, max_length=64)


class Inspection(Prediction):
    include_maps: bool = False


class Localization(Prediction):
    method: Literal["continuous", "coordinates", "known"] | None = None


class Signal(Prediction):
    actuator: Sensor = 1
    receiver: Sensor = 7


class Simulation(Prediction):
    snr_db: FiniteFloat | None = Field(default=None, ge=0, le=60)
    missing: list[Sensor] = Field(default_factory=list, max_length=12)
    seed: int = Field(default=42, ge=0, lt=2**32)


@dataclass
class State:
    records: dict
    models: dict
    benchmark: dict
    database: Path

    def get(self, id):
        if id not in self.records:
            raise HTTPException(404, "Acquisition unavailable")
        return self.records[id]

    def model(self, name):
        name = name or self.primary
        if name not in self.models:
            raise HTTPException(404, "Model unavailable")
        return self.models[name]

    @property
    def primary(self):
        return self.benchmark.get("primary_model", "AeroTwin")

    def history(self, event=None):
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute("CREATE TABLE IF NOT EXISTS inspections (id INTEGER PRIMARY KEY, result TEXT NOT NULL)")
            if event is not None:
                connection.execute("INSERT INTO inspections (result) VALUES (?)", (json.dumps(event),))
            rows = connection.execute("SELECT result FROM inspections ORDER BY id DESC LIMIT 12").fetchall()
            return [json.loads(row[0]) for row in rows]


def create_app(dataset: Path, directory: Path, frontend: Path):
    state = State({}, {}, {}, directory / "twin.sqlite3")

    @asynccontextmanager
    async def lifespan(_app):
        if dataset.is_file() and (directory / "model.joblib").is_file():
            records = sorted(load(dataset), key=lambda r: r.timestamp)
            state.records = {r.id: r for r in records}
            state.models = joblib.load(directory / "model.joblib")
            state.benchmark = json.loads((directory / "benchmark.json").read_text(encoding="utf-8"))
        LOG.info("AeroTwin loaded acquisitions=%d models=%d", len(state.records), len(state.models))
        yield

    app = FastAPI(title="AeroTwin", version="0.1.0", lifespan=lifespan)

    @app.get("/api/v1/health")
    def health():
        return {"status": "ok", "ready": bool(state.models), "acquisitions": len(state.records)}

    @app.get("/api/v1/datasets")
    def datasets():
        return [{"name": "Open Guided Waves #2", "doi": "10.6084/m9.figshare.c.4488089.v1",
                 "license": "CC0", "acquisitions": len(state.records), "sensors": SENSORS}]

    @app.get("/api/v1/measurements")
    def measurements(label: str | None = None, limit: int = Query(100, ge=1, le=1000)):
        return [r.metadata() for r in state.records.values() if label is None or r.label == label][:limit]

    @app.get("/api/v1/measurements/{id}")
    def detail(id: str):
        record = state.get(id)
        return dict(record.metadata(), paths=record.paths.tolist())

    @app.post("/api/v1/signals/process")
    def process(request: Signal):
        try:
            return traces(state.get(request.id), state.model(request.model), request.actuator, request.receiver)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/v1/predict")
    def predict(request: Inspection):
        event = state.model(request.model).diagnose(state.get(request.id), mapping=request.include_maps)
        event["model"] = request.model or state.primary
        state.history({key: value for key, value in event.items()
                       if key not in ("map", "known_site_map", "coordinate_map")})
        return event

    @app.post("/api/v1/localize")
    def localize(request: Localization):
        result = state.model(request.model).diagnose(state.get(request.id))
        fields = {"continuous": "map", "coordinates": "coordinate_map", "known": "known_site_map"}
        if request.method is None:
            return result.get("coordinate_map", result["map"])
        field = fields[request.method]
        if field not in result:
            raise HTTPException(422, "This method has no map for the selected model or acquisition")
        return result[field]

    @app.post("/api/v1/simulate")
    def simulate(request: Simulation):
        record = perturb(state.get(request.id), request.snr_db, tuple(set(request.missing)), request.seed)
        return state.model(request.model).diagnose(record)

    @app.get("/api/v1/models")
    def models():
        return [dict(name=name, compensation=model.mode, physics_guidance=model.physics,
                     frequency_hz=model.frequency) for name, model in state.models.items()]

    @app.get("/api/v1/benchmarks")
    def benchmarks():
        return state.benchmark

    @app.get("/api/v1/twin/state")
    def twin():
        history = state.history()
        return {"sensors": SENSORS, "panel_mm": [500, 500, 2], "latest": next(iter(history), None),
                "history": history}

    @app.websocket("/ws/replay")
    async def replay(socket: WebSocket, start: int = 0, limit: int = 96):
        await socket.accept()
        if start < 0 or not 1 <= limit <= 1000:
            await socket.close(code=1008)
            return
        if not state.models:
            await socket.close(code=1013)
            return
        try:
            for record in list(state.records.values())[start:start + limit]:
                event = await run_in_threadpool(state.model(None).diagnose, record)
                await socket.send_json(event)
                await asyncio.sleep(1)
            await socket.close()
        except WebSocketDisconnect:
            return

    @app.get("/{path:path}", include_in_schema=False)
    def assets(path: str):
        if path.startswith(("api/", "ws/")):
            raise HTTPException(404)
        candidate = (frontend / path).resolve()
        if not candidate.is_relative_to(frontend.resolve()):
            raise HTTPException(404)
        if candidate.is_file():
            return FileResponse(candidate)
        if not Path(path).suffix and (frontend / "index.html").is_file():
            return FileResponse(frontend / "index.html")
        raise HTTPException(404, "Frontend bundle unavailable")

    return app


app = create_app(Path(os.getenv("AEROTWIN_DATASET", "data/processed/ogw2.parquet")),
                 Path(os.getenv("AEROTWIN_ARTIFACTS", "artifacts/local")),
                 Path(os.getenv("AEROTWIN_FRONTEND", "frontend/dist")))
