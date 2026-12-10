<img src="frontend/public/mark.svg" width="64" height="64" alt="AeroTwin logo">

# AeroTwin

AeroTwin uses ultrasonic measurements to locate simulated damage on a carbon-fibre plate. Its browser workstation lets you inspect the original signals, compare spatial estimates, and see when a detector abstains as temperature or sensor availability changes.

[Open the workstation](https://saswat545.github.io/AeroTwin/) · [Watch the recorded demo](https://raw.githubusercontent.com/Saswat545/AeroTwin/main/docs/aerotwin-demo.mp4) · [Read the research protocol](research/v2_protocol.md)

[![AeroTwin workstation and measured plate map. Select to watch the demo.](frontend/public/preview.png)](https://raw.githubusercontent.com/Saswat545/AeroTwin/main/docs/aerotwin-demo.mp4)

## What the measurements show

V2 pins 285 acquisitions at 40 kHz from one plate instrumented with 12 transducers. The cooling evaluation contains 46 acquisitions, including 37 damaged observations across four sites represented in training.

| On the cooling holdout | Result |
| --- | ---: |
| Coordinate regression, mean position error | **20.6 mm** |
| V1 RAPID, same damaged observations | 151.5 mm |
| Positions estimated within 50 mm | 36 / 37 |
| Binary detector AUROC | 0.913 |
| Prediction sets containing the true label | 46 / 46 |
| Accepted decisions | 27 / 46 |
| Errors among accepted decisions | 0 / 27 |

Holding out an entire site raised mean localization error to **121.5–357.4 mm**. Coverage fell to **60.8%** at high temperatures and **79.2%** in the second healthy cycle. These experiments quantify how strongly the results depend on location and environment. [All V2 results](research/v2_results.md) · [Machine-readable benchmark](frontend/public/replay/benchmark.json)

## How AeroTwin works

```mermaid
flowchart LR
    A["OGW2 HDF5 acquisitions"] --> B["Checksum verification and Parquet storage"]
    B --> C["Temperature-conditioned reference and path features"]
    C --> D["Logistic detector and conformal sets"]
    C --> E["Ridge coordinate estimate"]
    D --> F["Benchmark and replay export"]
    E --> F
    F --> G["Static workstation on GitHub Pages"]
    B --> H["FastAPI local service"]
    H --> I["Interactive workstation with custom perturbations"]
```

| Layer | Implementation |
| --- | --- |
| Data and signal processing | Python, HDF5, Parquet, NumPy and SciPy |
| Models and calibration | scikit-learn, coordinate regression and class-conditional conformal sets |
| Local service | FastAPI, WebSocket replay and SQLite inspection history |
| Browser | React, TypeScript, Vite and Canvas signal plots |
| Delivery and verification | GitHub Pages, Docker, pytest and Playwright |

## Run the bundled workstation

Requires Node.js 22. This mode replays six precomputed experimental acquisitions and three fixed perturbations.

```sh
cd frontend
npm ci
npm run build
npm run preview
```

Open the URL printed by Vite.

## Reproduce the full local pilot

Requires Python 3.11 and about 2 GB for the selected raw HDF5 files and processed data. The downloader uses ZIP64 byte ranges and verifies each member. The [manifest](data/manifests/ogw2-40khz.json) records file IDs, CRCs and SHA-256 hashes. The default eight acquisitions per thermal arm reproduce the bundled experiment.

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -c configs/research-constraints.txt -e ".[dev,onnx]"
python -m pip install "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
aerotwin download
aerotwin prepare
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
aerotwin experiment --onnx --neural
aerotwin export
npm --prefix frontend ci
npm --prefix frontend run build
aerotwin serve
```

Open [the local workstation](http://127.0.0.1:8000) or [the OpenAPI explorer](http://127.0.0.1:8000/docs). The service uses locally trained models, all ingested acquisitions and 66 selectable paths. It supports custom perturbations, WebSocket replay and SQLite inspection history. Keep the locally generated registry with its matching Parquet dataset.

The core V1 experiment also runs with just `pip install -e .` and `aerotwin experiment`. Append `--tracking-uri sqlite:///mlflow.sqlite3` after installing `.[tracking]` to record the run and register the physics-guided logistic pipeline in MLflow. The optional V1 CNN comparisons and ONNX logistic export are produced by the benchmark.

## Reproduce the V2 comparison

First run the V1 download, preparation and experiment above to produce the published baselines. V2 adds a denser 40 kHz sample and reuses the downloaded V1 files. The raw V2 subset is about 4 GB. The localization comparison reports known-site recognition and full-plate search separately.

```powershell
aerotwin download --from-manifest data/manifests/ogw2-v2.json --manifest-name ogw2-v2.json
aerotwin prepare --manifest data/raw/ogw2-v2.json --dataset data/processed/ogw2-v2.parquet
aerotwin experiment-v2
aerotwin export --dataset data/processed/ogw2-v2.parquet --artifacts artifacts/local/v2
npm --prefix frontend run build
$env:AEROTWIN_DATASET = "data/processed/ogw2-v2.parquet"
$env:AEROTWIN_ARTIFACTS = "artifacts/local/v2"
aerotwin serve
```

The [V2 manifest](data/manifests/ogw2-v2.json) pins the released HDF5 members and checksums. The [V2 protocol](research/v2_protocol.md) documents the held-out sets, temperature guards and coverage interpretation. The historical [V1 report](research/results/v1-benchmark.json) preserves the original comparisons.

## Verification and container

```sh
pytest -q
cd frontend
npx playwright install chromium
npm test
```

With Docker and Compose installed, run `docker compose up --build` from the repository root. The Compose mounts pick up the prepared Parquet dataset and experiment artifacts if present.

## Repository map

| Path | Contents |
| --- | --- |
| `src/aerotwin` | Ingestion, signal processing, evaluation, mapping, replay and API |
| `frontend` | React workstation and experimental replay bundle |
| `configs` | Documented experiment parameters |
| `data/manifests` | Source provenance and inspected HDF5 schema |
| `notebooks` | Analysis walkthroughs for the measured dataset |
| `research` | Related work, methodology, protocol, citations and paper |
| `tests` | Validation contracts and optional real-data integration test |

MIT software license. Derived replay signals come from the CC0 Open Guided Waves #2 release. [Data collection and license](https://doi.org/10.6084/m9.figshare.c.4488089.v1)
