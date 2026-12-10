# AeroTwin

AeroTwin is a CPU-first research prototype for ultrasonic guided-wave monitoring of a composite plate. It moves measured Open Guided Waves #2 records through a reproducible signal and model pipeline, then replays them in a digital twin workstation.

- [Open the experimental workstation](https://saswat545.github.io/AeroTwin/)
- [Read the research manuscript](research/paper/manuscript.md)
- [Inspect the benchmark and split assignments](frontend/public/replay/benchmark.json)
- [Watch the demonstration](docs/aerotwin-demo.mp4)

## Results

The checked-in release uses 96 acquisitions at 40 kHz, with 66 paths per acquisition. In the 30-acquisition cooling test, the AeroTwin ensemble reached **0.958 binary AUROC**, **0.850 macro-F1**, **80% binary prediction-set coverage**, and **149 mm mean localization error**. Fixed-reference logistic regression reached 1.000 AUROC on that split. The ensemble abstained on all 20 held-out hot acquisitions. Its false-positive rate at the raw 0.5 damage threshold was 100% on the 16 acquisitions in the second healthy cycle.

The dataset contains one CFRP plate and one temperature cycle per reference damage position. Warming and cooling arms share an experimental cycle. [Dataset and limits](research/experiment_protocol.md)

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

The core experiment also runs with just `pip install -e .` and `aerotwin experiment`. Append `--tracking-uri sqlite:///mlflow.sqlite3` after installing `.[tracking]` to record the run and register the physics-guided logistic pipeline in MLflow. The CPU model service and portable workstation load the classical ensemble. The optional CNN comparisons and ONNX logistic export are produced by the benchmark.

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
