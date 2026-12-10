"""Dataset, experiment, replay and service commands."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog="aerotwin")
    sub = parser.add_subparsers(dest="command", required=True)
    acquire = sub.add_parser("download", help="Download a stratified real OGW #2 subset")
    acquire.add_argument("--raw", type=Path, default=Path("data/raw"))
    acquire.add_argument("--per-arm", type=int, default=8)
    acquire.add_argument("--frequency", type=int, default=40)
    acquire.add_argument("--workers", type=int, default=8)
    acquire.add_argument("--manifest-name", default="manifest.json")
    acquire.add_argument("--from-manifest", type=Path,
                         help="Download and verify exactly the pinned source members")
    verify = sub.add_parser("inspect", help="Print an HDF5 schema")
    verify.add_argument("file", type=Path)
    ingest = sub.add_parser("prepare", help="Verify checksums and convert HDF5 to Parquet")
    ingest.add_argument("--manifest", type=Path, default=Path("data/raw/manifest.json"))
    ingest.add_argument("--dataset", type=Path, default=Path("data/processed/ogw2.parquet"))
    run = sub.add_parser("experiment", help="Fit and evaluate the research models")
    run.add_argument("--config", type=Path, default=Path("configs/experiment.json"))
    run.add_argument("--tracking-uri")
    run.add_argument("--onnx", action="store_true")
    run.add_argument("--neural", action="store_true")
    v2 = sub.add_parser("experiment-v2", help="Compare V2 with both published V1 baselines")
    v2.add_argument("--config", type=Path, default=Path("configs/experiment-v2.json"))
    v2.add_argument("--dataset", type=Path, default=Path("data/processed/ogw2-v2.parquet"))
    v2.add_argument("--legacy-dataset", type=Path, default=Path("data/processed/ogw2.parquet"))
    v2.add_argument("--legacy-models", type=Path, default=Path("artifacts/local/model.joblib"))
    v2.add_argument("--artifacts", type=Path, default=Path("artifacts/local/v2"))
    replay = sub.add_parser("export", help="Generate the portable experimental replay")
    replay.add_argument("--output", type=Path, default=Path("frontend/public/replay"))
    for command in (run, replay):
        command.add_argument("--dataset", type=Path, default=Path("data/processed/ogw2.parquet"))
        command.add_argument("--artifacts", type=Path, default=Path("artifacts/local"))
    serve = sub.add_parser("serve", help="Start the local API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "download":
        from .archives import download
        print(download(args.raw, args.per_arm, args.frequency, args.workers, args.manifest_name, args.from_manifest))
    elif args.command == "inspect":
        from .data import inspect
        print(json.dumps(inspect(args.file), indent=2))
    elif args.command == "prepare":
        from .data import prepare
        prepare(args.manifest, args.dataset)
    elif args.command == "experiment":
        from .experiment import experiment
        experiment(args.dataset, json.loads(args.config.read_text(encoding="utf-8")),
                   args.artifacts, args.tracking_uri, args.onnx, args.neural)
    elif args.command == "experiment-v2":
        from .benchmark_v2 import benchmark
        benchmark(args.dataset, args.legacy_dataset, args.legacy_models,
                  json.loads(args.config.read_text(encoding="utf-8")), args.artifacts)
    elif args.command == "export":
        import joblib
        from .data import load
        from .replay import export
        export(load(args.dataset), joblib.load(args.artifacts / "model.joblib"),
               json.loads((args.artifacts / "benchmark.json").read_text(encoding="utf-8")), args.output)
    elif args.command == "serve":
        import uvicorn
        uvicorn.run("aerotwin.api:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
