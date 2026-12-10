"""Reproduce the within-cycle and shifted-condition OGW pilot."""

import json
import time
from itertools import groupby
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score

from .data import load
from .geometry import DAMAGE, SENSORS, rapid
from .model import (LABELS, VARIANTS, build_estimator, conformal_quantile, extract,
                    fit_reference, perturb, train)


def partition(records, high_temperature):
    parts = {key: [] for key in ("train", "calibration", "test", "hot", "second_healthy_cycle")}
    for (_, arm), group in groupby(sorted(records, key=lambda r: (r.label, r.arm, r.archive_index)),
                                   key=lambda r: (r.label, r.arm)):
        in_range_index = 0
        for record in group:
            if arm > 1:
                part = "second_healthy_cycle"
            elif record.temperature > high_temperature:
                part = "hot"
            elif arm == 1:
                part = "test"
            else:
                part = "calibration" if in_range_index % 3 == 1 else "train"
                in_range_index += 1
            parts[part].append(record)
    if any({r.label for r in parts[key]} != set(LABELS) for key in ("train", "calibration", "test")):
        raise ValueError("The pilot requires all five labels in train, calibration, and test")
    return parts


def classification(labels, probabilities):
    codes = np.array([LABELS.index(label) for label in labels])
    predicted = probabilities.argmax(axis=1)
    binary = codes != 0
    damage = 1 - probabilities[:, 0]
    guess = damage >= 0.5
    ece = 0.0
    bins = np.minimum((damage * 10).astype(int), 9)
    for group in np.unique(bins):
        mask = bins == group
        ece += mask.mean() * abs(damage[mask].mean() - binary[mask].mean())
    return dict(n=len(labels), auroc=float(roc_auc_score(binary, damage)) if 0 < binary.sum() < len(binary) else None,
                auprc=float(average_precision_score(binary, damage)) if binary.any() else None,
                macro_f1=float(f1_score(codes, predicted, labels=np.unique(codes), average="macro", zero_division=0)),
                fnr=float((~guess[binary]).mean()) if binary.any() else None,
                fpr=float(guess[~binary].mean()) if (~binary).any() else None,
                ece=float(ece), brier=float(np.mean((damage - binary)**2)),
                confusion_matrix=confusion_matrix(codes, predicted, labels=range(len(LABELS))).tolist())


def evaluate_records(records, detector):
    results = [detector.diagnose(record, mapping=False) for record in records]
    return score_diagnoses(records, results)


def score_diagnoses(records, results):
    probabilities = np.array([list(r["class_probabilities"].values()) for r in results])
    labels = [r.label for r in records]
    metrics = classification(labels, probabilities)
    covered = np.array(["healthy" if label == "Undamaged" else "damage" for label in labels])
    contains = np.array([truth in r["prediction_set"] for truth, r in zip(covered, results, strict=True)])
    accepted = np.array([r["status"] != "Insufficient evidence" for r in results])
    errors = (1 - probabilities[:, 0] >= 0.5) != (covered == "damage")
    accepted_errors = np.array([r["status"] != "No damage detected" for r in results]) != (covered == "damage")
    order = np.argsort(-np.max(np.column_stack((probabilities[:, 0], 1 - probabilities[:, 0])), axis=1))
    risks = [{"coverage": (i + 1) / len(records), "risk": float(rate)}
             for i, rate in enumerate(np.cumsum(errors[order]) / np.arange(1, len(records) + 1))]
    return dict(metrics, conformal_coverage=float(np.mean(contains)),
                covered=int(contains.sum()),
                mean_set_size=float(np.mean([len(r["prediction_set"]) for r in results])),
                coverage_by_outcome={name: {"n": int((covered == name).sum()),
                                            "covered": int(contains[covered == name].sum())}
                                     for name in ("healthy", "damage")},
                acceptance=float(accepted.mean()),
                selective_error=float(accepted_errors[accepted].mean()) if accepted.any() else None,
                risk_coverage=risks)


def fixed_panel_interval(records, probabilities, seed):
    """Stratified adjacent-pair bootstrap conditional on these five cycles."""
    labels = np.array([r.label for r in records])
    groups = [np.flatnonzero(labels == label) for label in LABELS]
    rng = np.random.default_rng(seed)
    replicates = []
    for _ in range(500):
        selection = []
        for indices in groups:
            if len(indices) == 1:
                selection.extend(indices)
                continue
            starts = rng.integers(0, len(indices) - 1, size=(len(indices) + 1) // 2)
            selection.extend(indices[np.column_stack((starts, starts + 1)).ravel()[:len(indices)]])
        replicates.append(roc_auc_score(labels[selection] != "Undamaged", 1 - probabilities[selection, 0]))
    return np.quantile(replicates, [0.025, 0.975]).tolist()


def unseen_positions(parts, reference):
    results = []
    for label, target in DAMAGE.items():
        known = [r for r in parts["train"] if r.label != label]
        matrix = np.stack([extract(r.filtered(), reference, "regression", True)[0] for r in known])
        binary = build_estimator("logistic").fit(matrix, [r.label != "Undamaged" for r in known])
        selection = [r for r in parts["test"] if r.label in (label, "Undamaged")]
        scores, errors = [], []
        for record in selection:
            feature, paths, weights = extract(record.filtered(), reference, "regression", True)
            scores.append(binary.predict_proba(feature[None])[0, 1])
            if record.label == label:
                peak = rapid(paths, weights, spread=False)["peak_mm"]
                if peak is not None:
                    errors.append(float(np.linalg.norm(np.subtract(peak, target))))
        results.append(dict(held_out=label, n=len(scores), localized=len(errors),
                            auroc=float(roc_auc_score([r.label == label for r in selection], scores)),
                            localization_mean_mm=float(np.mean(errors)) if errors else None))
    return results


def experiment(dataset: Path, config: dict, output: Path, tracking_uri=None, onnx=False, neural=False):
    start = time.perf_counter()
    records = list(load(dataset))
    layouts = {(r.fs, r.frequency, r.waveform.shape, tuple(r.paths.ravel())) for r in records}
    if len(layouts) != 1:
        raise ValueError("Train one model per frequency and path layout")
    parts = partition(records, config["unseen_temperature_above_c"])
    training = [record.filtered() for record in parts["train"]]
    reference = fit_reference(training)
    test = parts["test"]
    output.mkdir(parents=True, exist_ok=True)
    matrices, benchmarks, registry = {}, {}, {}
    for variant, (_, mode, physics) in VARIANTS.items():
        key = (mode, physics)
        if key not in matrices:
            matrices[key] = np.stack([extract(r, reference, mode, physics)[0] for r in training])
        detector = train(training, reference, variant, matrices[key], config["seed"])
        calibration = [detector.diagnose(r, mapping=False)["damage_probability"] for r in parts["calibration"]]
        actual = np.array([r.label != "Undamaged" for r in parts["calibration"]])
        detector.threshold = conformal_quantile(np.where(actual, 1 - np.array(calibration), calibration),
                                                 config["alpha"])
        benchmarks[variant] = evaluate_records(test, detector)
        registry[variant] = detector
        print(f"{variant} AUROC {benchmarks[variant]['auroc']:.3f}", flush=True)
    detector = registry["AeroTwin"]
    training_seconds = time.perf_counter() - start
    model = output / "model.joblib"
    joblib.dump(registry, model, compress=3)
    cadence = []
    for _ in range(30):
        tick = time.perf_counter()
        detector.diagnose(test[0], mapping=False)
        cadence.append((time.perf_counter() - tick) * 1000)
    model_feature = extract(test[0].filtered(), reference, detector.mode, detector.physics)[0][None]
    inference = []
    for _ in range(50):
        tick = time.perf_counter()
        detector.probabilities(model_feature)
        inference.append((time.perf_counter() - tick) * 1000)
    probabilities = np.array([list(detector.diagnose(r, mapping=False)["class_probabilities"].values())
                              for r in test])
    benchmarks["AeroTwin"]["auroc_conditional_interval"] = fixed_panel_interval(test, probabilities, config["seed"])
    localization = []
    for r in test:
        if r.label in DAMAGE:
            result = detector.diagnose(r)["map"]
            if result["peak_mm"] is not None:
                localization.append(float(np.linalg.norm(np.subtract(result["peak_mm"], DAMAGE[r.label]))))
    rng = np.random.default_rng(config["seed"])
    robustness = {f"Noise {snr} dB": evaluate_records(
        [perturb(r, snr=snr, seed=int(rng.integers(2**32))) for r in test], detector)
        for snr in config["noise_db"]}
    for n in config["dropout_counts"]:
        trials = []
        for _ in range(config["dropout_repetitions"]):
            missing = tuple(rng.choice(list(SENSORS), n, replace=False).tolist())
            trials.append(dict(missing=missing, **evaluate_records([perturb(r, missing=missing) for r in test], detector)))
        robustness[f"Dropout {n}"] = {"trials": trials, **{
            key: float(np.mean([trial[key] for trial in trials])) for key in ("auroc", "acceptance", "conformal_coverage")}}
    report = dict(
        source="Open Guided Waves #2, 40 kHz pilot" if detector.frequency == 40000 else "Open Guided Waves #2",
        labels=LABELS, config=config,
        partitions={key: [r.metadata() for r in rows] for key, rows in parts.items()},
        models=benchmarks, robustness=robustness,
        temperature_shift=evaluate_records(parts["hot"], detector) if parts["hot"] else None,
        independent_healthy_cycle=evaluate_records(parts["second_healthy_cycle"], detector) if parts["second_healthy_cycle"] else None,
        unseen_positions=unseen_positions(parts, reference),
        localization={"n": len(localization), "mean_mm": float(np.mean(localization)) if localization else None,
                      "median_mm": float(np.median(localization)) if localization else None,
                      "errors_mm": localization},
        efficiency={"registry_bytes": model.stat().st_size, "diagnosis_without_map_p95_ms": float(np.percentile(cadence, 95)),
                    "model_p95_ms": float(np.percentile(inference, 95)), "training_seconds": training_seconds},
    )
    if neural:
        from .neural import compare_cnn
        report["neural_baselines"] = compare_cnn(parts, reference, config, output)
    if onnx:
        from .efficiency import benchmark_onnx
        report["efficiency"].update(benchmark_onnx(registry["Physics-guided logistic"], test[0],
                                                   output / "physics-logistic.onnx"))
    report_path = output / "benchmark.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if tracking_uri:
        import mlflow
        import mlflow.sklearn
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("AeroTwin OGW pilot")
        with mlflow.start_run():
            mlflow.log_params({"seed": config["seed"], "alpha": config["alpha"],
                               "frequency": detector.frequency, "train": len(training)})
            mlflow.log_metrics({f"aerotwin_{k}": benchmarks["AeroTwin"][k]
                                for k in ("auroc", "macro_f1", "conformal_coverage", "acceptance")})
            mlflow.log_artifact(str(report_path))
            mlflow.log_artifact(str(model), "registry")
            mlflow.sklearn.log_model(registry["Physics-guided logistic"].estimators[0],
                                     name="physics_guided_logistic",
                                     registered_model_name="aerotwin-physics-guided-logistic")
    return report
