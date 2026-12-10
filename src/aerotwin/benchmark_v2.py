"""Evaluate V2 and the published baselines on common, auditable acquisitions."""

import json
from collections import defaultdict
from dataclasses import replace
from time import perf_counter

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from .data import load
from .experiment import evaluate_records, partition
from .geometry import DAMAGE, SENSORS
from .model import LABELS, perturb
from .v2 import V2, calibrate, fit_v2, path_signatures


def split_v2(records, config):
    """Assign disjoint fit, calibration, buffer and holdout records."""
    fit = set(config["fit_slots"])
    calibration = set(config["calibration_slots"])
    width = config["warming_block_width"]
    if not fit or not calibration or fit & calibration or not (fit | calibration) <= set(range(width)):
        raise ValueError("Fit and calibration slots must be disjoint and within the warming block")
    parts = {key: [] for key in ("train", "calibration", "buffer", "test", "hot", "second_healthy_cycle")}
    seen = set()
    for record in sorted(records, key=lambda item: (item.label, item.archive_index, item.timestamp)):
        if record.id in seen:
            raise ValueError(f"Duplicate acquisition {record.id}")
        seen.add(record.id)
        slot = record.archive_index % width
        if record.arm > 1:
            split = "second_healthy_cycle"
        elif record.temperature > config["unseen_temperature_above_c"]:
            split = "hot"
        elif record.arm == 1:
            split = "test"
        elif slot in fit:
            split = "train"
        elif slot in calibration:
            split = "calibration"
        else:
            split = "buffer"
        parts[split].append(record)
    for part in ("train", "calibration", "test"):
        if {r.label for r in parts[part]} != set(LABELS):
            raise ValueError(f"{part} does not contain every condition. Use the expanded V2 archive sample.")
    return parts


def reserve_cooling_calibration(cooling, published_ids, per_condition):
    """Select evenly spaced calibration rows without using scores or published test rows."""
    selected = set()
    for label in LABELS:
        candidates = sorted((r for r in cooling if r.label == label and r.id not in published_ids),
                            key=lambda r: r.archive_index)
        if not 0 < per_condition < len(candidates):
            raise ValueError(f"{label} needs more than {per_condition} additional cooling acquisitions")
        for i in range(per_condition):
            index = ((2 * i + 1) * len(candidates)) // (2 * per_condition)
            selected.add(candidates[index].id)
    return ([record for record in cooling if record.id in selected],
            [record for record in cooling if record.id not in selected])


def localization_table(records, results, field):
    errors = defaultdict(list)
    pairs = []
    for record, result in zip(records, results, strict=True):
        if record.label not in DAMAGE:
            continue
        peak = result.get(field, {}).get("peak_mm")
        error = float(np.linalg.norm(np.subtract(peak, DAMAGE[record.label]))) if peak is not None else None
        pairs.append(dict(id=record.id, label=record.label, peak_mm=peak, error_mm=error))
        errors[record.label].append(error)

    def summarize(values):
        scored = [error for error in values if error is not None]
        return dict(n=len(values), localized=len(scored),
                    mean_mm=float(np.mean(scored)) if scored else None,
                    median_mm=float(np.median(scored)) if scored else None,
                    fraction_within_50_mm=sum(error <= 50 for error in scored) / len(values) if values else None)

    summary = summarize([row["error_mm"] for row in pairs])
    return dict(summary, by_site={label: summarize(values) for label, values in errors.items()}, predictions=pairs)


def unseen_positions(parts, config):
    rows = []
    for label in DAMAGE:
        training = [r for r in parts["train"] if r.label != label]
        detector = fit_v2(training, block_width=config["warming_block_width"], betas=config["ellipse_parameters"])
        calibrate(detector, [r for r in parts["cooling_calibration"] if r.label != label], config["alpha"])
        records = [r for r in parts["test"] if r.label == label or r.label == LABELS[0]]
        results = []
        values = []
        hits = []
        for record in records:
            filtered = detector.observe(record)
            signature, active = path_signatures(filtered, detector.reference)
            probability = detector.probability(signature, active)
            outcome = "damage" if record.label == label else "healthy"
            hits.append(outcome in detector.prediction_set(probability))
            values.append(probability)
            if record.label == label:
                feature = detector.fixed_features(filtered, active)
                results.append({"map": detector.continuous(signature, active, spread=False),
                                "coordinate_map": {"peak_mm": detector.coordinates.point(feature, active).tolist()}})
            else:
                results.append({})
        spatial = localization_table(records, results, "map")
        coordinates = localization_table(records, results, "coordinate_map")
        rows.append(dict(held_out=label, n=len(records), auroc=float(roc_auc_score(
            [r.label == label for r in records], values)), localization_mean_mm=spatial["mean_mm"],
            coverage=float(np.mean(hits)), localized=spatial["localized"],
            coordinate_regression_mean_mm=coordinates["mean_mm"]))
        print(f"V2 unseen position {label}: {spatial['mean_mm']} mm mean error", flush=True)
    return rows


def robustness(records, models, config):
    rng = np.random.default_rng(config["seed"])
    tests = {}
    for snr in config["noise_db"]:
        tests[f"Noise {snr} dB"] = [
            ({}, [perturb(r, snr=snr, seed=int(rng.integers(2**32))) for r in records])
        ]
    for count in config["dropout_counts"]:
        tests[f"Dropout {count}"] = []
        for _ in range(config["dropout_repetitions"]):
            mask = tuple(rng.choice(list(SENSORS), count, replace=False).tolist())
            tests[f"Dropout {count}"].append(({"missing": mask}, [perturb(r, missing=mask) for r in records]))
    results = {}
    for condition, trials in tests.items():
        models_result = {}
        for name, detector in models.items():
            scores = [dict(info, **evaluate_records(rows, detector)) for info, rows in trials]
            models_result[name] = {key: float(np.mean([score[key] for score in scores]))
                                   for key in ("auroc", "acceptance", "conformal_coverage")}
            models_result[name]["trials"] = scores
        results[condition] = models_result
        print(f"V2 robustness {condition} complete", flush=True)
    return results


def benchmark(dataset, legacy_dataset, legacy_models, config, output):
    records = list(load(dataset))
    parts = split_v2(records, config)
    legacy_parts = partition(list(load(legacy_dataset)), config["unseen_temperature_above_c"])
    old_ids = {r.id for r in legacy_parts["test"]}
    paired = [r for r in parts["test"] if r.id in old_ids]
    if {r.id for r in paired} != old_ids:
        raise ValueError("The expanded input must contain every published cooling-test acquisition")
    initial_cooling = parts["test"]
    parts["cooling_calibration"], parts["test"] = reserve_cooling_calibration(
        initial_cooling, old_ids, config["cooling_calibration_per_condition"])
    print("V2 partitions", {key: len(values) for key, values in parts.items()}, flush=True)
    old = joblib.load(legacy_models)
    start = perf_counter()
    v2 = fit_v2(parts["train"], block_width=config["warming_block_width"], betas=config["ellipse_parameters"])
    warming = replace(v2)
    warm_counts = calibrate(warming, parts["calibration"], config["alpha"])
    counts = calibrate(v2, parts["cooling_calibration"], config["alpha"])
    training_seconds = perf_counter() - start
    if any(count < int(np.ceil(1 / config["alpha"])) - 1 for count in counts.values()):
        raise ValueError(f"Too few observations for finite per-outcome quantiles: {counts}")
    registry = {"V1 fixed logistic": old["Logistic fixed"], "AeroTwin V1": old["AeroTwin"], V2: v2}
    test = parts["test"]
    subsets = {"expanded_cooling": test, "published_v1_cooling": paired,
               "new_cooling": [r for r in test if r.id not in old_ids],
               "high_temperature": parts["hot"], "independent_healthy_cycle": parts["second_healthy_cycle"]}
    all_metrics = {}
    for condition, rows in subsets.items():
        all_metrics[condition] = {name: evaluate_records(rows, detector) for name, detector in registry.items()}
        all_metrics[condition]["V2 warming calibration"] = evaluate_records(rows, warming)
        print(f"V2 detection {condition}: {all_metrics[condition][V2]['conformal_coverage']:.3f} coverage", flush=True)
    damaged = [r for r in test if r.label != LABELS[0]]
    old_maps = [registry["AeroTwin V1"].diagnose(r) for r in damaged]
    new_maps = [v2.diagnose(r) for r in damaged]
    localization = {}
    for name, selection in (("expanded_cooling", set(r.id for r in damaged)),
                            ("published_v1_cooling", old_ids),
                            ("new_cooling", {r.id for r in damaged} - old_ids)):
        indices = [i for i, r in enumerate(damaged) if r.id in selection]
        rows = [damaged[i] for i in indices]
        localization[name] = {
            "V1 RAPID": localization_table(rows, [old_maps[i] for i in indices], "map"),
            "V2 continuous": localization_table(rows, [new_maps[i] for i in indices], "map"),
            "V2 coordinate regression": localization_table(rows, [new_maps[i] for i in indices], "coordinate_map"),
            "V2 known sites": localization_table(rows, [new_maps[i] for i in indices], "known_site_map"),
        }
    print("V2 localization", {name: m["mean_mm"] for name, m in localization["expanded_cooling"].items()}, flush=True)
    unmatched = unseen_positions(parts, config)
    robust = robustness(paired, registry, config)
    latency = {}
    for name, detector in registry.items():
        detector.diagnose(test[0], mapping=False)
        measurements = []
        for row in test[:24]:
            start = perf_counter()
            detector.diagnose(row, mapping=False)
            measurements.append((perf_counter() - start) * 1000)
        latency[name] = float(np.percentile(measurements, 95))
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(registry, output / "model.joblib", compress=3)
    report = dict(source="Open Guided Waves #2, 40 kHz expanded pilot", primary_model=V2,
                  labels=LABELS, config=config, partitions={k: [r.metadata() for r in rows] for k, rows in parts.items()},
                  models=all_metrics["expanded_cooling"], condition_matrix=all_metrics,
                  temperature_shift=all_metrics["high_temperature"][V2],
                  independent_healthy_cycle=all_metrics["independent_healthy_cycle"][V2],
                  robustness={condition: models[V2] for condition, models in robust.items()},
                  robustness_matrix=robust, robustness_ids=[r.id for r in paired],
                  unseen_positions=unmatched, localization=localization["expanded_cooling"]["V2 coordinate regression"],
                  localization_comparison=localization,
                  replay_partitions={key: [r.metadata() for r in legacy_parts[key]] for key in ("test", "hot")},
                  calibration=dict(method="binary class-conditional split conformal", counts=counts,
                                   source="additional cooling acquisitions", warming_counts=warm_counts,
                                   warming_thresholds=warming.thresholds,
                                   thresholds=v2.thresholds, nominal_coverage=1 - config["alpha"],
                                   selected_ellipse=v2.beta, selected_path_indicator=v2.indicator),
                  efficiency={"registry_bytes": (output / "model.joblib").stat().st_size,
                              "v2_fit_and_calibration_seconds": training_seconds,
                              "diagnosis_without_map_p95_ms": latency[V2],
                              "diagnosis_p95_ms_by_model": latency})
    (output / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
