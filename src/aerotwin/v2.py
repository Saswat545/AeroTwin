"""Path-aware localization and class-conditional binary prediction sets."""

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .geometry import DAMAGE, distances, rapid
from .model import LABELS, build_estimator, conformal_quantile, fit_reference, pool_path_features
from .signals import Reference, path_features

V2 = "AeroTwin V2"
OUTCOMES = ("healthy", "damage")


def path_signatures(record, reference):
    """Keep path identity and encode waveform deviation in physical windows."""
    wave = record.waveform
    expected = reference.expected(wave, record.temperature, record.fs, "interpolated")
    active = np.linalg.norm(wave, axis=1) > 1e-8
    seconds = np.arange(wave.shape[-1]) / record.fs
    length = distances(record.paths)[:, None] / 1000
    residual = (wave - expected) ** 2
    expected_energy = (expected**2).sum(axis=1) + 1e-12
    # Skip the fastest direct arrival bound and retain the slower guided arrivals
    # and reflections in separate windows.
    first = (seconds >= length / 6500) & (seconds < length / 1900 + 50e-6)
    middle = (seconds >= length / 1900 + 50e-6) & (seconds < length / 600 + 50e-6)
    late = seconds >= length / 600 + 50e-6
    layers = [np.log1p((residual * mask).sum(axis=1) / expected_energy) for mask in (first, middle, late)]
    energy = np.sum(wave**2, axis=1) + 1e-12
    layers.append(np.log(energy / expected_energy))
    layers.append(np.clip(1 - np.sum(wave * expected, axis=1) / np.sqrt(energy * expected_energy), 0, 2))
    return np.stack(layers, axis=-1), active


def path_summary(signature, active, paths):
    cross = active & (paths[:, 0] <= 6) & (paths[:, 1] > 6)
    return np.concatenate([np.quantile(block, (0.5, 0.9), axis=0).ravel()
                           for block in (signature[active], signature[cross if cross.any() else active])])


@dataclass
class SiteClassifier:
    labels: tuple[str, ...]
    coordinates: np.ndarray
    classifier: object

    @classmethod
    def fit(cls, features, rows, paths):
        classifier = build_estimator("logistic")
        summary = np.stack([pool_path_features(record, paths) for record in features])
        classifier.fit(summary, [r.label for r in rows])
        sites = tuple(classifier.classes_.tolist())
        return cls(sites, np.array([DAMAGE[label] for label in sites]), classifier)

    def weights(self, features, paths):
        summary = pool_path_features(features, paths)
        return self.classifier.predict_proba(summary[None])[0]

    def image(self, weights, features, paths, scores):
        axis = np.arange(0, 501, 5)
        xx, yy = np.meshgrid(axis, axis)
        dx = xx - self.coordinates[:, 0, None, None]
        dy = yy - self.coordinates[:, 1, None, None]
        surface = np.sum(weights[:, None, None] * np.exp(-(dx**2 + dy**2) / (2 * 20**2)), axis=0)
        peak = self.coordinates[weights.argmax()]
        shifts = []
        for sensor in np.unique(paths):
            retained = np.all(paths != sensor, axis=1)
            if retained.any():
                other = self.coordinates[self.weights(features[retained], paths[retained]).argmax()]
                shifts.append(np.linalg.norm(peak - other))
        ranked = np.argsort(scores)[::-1][:8]
        return dict(method="known sites", axis_mm=axis.tolist(), intensity=(surface / surface.max()).tolist(),
                    peak_mm=peak.tolist(), sensor_jackknife_mm=float(np.median(shifts)) if shifts else None,
                    paths=[dict(actuator=int(a), receiver=int(b), weight=float(score))
                           for (a, b), score in zip(paths[ranked], scores[ranked], strict=True)])


@dataclass
class CoordinateRegressor:
    model: object
    fill: np.ndarray

    @classmethod
    def fit(cls, features, records):
        model = make_pipeline(StandardScaler(), Ridge(alpha=32))
        model.fit(features.reshape(len(features), -1), np.array([DAMAGE[record.label] for record in records]))
        return cls(model, np.median(features, axis=0))

    def point(self, features, active):
        filled = self.fill.copy()
        filled[active] = features
        return np.clip(self.model.predict(filled.reshape(1, -1))[0], 0, 500)

    def image(self, features, active, paths, scores):
        point = self.point(features, active)
        axis = np.arange(0, 501, 5)
        xx, yy = np.meshgrid(axis, axis)
        surface = np.exp(-((xx - point[0])**2 + (yy - point[1])**2) / (2 * 20**2))
        active_paths = paths[active]
        shifts = []
        for sensor in np.unique(active_paths):
            retained = np.all(active_paths != sensor, axis=1)
            if retained.any():
                mask = active & np.all(paths != sensor, axis=1)
                shifts.append(np.linalg.norm(point - self.point(features[retained], mask)))
        ranked = np.argsort(scores)[::-1][:8]
        return dict(method="coordinate regression", axis_mm=axis.tolist(),
                    intensity=(surface / surface.max()).tolist(), peak_mm=point.round(2).tolist(),
                    sensor_jackknife_mm=float(np.median(shifts)) if shifts else None,
                    paths=[dict(actuator=int(a), receiver=int(b), weight=float(score))
                           for (a, b), score in zip(active_paths[ranked], scores[ranked], strict=True)])


@dataclass
class DetectorV2:
    reference: Reference
    classifier: object
    sites: SiteClassifier
    coordinates: CoordinateRegressor
    healthy_floor: np.ndarray
    healthy_scale: np.ndarray
    paths: np.ndarray
    fs: float
    frequency: float
    thresholds: dict = field(default_factory=lambda: dict.fromkeys(OUTCOMES, 1.0))
    beta: float = 1.15
    indicator: str = "standardized residual"
    minimum_paths: int = 21
    mode: str = "interpolated"
    physics: bool = True

    def evidence(self, signature, indicator=None):
        # Scale each path and time window by the variability of its out-of-fold
        # healthy residuals before combining the strongest positive deviations.
        contrast = np.maximum((signature[:, :3] - self.healthy_floor) / self.healthy_scale, 0)
        kind = indicator or self.indicator
        if kind == "correlation":
            return signature[:, 4]
        if kind == "early residual":
            return signature[:, :2].sum(axis=1)
        if kind == "amplitude":
            return np.abs(signature[:, 3])
        return np.log1p(contrast.max(axis=1))

    def continuous(self, signature, active, *, spread=True, beta=None, indicator=None):
        return rapid(self.paths[active], self.evidence(signature, indicator)[active], beta=beta or self.beta,
                     spread=spread, reliability=self.path_reliability()[active])

    def observe(self, record):
        if (record.fs != self.fs or record.frequency != self.frequency
                or not np.array_equal(record.paths, self.paths)
                or record.waveform.shape != self.reference.waveforms.shape[1:]):
            raise ValueError("Measurement does not match the model frequency, sampling, or path layout")
        return record.filtered()

    def probability(self, signature, active):
        feature = path_summary(signature, active, self.paths)
        return float(self.classifier.predict_proba(feature[None])[0, 1])

    def prediction_set(self, probability):
        return [name for name, score in zip(OUTCOMES, (probability, 1 - probability), strict=True)
                if score <= self.thresholds[name]]

    def fixed_features(self, filtered, active):
        paths = self.paths[active]
        return path_features(filtered.waveform[active], self.reference.waveforms[0, active],
                             self.fs, distances(paths), False)[0]

    def diagnose(self, record, mapping=True):
        filtered = self.observe(record)
        signature, active = path_signatures(filtered, self.reference)
        paths = self.paths[active]
        probability, probabilities, best = None, None, None
        members = list(OUTCOMES)
        if active.any():
            probability = self.probability(signature, active)
            members = self.prediction_set(probability)
            features = self.fixed_features(filtered, active)
            site_weights = self.sites.weights(features, paths)
            probabilities = dict.fromkeys(LABELS, 0.0)
            probabilities["Undamaged"] = 1 - probability
            probabilities.update(zip(self.sites.labels, (probability * site_weights).tolist(), strict=True))
            best = max(probabilities, key=probabilities.get)
        if not active.any():
            status, reason = "Insufficient evidence", "No usable paths"
        elif len(paths) < self.minimum_paths:
            status, reason = "Insufficient evidence", f"Fewer than {self.minimum_paths} usable paths"
        elif not self.reference.temperature.min() - 2 <= record.temperature <= self.reference.temperature.max() + 2:
            status, reason = "Insufficient evidence", "Temperature outside the fitted reference range"
        elif len(members) != 1:
            status, reason = "Insufficient evidence", "The prediction set has no single outcome"
        elif members == ["healthy"]:
            status, reason = "No damage detected", "Healthy is the only retained outcome"
        elif probability < 0.75:
            status, reason = "Potential anomaly", "Damage is retained with limited model probability"
        else:
            status, reason = "Damage indicated", "Damage is the only retained outcome"
        result = dict(record.metadata(), status=status, reason=reason, damage_probability=probability,
                      active_sensors=np.unique(paths).tolist(), active_paths=len(paths), predicted_label=best,
                      prediction_set=members, disagreement=None, class_probabilities=probabilities)
        if mapping:
            scores = self.evidence(signature)
            result["map"] = dict(self.continuous(signature, active), method="continuous")
            if active.any():
                result["known_site_map"] = self.sites.image(site_weights, features, paths, scores[active])
                result["coordinate_map"] = self.coordinates.image(features, active, self.paths, scores[active])
        return result

    def path_reliability(self):
        variability = np.median(self.healthy_scale, axis=1)
        return 1 / (1 + variability / np.median(variability))


def fit_v2(training, *, block_width, betas=(1.08, 1.15, 1.25)):
    """Fit on warming records with temporal-block cross-fitting of healthy references."""
    filtered = [record.filtered() for record in training]
    healthy = [r for r in filtered if r.label == LABELS[0]]
    reference = fit_reference(healthy)
    labels = np.array([r.label for r in filtered])
    fold_references = {}
    signatures, features = [], []
    for record in filtered:
        block = record.archive_index // block_width
        if block not in fold_references:
            fold_references[block] = fit_reference([r for r in healthy if r.archive_index // block_width != block])
        signature, active = path_signatures(record, fold_references[block])
        signatures.append(signature)
        features.append(path_summary(signature, active, record.paths))
    signatures = np.stack(signatures)
    healthy_signatures = signatures[labels == LABELS[0], :, :3]
    center = np.median(healthy_signatures, axis=0)
    dispersion = 1.4826 * np.median(np.abs(healthy_signatures - center), axis=0)
    scale = np.maximum(dispersion, np.maximum(np.median(dispersion, axis=0), 1e-5))
    classifier = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", C=0.15, max_iter=2000))
    classifier.fit(features, labels != LABELS[0])
    first = filtered[0]
    damaged_rows = [r for r in filtered if r.label in DAMAGE]
    path_lengths = distances(first.paths)
    fixed = np.stack([path_features(r.waveform, reference.waveforms[0], r.fs, path_lengths, False)[0]
                      for r in damaged_rows])
    sites = SiteClassifier.fit(fixed, damaged_rows, first.paths)
    coordinates = CoordinateRegressor.fit(fixed, damaged_rows)
    model = DetectorV2(reference, classifier, sites, coordinates, center, scale,
                       first.paths, first.fs, first.frequency)
    damaged = [(signature, r) for signature, r in zip(signatures, filtered, strict=True) if r.label in DAMAGE]
    for_choice = np.ones(len(first.paths), dtype=bool)
    candidates = {}
    for beta in betas:
        for indicator in ("correlation", "early residual", "amplitude", "standardized residual"):
            errors = []
            for signature, r in damaged:
                peak = model.continuous(signature, for_choice, spread=False, beta=beta, indicator=indicator)["peak_mm"]
                errors.append(np.linalg.norm(np.subtract(peak, DAMAGE[r.label])) if peak else np.hypot(500, 500))
            candidates[beta, indicator] = float(np.mean(errors))
    model.beta, model.indicator = min(candidates, key=candidates.get)
    return model


def calibrate(detector, records, alpha):
    scores = {name: [] for name in OUTCOMES}
    for record in records:
        signature, active = path_signatures(detector.observe(record), detector.reference)
        probability = detector.probability(signature, active)
        name = "healthy" if record.label == LABELS[0] else "damage"
        scores[name].append(probability if name == "healthy" else 1 - probability)
    detector.thresholds = {name: conformal_quantile(scores[name], alpha) for name in OUTCOMES}
    return {name: len(scores[name]) for name in OUTCOMES}
