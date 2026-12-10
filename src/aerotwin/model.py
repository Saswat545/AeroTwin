"""Panel-level features, CPU detectors, and reliability decisions."""

from dataclasses import dataclass, replace

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import Measurement
from .geometry import DAMAGE, distances, rapid
from .signals import Reference, path_features

LABELS = ("Undamaged", *DAMAGE)
VARIANTS = {
    "Logistic fixed": ("logistic", "fixed", False),
    "Random forest fixed": ("forest", "fixed", False),
    "XGBoost fixed": ("xgboost", "fixed", False),
    "Logistic nearest": ("logistic", "nearest", False),
    "Logistic aligned": ("logistic", "aligned", False),
    "Logistic stretch": ("logistic", "stretch", False),
    "Logistic regression reference": ("logistic", "regression", False),
    "Physics-guided logistic": ("logistic", "regression", True),
    "AeroTwin": ("ensemble", "regression", True),
}


def perturb(record, snr=None, missing=(), seed=0):
    wave = record.waveform
    if snr is not None:
        rng = np.random.default_rng(seed)
        noise = rng.normal(size=wave.shape).astype("float32")
        scale = np.linalg.norm(wave, axis=1, keepdims=True) / np.maximum(
            np.linalg.norm(noise, axis=1, keepdims=True), 1e-12)
        wave = wave + noise * scale * 10 ** (-snr / 20)
    if missing:
        wave = wave.copy()
        wave[np.isin(record.paths, missing).any(axis=1)] = 0
    return replace(record, waveform=wave)


def fit_reference(records):
    healthy = [r for r in records if r.label == "Undamaged"]
    if len(healthy) < 2:
        raise ValueError("Two or more healthy training acquisitions are required")
    return Reference.fit([r.temperature for r in healthy], [r.waveform for r in healthy])


def extract(record, reference, mode, physics):
    expected = reference.expected(record.waveform, record.temperature, record.fs, mode)
    quality = np.linalg.norm(record.waveform, axis=1) > 1e-8
    paths = record.paths[quality]
    if not len(paths):
        return None, paths, np.array([])
    features, scores = path_features(record.waveform[quality], expected[quality], record.fs,
                                    distances(paths), physics)
    return pool_path_features(features, paths), paths, scores


def pool_path_features(features, paths):
    across = (paths[:, 0] <= 6) & (paths[:, 1] > 6)
    crossing = features[across] if np.any(across) else features
    return np.concatenate([np.quantile(block, [0.5, 0.9, 1], axis=0).ravel()
                           for block in (features, crossing)])


def conformal_quantile(scores, alpha):
    if not 0 < alpha < 1:
        raise ValueError("Alpha must lie between zero and one")
    rank = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return float(np.sort(scores)[rank - 1]) if rank <= len(scores) else 1.0


def build_estimator(kind, seed=42):
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.15, max_iter=2000))
    if kind == "forest":
        return RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=seed, n_jobs=1)
    if kind == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=80, max_depth=2, learning_rate=0.08, n_jobs=1, random_state=seed)
    raise ValueError(kind)


@dataclass
class Detector:
    reference: Reference
    mode: str
    physics: bool
    estimators: list
    fs: float
    frequency: float
    paths: np.ndarray
    threshold: float = 1

    def probabilities(self, features):
        estimates = np.stack([model.predict_proba(features) for model in self.estimators])
        mean = estimates.mean(axis=0)
        disagreement = np.std(1 - estimates[..., 0], axis=0)
        return mean, disagreement

    def diagnose(self, record: Measurement, mapping=True):
        if (record.frequency != self.frequency or record.fs != self.fs
                or not np.array_equal(record.paths, self.paths)
                or record.waveform.shape != self.reference.waveforms.shape[1:]):
            raise ValueError("Measurement does not match the model frequency, sampling, or path layout")
        features, paths, scores = extract(record.filtered(), self.reference, self.mode, self.physics)
        result = dict(record.metadata(), active_sensors=np.unique(paths).tolist(), active_paths=len(paths))
        if features is None:
            result.update(status="Insufficient evidence", reason="No usable paths", damage_probability=None,
                          predicted_label=None, prediction_set=["healthy", "damage"], disagreement=None,
                          class_probabilities=None)
        else:
            all_p, disagreement = self.probabilities(features[None])
            probabilities = all_p[0]
            probability = float(1 - probabilities[0])
            members = [name for name, p in zip(("healthy", "damage"), (1 - probability, probability))
                       if 1 - p <= self.threshold]
            low, high = self.reference.temperature.min(), self.reference.temperature.max()
            if len(paths) < 21:
                status, reason = "Insufficient evidence", "Fewer than 21 usable paths"
            elif not low - 2 <= record.temperature <= high + 2:
                status, reason = "Insufficient evidence", "Temperature outside the fitted reference range"
            elif len(members) != 1 or disagreement[0] > 0.18:
                status, reason = "Insufficient evidence", "Ambiguous prediction or model disagreement"
            elif members == ["healthy"]:
                status, reason = "No damage detected", "Healthy is the only retained outcome"
            elif probability < 0.75:
                status, reason = "Potential anomaly", "Damage is retained with limited model probability"
            else:
                status, reason = "Damage indicated", "Damage is the only retained outcome"
            result.update(status=status, reason=reason, damage_probability=probability,
                          predicted_label=LABELS[int(probabilities.argmax())], prediction_set=members,
                          disagreement=float(disagreement[0]),
                          class_probabilities=dict(zip(LABELS, probabilities.tolist())))
        if mapping:
            result["map"] = rapid(paths, scores)
        return result


def train(records, reference, variant, matrices=None, seed=42):
    kind, mode, physics = VARIANTS[variant]
    x = matrices if matrices is not None else np.stack([extract(r, reference, mode, physics)[0] for r in records])
    y = np.array([LABELS.index(r.label) for r in records])
    estimators = [build_estimator(k, seed).fit(x, y)
                  for k in (("logistic", "forest", "xgboost") if kind == "ensemble" else (kind,))]
    first = records[0]
    return Detector(reference, mode, physics, estimators, first.fs, first.frequency, first.paths)
