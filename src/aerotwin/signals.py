"""Waveform transforms and healthy-reference compensation."""

from dataclasses import dataclass

import numpy as np
import pywt
from scipy import signal, stats

MODES = ("fixed", "nearest", "aligned", "stretch", "regression", "interpolated")


def bandpass(waveform, fs, carrier):
    lower, upper = carrier * 0.5, min(carrier * 1.5, fs * 0.49)
    sos = signal.butter(4, (lower, upper), btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, waveform, axis=-1)


def lag_samples(observed, reference, max_lag):
    length = observed.shape[-1]
    cross = signal.fftconvolve(observed, reference[..., ::-1], axes=-1)
    window = cross[..., length - 1 - max_lag:length + max_lag]
    return window.argmax(axis=-1) - max_lag


def shift_rows(waveform, lag, scale=1):
    sample = np.arange(waveform.shape[-1])
    return np.stack([np.interp((sample - offset) / scale, sample, row, left=0, right=0)
                     for row, offset in zip(waveform, lag, strict=True)])


@dataclass
class Reference:
    temperature: np.ndarray
    waveforms: np.ndarray
    coefficients: np.ndarray

    @classmethod
    def fit(cls, temperatures, waveforms):
        temperatures = np.asarray(temperatures)
        waveforms = np.asarray(waveforms, dtype=np.float32)
        center = temperatures.mean()
        design = np.column_stack((np.ones(len(temperatures)), temperatures - center))
        coefficients = np.linalg.lstsq(design, waveforms.reshape(len(temperatures), -1), rcond=None)[0]
        return cls(temperatures, waveforms, coefficients.reshape(2, *waveforms.shape[1:]).astype("float32"))

    def expected(self, observed, temperature, fs, mode):
        if mode not in MODES:
            raise ValueError(f"Unknown compensation mode {mode}")
        if mode == "regression":
            bounded = np.clip(temperature, self.temperature.min(), self.temperature.max())
            return self.coefficients[0] + (bounded - self.temperature.mean()) * self.coefficients[1]
        if mode == "interpolated":
            order = np.argsort(self.temperature)
            upper = int(np.searchsorted(self.temperature[order], temperature, side="right"))
            low, high = order[max(0, upper - 1)], order[min(upper, len(order) - 1)]
            if low == high:
                return self.waveforms[low]
            weight = (temperature - self.temperature[low]) / (self.temperature[high] - self.temperature[low])
            return (1 - weight) * self.waveforms[low] + weight * self.waveforms[high]
        index = int(np.argmin(np.abs(self.temperature - temperature))) if mode != "fixed" else 0
        reference = self.waveforms[index]
        limit = min(round(fs * 12e-6), reference.shape[-1] // 4)
        if mode == "aligned":
            return shift_rows(reference, lag_samples(observed, reference, limit))
        if mode == "stretch":
            candidates = np.stack([shift_rows(reference, np.zeros(len(reference)), scale)
                                   for scale in (0.99, 0.995, 1, 1.005, 1.01)])
            loss = np.mean((candidates - observed) ** 2, axis=-1)
            return candidates[loss.argmin(axis=0), np.arange(len(reference))]
        return reference


def path_features(observed, expected, fs, path_distances, physics):
    residual = observed - expected
    eps = 1e-15
    rms = np.sqrt(np.mean(observed**2, axis=1))
    error = np.sqrt(np.mean(residual**2, axis=1)) / (np.sqrt(np.mean(expected**2, axis=1)) + eps)
    correlation = np.sum(observed * expected, axis=1) / (
        np.linalg.norm(observed, axis=1) * np.linalg.norm(expected, axis=1) + eps)
    envelope = np.abs(signal.hilbert(observed, axis=-1))
    lag = lag_samples(observed, expected, min(round(fs * 12e-6), observed.shape[1] // 4)) / fs
    spectrum = np.abs(np.fft.rfft(observed, axis=-1)) ** 2
    proportions = spectrum / (spectrum.sum(axis=1, keepdims=True) + eps)
    entropy = -(proportions * np.log(proportions + eps)).sum(axis=1)
    freqs = np.fft.rfftfreq(observed.shape[-1], 1 / fs)
    dominant = freqs[spectrum.argmax(axis=1)]
    wavelet = pywt.wavedec(observed, "db4", level=3, axis=-1)
    detail = np.sum(wavelet[1]**2, axis=1) / (np.sum(observed**2, axis=1) + eps)
    values = [np.log1p(error), correlation, rms, np.max(envelope, axis=1),
              np.sum(observed**2, axis=1), entropy, dominant, stats.skew(observed, axis=1),
              stats.kurtosis(observed, axis=1), lag * 1e6, detail]
    if physics:
        # Broad two-mode apparent-velocity gate. Values are modelling assumptions in m/s.
        seconds = np.arange(observed.shape[-1]) / fs
        distance_m = path_distances[:, None] / 1000
        gate = ((seconds >= distance_m / 6500) & (seconds <= distance_m / 600 + 50e-6))
        gate_energy = np.sum(residual**2 * gate, axis=1)
        gate_scale = np.sum(expected**2 * gate, axis=1)
        values.extend([np.log1p(gate_energy / (gate_scale + eps)),
                       gate_energy / (np.sum(residual**2, axis=1) + eps)])
    return np.nan_to_num(np.stack(values, axis=1)), np.clip(1 - correlation, 0, 2)
