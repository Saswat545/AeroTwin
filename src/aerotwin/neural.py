"""Small CPU convolutional baselines with geometry-gated inputs."""

import numpy as np
import torch
from torch import nn

from .experiment import classification
from .geometry import distances
from .model import LABELS, conformal_quantile


class PanelCNN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(channels, 12, kernel_size=11, stride=4, padding=5),
            nn.GroupNorm(3, 12), nn.GELU(),
            nn.Conv1d(12, 16, kernel_size=7, stride=3, padding=3),
            nn.GELU(), nn.AdaptiveAvgPool1d(4), nn.Flatten(),
        )
        self.classifier = nn.Linear(64, len(LABELS))

    def forward(self, records):
        batch, paths, channels, samples = records.shape
        outputs = self.features(records.reshape(batch * paths, channels, samples))
        pooled = outputs.reshape(batch, paths, -1).mean(dim=1)
        return self.classifier(pooled)


def panel_inputs(records, reference, guided, scale):
    views = []
    for record in records:
        observed = record.filtered().waveform
        if not guided:
            views.append(observed[:, None, ::4] / scale)
            continue
        expected = reference.expected(observed, record.temperature, record.fs, "regression")
        t = np.arange(observed.shape[-1]) / record.fs
        length = distances(record.paths)[:, None] / 1000
        gate = (t >= length / 6500) & (t <= length / 600 + 50e-6)
        residual = (observed - expected) * gate
        views.append(np.stack((observed[:, ::4], residual[:, ::4]), axis=1) / scale)
    return torch.tensor(np.stack(views), dtype=torch.float32)


def compare_cnn(parts, reference, config, output):
    torch.set_num_threads(1)
    train_rows = parts["train"]
    scale = max(1e-8, float(np.median([np.std(r.waveform) for r in train_rows])))
    actual = torch.tensor([LABELS.index(r.label) for r in train_rows])
    labels = [r.label for r in parts["test"]]
    guided_ensemble = []
    report = {}
    for guided, name in ((False, "1D CNN"), (True, "Physics-guided 1D CNN")):
        training = panel_inputs(train_rows, reference, guided, scale)
        cooling = panel_inputs(parts["test"], reference, guided, scale)
        calibration = panel_inputs(parts["calibration"], reference, guided, scale)
        for member in range(3 if guided else 1):
            torch.manual_seed(config["seed"] + member)
            model = PanelCNN(training.shape[2])
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
            for _ in range(32):
                for batch in torch.randperm(len(training)).split(5):
                    loss = nn.functional.cross_entropy(model(training[batch]), actual[batch])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            model.eval()
            with torch.inference_mode():
                test_p = model(cooling).softmax(dim=1).numpy()
                calib_p = model(calibration).softmax(dim=1).numpy()
            if member == 0:
                report[name] = classification(labels, test_p)
            if guided:
                guided_ensemble.append((test_p, calib_p))
            torch.save(model.state_dict(), output / f"cnn-{'physics' if guided else 'raw'}-{member}.pt")
    test_p, calibration_p = [np.mean(np.stack(series), axis=0) for series in zip(*guided_ensemble)]
    cal_binary = np.array([r.label != "Undamaged" for r in parts["calibration"]])
    truth = np.array([r.label != "Undamaged" for r in parts["test"]])
    threshold = conformal_quantile(np.where(cal_binary, calibration_p[:, 0], 1 - calibration_p[:, 0]), config["alpha"])
    set_size = (test_p[:, 0] <= threshold).astype(int) + (1 - test_p[:, 0] <= threshold)
    report["Physics-guided CNN ensemble"] = dict(classification(labels, test_p),
        conformal_coverage=float(np.mean(np.where(truth, test_p[:, 0], 1 - test_p[:, 0]) <= threshold)),
        acceptance=float(np.mean(set_size == 1)))
    return report
