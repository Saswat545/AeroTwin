"""OGW #2 geometry in the coordinate system of Moll et al., Tables 1–2."""

import numpy as np

SENSORS = {row * 6 + col + 1: (450 - 80 * col, y)
           for row, y in enumerate((470, 30)) for col in range(6)}
DAMAGE = {"D04": (65, 400), "D12": (195, 330), "D16": (335, 260), "D24": (450, 190)}
SIZE_MM = 500


def distances(paths):
    return np.array([np.linalg.norm(np.subtract(SENSORS[a], SENSORS[b])) for a, b in paths])


def rapid(paths, scores, beta=1.08, step=10, spread=True):
    """Elliptic RAPID intensity and sensitivity to removal of individual sensors."""
    axis = np.arange(0, SIZE_MM + 1, step)
    xx, yy = np.meshgrid(axis, axis)
    grid = np.stack((xx, yy), axis=-1)
    if not len(paths):
        return {"axis_mm": axis.tolist(), "intensity": np.zeros_like(xx).tolist(),
                "peak_mm": None, "sensor_jackknife_mm": None, "paths": []}
    a, b = (np.array([SENSORS[p[i]] for p in paths]) for i in (0, 1))
    ratios = (np.linalg.norm(grid - a[:, None, None], axis=-1)
              + np.linalg.norm(grid - b[:, None, None], axis=-1)) / distances(paths)[:, None, None]
    weights = np.clip((beta - ratios) / (beta - 1), 0, 1)
    evidence = scores[:, None, None] * weights
    surface = evidence.sum(axis=0)
    peak = grid[np.unravel_index(surface.argmax(), surface.shape)] if surface.max() > 0 else None
    range_mm = None
    if peak is not None and spread:
        shifts = []
        for sensor in np.unique(paths):
            alternate = evidence[np.all(paths != sensor, axis=1)].sum(axis=0)
            if alternate.max() > 0:
                other = grid[np.unravel_index(alternate.argmax(), alternate.shape)]
                shifts.append(float(np.linalg.norm(peak - other)))
        range_mm = float(np.median(shifts)) if shifts else None
    ranked = np.argsort(scores)[::-1][:8]
    return {"axis_mm": axis.tolist(), "intensity": (surface / max(float(surface.max()), 1e-12)).tolist(),
            "peak_mm": peak.tolist() if peak is not None else None, "sensor_jackknife_mm": range_mm,
            "paths": [{"actuator": int(paths[i, 0]), "receiver": int(paths[i, 1]),
                       "weight": float(scores[i])} for i in ranked]}
