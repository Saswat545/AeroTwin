"""OGW #2 geometry in the coordinate system of Moll et al., Tables 1–2."""

from functools import lru_cache

import numpy as np

SENSORS = {row * 6 + col + 1: (450 - 80 * col, y)
           for row, y in enumerate((470, 30)) for col in range(6)}
DAMAGE = {"D04": (65, 400), "D12": (195, 330), "D16": (335, 260), "D24": (450, 190)}
SIZE_MM = 500


def distances(paths):
    return np.array([np.linalg.norm(np.subtract(SENSORS[a], SENSORS[b])) for a, b in paths])


@lru_cache(maxsize=16)
def ellipse_kernels(paths, beta, step):
    axis = np.arange(0, SIZE_MM + 1, step)
    xx, yy = np.meshgrid(axis, axis)
    grid = np.stack((xx, yy), axis=-1)
    a, b = (np.array([SENSORS[p[i]] for p in paths]) for i in (0, 1))
    if not paths:
        return axis, grid, np.empty((0, len(axis), len(axis)))
    ratios = (np.linalg.norm(grid - a[:, None, None], axis=-1)
              + np.linalg.norm(grid - b[:, None, None], axis=-1)) / distances(paths)[:, None, None]
    return axis, grid, np.clip((beta - ratios) / (beta - 1), 0, 1)


def rapid(paths, scores, beta=1.08, step=10, spread=True, *, reliability=None):
    """Elliptic RAPID, optionally weighted and normalized by local path support."""
    axis, grid, kernels = ellipse_kernels(tuple(map(tuple, paths)), beta, step)
    if reliability is not None:
        kernels = kernels * reliability[:, None, None]
    evidence = scores[:, None, None] * kernels

    def intensity(mask):
        total = evidence[mask].sum(axis=0)
        if reliability is None:
            return total
        selected = kernels[mask]
        support = selected.sum(axis=0)
        # Insufficiently constrained pixels have fewer than three contributing paths
        # or a small effective kernel-weighted path count.
        effective = support**2 / np.maximum((selected**2).sum(axis=0), 1e-12)
        valid = (effective >= 2.5) & ((selected > 0).sum(axis=0) >= 3)
        return np.divide(total, support, out=np.zeros_like(total), where=valid & (support > 0))

    surface = intensity(slice(None))
    peak = grid[np.unravel_index(surface.argmax(), surface.shape)] if surface.max() > 0 else None
    range_mm = None
    if peak is not None and spread:
        shifts = []
        for sensor in np.unique(paths):
            alternate = intensity(np.all(paths != sensor, axis=1))
            if alternate.max() > 0:
                other = grid[np.unravel_index(alternate.argmax(), alternate.shape)]
                shifts.append(float(np.linalg.norm(peak - other)))
        range_mm = float(np.median(shifts)) if shifts else None
    ranked = np.argsort(scores)[::-1][:8]
    return {"axis_mm": axis.tolist(), "intensity": (surface / max(float(surface.max()), 1e-12)).tolist(),
            "peak_mm": peak.tolist() if peak is not None else None, "sensor_jackknife_mm": range_mm,
            "paths": [{"actuator": int(paths[i, 0]), "receiver": int(paths[i, 1]),
                       "weight": float(scores[i])} for i in ranked]}
