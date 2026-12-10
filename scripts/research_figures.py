"""Render the measured pilot waveforms and benchmark summaries."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    replay = Path("frontend/public/replay")
    index = json.loads((replay / "index.json").read_text(encoding="utf-8"))
    report = json.loads((replay / "benchmark.json").read_text(encoding="utf-8"))
    selected = next(r for r in index["measurements"] if r["label"] == "D12")
    frame = json.loads((replay / f"{selected['id']}.json").read_text(encoding="utf-8"))
    trace = frame["traces"][0]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    navy, cyan, rust = "#163651", "#017b94", "#bd511f"
    ax = axes[0, 0]
    window = np.array(trace["time_us"]) <= 650
    for series, name, color in (("filtered", "Measured", cyan), ("reference", "Healthy reference", rust)):
        ax.plot(np.array(trace["time_us"])[window], np.array(trace[series])[window], label=name, color=color, lw=1)
    ax.set(title="D12 measured signal at 33.5 °C", xlabel="Time (µs)", ylabel="Amplitude (V)")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0, 1]
    m = frame["diagnosis"]["map"]
    mesh = ax.imshow(m["intensity"], origin="lower", extent=[0, 500, 0, 500], cmap="viridis", vmin=0, vmax=1)
    peak, truth = m["peak_mm"], selected["damage_mm"]
    ax.scatter(*peak, marker="+", c="white", s=85, label="Intensity peak")
    ax.scatter(*truth, marker="s", facecolors="none", edgecolors="#ffcc80", s=50, label="Reference disc")
    ax.set(title="RAPID intensity for the same acquisition", xlabel="X (mm)", ylabel="Y (mm)")
    ax.legend(loc="lower right", fontsize=7, labelcolor="white", facecolor=navy, edgecolor=navy)
    fig.colorbar(mesh, ax=ax, label="Relative intensity")

    ax = axes[1, 0]
    conditions = [0, 10, 20, 30]
    metrics = [report["robustness"][f"Noise {snr} dB"] for snr in conditions]
    for key, color, legend in (("auroc", cyan, "AUROC"), ("acceptance", rust, "Acceptance")):
        ax.plot(conditions, [m[key] for m in metrics], color=color, marker="o", label=legend)
    ax.set(title="Noise sensitivity on the cooling test", xlabel="Injected signal-to-noise ratio (dB)",
           ylabel="Fraction", ylim=(-0.05, 1.05), xticks=conditions)
    ax.legend(frameon=False)

    ax = axes[1, 1]
    counts = [1, 2, 3, 6]
    metrics = [report["robustness"][f"Dropout {count}"] for count in counts]
    for key, color, legend in (("auroc", cyan, "AUROC"), ("acceptance", rust, "Acceptance")):
        ax.plot(counts, [m[key] for m in metrics], color=color, marker="o", label=legend)
    ax.set(title="Sensitivity to absent transducers", xlabel="Disabled transducers", ylabel="Fraction",
           ylim=(-0.05, 1.05), xticks=counts)
    ax.legend(frameon=False)
    for ax in (axes[0, 0], axes[1, 0], axes[1, 1]):
        ax.grid(alpha=.18)
    output = Path("research/figures/pilot.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170)


if __name__ == "__main__":
    main()
