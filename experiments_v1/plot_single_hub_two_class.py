"""Plot the routed savings for the single-hub example in the short manuscript."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/single_hub_two_class_surface.json"
OUTPUT = ROOT / "manuscript_short/figures/selective_routing_surface.pdf"


def main():
    result = json.loads(SOURCE.read_text())
    radii = np.array(result["radii_km"])
    savings = np.full((len(radii), len(radii)), np.nan)
    for row in result["rows"]:
        if row["feasible"]:
            savings[row["mixed_index"], row["clear_index"]] = row["saving_percent"]

    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.9, 4.8), layout="constrained")
    cmap = LinearSegmentedColormap.from_list(
        "savings", ["#984b28", "#e5ab83", "#faf7ef", "#92c9cf", "#176a81"]
    )
    cmap.set_bad("#b9b9b9")
    surface = ax.pcolormesh(
        radii, radii, savings, shading="nearest", cmap=cmap,
        norm=TwoSlopeNorm(vcenter=0), edgecolors="none",
    )
    ax.plot([0, radii[-1]], [0, radii[-1]], "--", color="#27343a", lw=1)
    for key, label, marker, size in [
        ("best_separate", "Best separate radii", "*", 135),
        ("best_common", "Best common radius", "D", 50),
    ]:
        plan = result["benchmarks"][key]
        ax.scatter(
            radii[plan["clear_index"]], radii[plan["mixed_index"]],
            marker=marker, s=size, facecolor="white", edgecolor="#15242a",
            linewidth=1.25, label=label, clip_on=False, zorder=3,
        )
    plans = result["analytical_policies"]
    inverse = plans["inverse"]["radii_km"]
    if not np.allclose(inverse, plans["two_radius"]["radii_km"], atol=1e-5):
        raise ValueError("The analytical rules chose different radii for this example")
    ax.scatter(*inverse, marker="o", s=176, facecolor="none", edgecolor="#282828",
               linewidth=1.4, label="Analytical inverse and two-radius rules",
               clip_on=False, zorder=4)
    handles, labels = ax.get_legend_handles_labels()
    if np.any(np.isnan(savings)):
        handles.append(Patch(facecolor=cmap.get_bad()))
        labels.append("Infeasible")
    ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.015),
              frameon=False, ncol=1, labelspacing=0.45, handletextpad=0.4)
    ticks = [0, 0.5, 1, 1.5, radii[-1]]
    tick_labels = ["0", "0.5", "1.0", "1.5", f"{radii[-1]:.2f}"]
    ax.set(xticks=ticks, yticks=ticks, xticklabels=tick_labels, yticklabels=tick_labels,
           xlabel="Radius for clearable addresses (km)",
           ylabel="Radius for mixed addresses (km)", aspect="equal")
    fig.colorbar(surface, ax=ax, shrink=0.89, pad=0.04,
                 label="Savings relative to truck-only delivery (%)")
    fig.savefig(OUTPUT, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
