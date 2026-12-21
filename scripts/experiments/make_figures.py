#!/usr/bin/env python3
"""Publication-quality figures for QuantumLens V2 numerical study.

All plots are labeled as model predictions. Scientific correctness over
decoration — no fabricated sensor data.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def fig_sensitivity_heatmap(rows: list[dict[str, str]], out: Path) -> None:
    """Dead-time × radius heatmaps for fixed / pair / unrestricted (%)."""
    hs = sorted({float(r["dead_time"]) for r in rows})
    rs = sorted({int(r["radius"]) for r in rows})
    metrics = [
        ("fixed_pct", "Best fixed V₁"),
        ("pair_pct", "Two-preset V₂"),
        ("unrestricted_pct", "Unrestricted V∞"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), constrained_layout=True)
    for ax, (key, title) in zip(axes, metrics):
        mat = np.zeros((len(hs), len(rs)), dtype=np.float64)
        for r in rows:
            i = hs.index(float(r["dead_time"]))
            j = rs.index(int(r["radius"]))
            mat[i, j] = float(r[key])
        im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0, vmax=55)
        ax.set_xticks(range(len(rs)), [str(x) for x in rs])
        ax.set_yticks(range(len(hs)), [f"{h:g}" for h in hs])
        ax.set_xlabel("Radius r")
        ax.set_ylabel("Dead time h")
        ax.set_title(title)
        for i in range(len(hs)):
            for j in range(len(rs)):
                ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", color="w", fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% regret")
    fig.suptitle("Sensitivity of max relative regret (model predictions)", fontsize=12)
    fig.savefig(out / "fig_sensitivity_heatmaps.png", bbox_inches="tight")
    fig.savefig(out / "fig_sensitivity_heatmaps.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_bars_h02(rows: list[dict[str, str]], out: Path) -> None:
    """PAPER-style bars at h=0.2 for r in {0,1,2,6}."""
    subset = [r for r in rows if abs(float(r["dead_time"]) - 0.2) < 1e-12]
    subset = sorted(subset, key=lambda r: int(r["radius"]))
    radii = [int(r["radius"]) for r in subset]
    x = np.arange(len(radii), dtype=np.float64)
    width = 0.25
    fig, ax = plt.subplots(figsize=(7.2, 4.0), constrained_layout=True)
    ax.bar(x - width, [float(r["fixed_pct"]) for r in subset], width, label="Fixed V₁")
    ax.bar(x, [float(r["pair_pct"]) for r in subset], width, label="Pair V₂")
    ax.bar(x + width, [float(r["unrestricted_pct"]) for r in subset], width, label="Unrestricted V∞")
    ax.set_xticks(x, [str(r) for r in radii])
    ax.set_xlabel("Error radius r")
    ax.set_ylabel("Max relative regret (%)")
    ax.set_title("Objectives at h = 0.2 (model predictions)")
    ax.legend(frameon=False)
    ax.set_ylim(0, 55)
    fig.savefig(out / "fig_objectives_h02_bars.png", bbox_inches="tight")
    fig.savefig(out / "fig_objectives_h02_bars.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_crossed_controls(rows: list[dict[str, str]], out: Path) -> None:
    labels = [f"{r['menu']}\n{r['selector']}" for r in rows]
    vals = [100.0 * float(r["regret"]) for r in rows]
    fig, ax = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)
    colors = []
    for r in rows:
        if r["selector"] == "Point":
            colors.append("#b35c37")
        elif r["selector"] == "Robust":
            colors.append("#2f6f6a")
        else:
            colors.append("#4a4a4a")
    ax.barh(range(len(labels)), vals, color=colors)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Max relative regret at eval radius 1 (%)")
    ax.set_title("Crossed menu × selector controls (model predictions)")
    for i, v in enumerate(vals):
        ax.text(v + 0.5, i, f"{v:.2f}%", va="center", fontsize=8)
    ax.set_xlim(0, max(vals) * 1.15)
    fig.savefig(out / "fig_crossed_menu_selector.png", bbox_inches="tight")
    fig.savefig(out / "fig_crossed_menu_selector.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_gain_from_robust(rows: list[dict[str, str]], out: Path) -> None:
    """Highlight selector vs menu contribution on Menu P/B (PAPER separation)."""
    by = {(r["menu"], r["selector"]): float(r["regret"]) for r in rows}
    steps = [
        ("Fixed ABBA", by[("Fixed_ABBA", "Constant")]),
        ("Menu P · Point", by[("Menu_P", "Point")]),
        ("Menu P · Robust", by[("Menu_P", "Robust")]),
        ("Menu B · Robust", by[("Menu_B", "Robust")]),
        ("All 924 · Robust", by[("All_924", "Robust")]),
    ]
    names = [s[0] for s in steps]
    vals = [100.0 * s[1] for s in steps]
    fig, ax = plt.subplots(figsize=(7.5, 4.0), constrained_layout=True)
    ax.plot(range(len(names)), vals, marker="o", color="#1f4e5f", linewidth=2)
    ax.set_xticks(range(len(names)), names, rotation=20, ha="right")
    ax.set_ylabel("Max relative regret (%)")
    ax.set_title("Ablation path at radius 1, h = 0.2 (model predictions)")
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.2f}%", (i, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_ylim(0, max(vals) * 1.2)
    fig.savefig(out / "fig_ablation_path.png", bbox_inches="tight")
    fig.savefig(out / "fig_ablation_path.pdf", bbox_inches="tight")
    plt.close(fig)


def write_figure_manifest(out: Path, data_dir: Path) -> None:
    manifest = {
        "label": "model_prediction",
        "disclaimer": "Figures visualize numerical model predictions only — not sensor readings.",
        "data_sources": {
            "sensitivity": str(data_dir / "sensitivity_full.csv"),
            "crossed": str(data_dir / "crossed_controls.csv"),
            "negative_results": str(data_dir / "negative_results.json"),
        },
        "figures": [
            "fig_sensitivity_heatmaps.png",
            "fig_sensitivity_heatmaps.pdf",
            "fig_objectives_h02_bars.png",
            "fig_objectives_h02_bars.pdf",
            "fig_crossed_menu_selector.png",
            "fig_crossed_menu_selector.pdf",
            "fig_ablation_path.png",
            "fig_ablation_path.pdf",
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="Directory with ablation CSVs")
    p.add_argument("--out", type=Path, required=True, help="Figure output directory")
    args = p.parse_args(argv)
    data = args.data
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    _style()

    sens = _load_csv(data / "sensitivity_full.csv")
    crossed = _load_csv(data / "crossed_controls.csv")
    fig_sensitivity_heatmap(sens, out)
    fig_bars_h02(sens, out)
    fig_crossed_controls(crossed, out)
    fig_gain_from_robust(crossed, out)
    write_figure_manifest(out, data)
    print(f"wrote figures under {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
