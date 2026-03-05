"""
Standalone performance analysis script.
Reads results.json and generates comprehensive evaluation charts + prints summary.
Run: python analyze.py
"""
from __future__ import annotations

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from pathlib import Path

RESULTS_PATH = Path(__file__).parent / "results.json"
PLOT_DIR = Path(__file__).parent / "plots"
PLOT_DIR.mkdir(exist_ok=True)

MODELS = ["lgbm", "catboost", "interp", "ensemble"]
MODEL_LABELS = {"lgbm": "LightGBM", "catboost": "CatBoost",
                "interp": "Interpolation", "ensemble": "Ensemble"}
SPLITS = ["train", "val", "test"]
COLORS = {"train": "#4C9BE8", "val": "#F5A623", "test": "#E84C4C"}
MODEL_COLORS = ["#4C9BE8", "#F5A623", "#2ecc71", "#9b59b6"]


def load_results():
    with open(RESULTS_PATH) as f:
        return json.load(f)


# ── 1. MAE grouped bar chart ──────────────────────────────────────────────────
def plot_mae_comparison(res):
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(MODELS))
    w = 0.25
    for i, split in enumerate(SPLITS):
        vals = [res[split].get(m, {}).get("mae", 0) for m in MODELS]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=split.capitalize(),
                      color=COLORS[split], edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                    f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=11)
    ax.set_ylabel("MAE (seconds)", fontsize=11)
    ax.set_title("Mean Absolute Error by Model & Split", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "perf_mae_comparison.png", dpi=150)
    plt.close(fig)
    print("  Saved: perf_mae_comparison.png")


# ── 2. R² grouped bar chart ───────────────────────────────────────────────────
def plot_r2_comparison(res):
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(MODELS))
    w = 0.25
    for i, split in enumerate(SPLITS):
        vals = [res[split].get(m, {}).get("r2", 0) for m in MODELS]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=split.capitalize(),
                      color=COLORS[split], edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005 if v >= 0 else bar.get_height() - 0.04,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.axhline(1, color="green", linewidth=0.6, linestyle=":", alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=11)
    ax.set_ylabel("R²", fontsize=11)
    ax.set_title("R² Score by Model & Split", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "perf_r2_comparison.png", dpi=150)
    plt.close(fig)
    print("  Saved: perf_r2_comparison.png")


# ── 3. MAPE grouped bar chart ─────────────────────────────────────────────────
def plot_mape_comparison(res):
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(MODELS))
    w = 0.25
    for i, split in enumerate(SPLITS):
        vals = [res[split].get(m, {}).get("mape", 0) for m in MODELS]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=split.capitalize(),
                      color=COLORS[split], edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=11)
    ax.set_ylabel("MAPE (%)", fontsize=11)
    ax.set_title("Mean Absolute Percentage Error by Model & Split", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "perf_mape_comparison.png", dpi=150)
    plt.close(fig)
    print("  Saved: perf_mape_comparison.png")


# ── 4. Generalisation gap (val MAE / train MAE) ───────────────────────────────
def plot_generalization_gap(res):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: absolute MAE across splits per model (line chart)
    ax = axes[0]
    for m, c in zip(MODELS, MODEL_COLORS):
        vals = [res[s].get(m, {}).get("mae", 0) for s in SPLITS]
        ax.plot(SPLITS, vals, "o-", label=MODEL_LABELS[m], color=c, linewidth=2, markersize=7)
        for s, v in zip(SPLITS, vals):
            ax.annotate(f"{v:.0f}", (s, v), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8)
    ax.set_ylabel("MAE (seconds)", fontsize=11)
    ax.set_title("MAE Across Splits (Generalisation Curve)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # Right: overfitting ratio = test_mae / train_mae
    ax = axes[1]
    ratios = []
    for m in MODELS:
        tr = res["train"].get(m, {}).get("mae", 1)
        te = res["test"].get(m, {}).get("mae", 0)
        ratios.append(te / tr if tr > 0 else 0)
    bars = ax.barh([MODEL_LABELS[m] for m in MODELS], ratios,
                   color=MODEL_COLORS, edgecolor="white")
    ax.axvline(1.0, color="green", linestyle="--", linewidth=1.5, label="Perfect (ratio=1)")
    ax.axvline(2.0, color="orange", linestyle="--", linewidth=1.5, label="2× overfit threshold")
    ax.axvline(3.0, color="red", linestyle="--", linewidth=1.5, label="3× overfit threshold")
    for bar, v in zip(bars, ratios):
        ax.text(v + 0.05, bar.get_y() + bar.get_height() / 2,
                f"{v:.2f}×", va="center", fontsize=10)
    ax.set_xlabel("Test MAE / Train MAE", fontsize=11)
    ax.set_title("Overfitting Ratio (lower = better)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "perf_generalization.png", dpi=150)
    plt.close(fig)
    print("  Saved: perf_generalization.png")


# ── 5. All-metrics heatmap ────────────────────────────────────────────────────
def plot_metrics_heatmap(res):
    metrics = ["mae", "rmse", "mape", "r2"]
    metric_labels = ["MAE (s)", "RMSE (s)", "MAPE (%)", "R²"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, split in zip(axes, SPLITS):
        data = []
        for m in MODELS:
            row = [res[split].get(m, {}).get(k, 0) for k in metrics]
            data.append(row)
        data = np.array(data, dtype=float)

        # Normalise each metric column 0–1 for colour (R² already 0–1, others invert)
        norm = np.zeros_like(data)
        for col in range(data.shape[1]):
            col_min, col_max = data[:, col].min(), data[:, col].max()
            span = col_max - col_min if col_max != col_min else 1
            if col == 3:  # R² — higher is better
                norm[:, col] = (data[:, col] - col_min) / span
            else:          # MAE/RMSE/MAPE — lower is better
                norm[:, col] = 1 - (data[:, col] - col_min) / span

        im = ax.imshow(norm, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(metrics)))
        ax.set_xticklabels(metric_labels, rotation=20, ha="right", fontsize=9)
        ax.set_yticks(range(len(MODELS)))
        ax.set_yticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=10)
        ax.set_title(f"{split.capitalize()} Set", fontsize=12, fontweight="bold")
        for i in range(len(MODELS)):
            for j, k in enumerate(metrics):
                v = data[i, j]
                fmt = f"{v:.3f}" if k == "r2" else f"{v:.0f}" if k in ("mae", "rmse") else f"{v:.1f}%"
                ax.text(j, i, fmt, ha="center", va="center", fontsize=9,
                        color="black" if 0.3 < norm[i, j] < 0.8 else "white")

    fig.suptitle("Model Performance Heatmap (green = better)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "perf_heatmap.png", dpi=150)
    plt.close(fig)
    print("  Saved: perf_heatmap.png")


# ── 6. Summary table print ────────────────────────────────────────────────────
def print_evaluation(res):
    sep = "=" * 72
    print(f"\n{sep}")
    print("  PERFORMANCE EVALUATION — LATEST RUN")
    print(sep)

    hdr = f"  {'Model':<15} {'Split':<7} {'MAE (s)':>9} {'RMSE (s)':>10} {'MAPE':>8} {'R²':>8}"
    print(hdr)
    print("  " + "-" * 68)
    for m in MODELS:
        for s in SPLITS:
            d = res[s].get(m, {})
            flag = ""
            if s == "test" and d.get("r2", 1) < 0:
                flag = "  ← worse than mean!"
            elif s == "test" and d.get("mae", 0) > 3 * res["train"].get(m, {}).get("mae", 1):
                flag = "  ← overfit"
            print(f"  {MODEL_LABELS[m]:<15} {s:<7} {d.get('mae',0):>9.1f} "
                  f"{d.get('rmse',0):>10.1f} {d.get('mape',0):>7.1f}% "
                  f"{d.get('r2',0):>8.4f}{flag}")
        print("  " + "-" * 68)

    print(f"\n  {'BEST MODEL ON TEST SET':}")
    best_m = min(MODELS, key=lambda m: res["test"].get(m, {}).get("mae", float("inf")))
    best = res["test"][best_m]
    print(f"    → {MODEL_LABELS[best_m]}  |  MAE={best['mae']:.1f}s  "
          f"RMSE={best['rmse']:.1f}s  MAPE={best['mape']:.1f}%  R²={best['r2']:.4f}")

    print(f"\n  {'OVERFITTING ANALYSIS':}")
    for m in MODELS:
        tr_mae = res["train"].get(m, {}).get("mae", 1)
        te_mae = res["test"].get(m, {}).get("mae", 0)
        ratio = te_mae / tr_mae if tr_mae > 0 else 0
        verdict = "OK" if ratio < 2 else ("MODERATE" if ratio < 3 else "SEVERE")
        print(f"    {MODEL_LABELS[m]:<15}  train={tr_mae:.0f}s  test={te_mae:.0f}s  "
              f"ratio={ratio:.2f}×  [{verdict}]")

    print(f"\n{sep}\n")


def main():
    print("Loading results.json ...")
    res = load_results()

    print("Generating performance charts ...")
    plot_mae_comparison(res)
    plot_r2_comparison(res)
    plot_mape_comparison(res)
    plot_generalization_gap(res)
    plot_metrics_heatmap(res)

    print_evaluation(res)
    print(f"All charts saved to: {PLOT_DIR.resolve()}")


if __name__ == "__main__":
    main()
