"""Metrics, baselines and plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import pretty_feature

INK = "#1c2421"
FOREST = "#14532d"
GOLD = "#b45309"
MUTED = "#6b7280"
GRID = "#e7e1d5"
PAPER = "#faf7f0"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.alpha": 0.8,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "MAE": round(float(np.mean(np.abs(err))), 2),
        "RMSE": round(float(np.sqrt(np.mean(err**2))), 2),
        "MedAE": round(float(np.median(np.abs(err))), 2),
        "MAPE_pct": round(float(np.mean(np.abs(err) / y_true) * 100), 2),
        "R2": round(1 - ss_res / ss_tot, 4) if ss_tot > 0 else 0.0,
    }


def save_pred_vs_actual(y_true: np.ndarray, y_pred: np.ndarray, metrics: dict, path: str | Path) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.scatter(y_true / 1000, y_pred / 1000, s=14, alpha=0.45, color=FOREST, edgecolors="none")
    high = max(y_true.max(), y_pred.max()) / 1000 * 1.05
    ax.plot([0, high], [0, high], color=GOLD, lw=1.4, ls="--", label="perfect prediction")
    ax.set_xlim(0, high)
    ax.set_ylim(0, high)
    ax.set_xlabel("actual sale price ($ thousands)")
    ax.set_ylabel("predicted sale price ($ thousands)")
    ax.set_title("Predicted vs actual (test set)")
    ax.text(
        0.04,
        0.96,
        f"MAE ${metrics['MAE'] / 1000:.1f}k\nRMSE ${metrics['RMSE'] / 1000:.1f}k\nR² {metrics['R2']:.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        color=INK,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": PAPER, "edgecolor": GRID},
    )
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_residuals(y_true: np.ndarray, y_pred: np.ndarray, path: str | Path) -> None:
    _style()
    residuals = (y_true - y_pred) / 1000
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    ax.hist(residuals, bins=32, color=FOREST, alpha=0.85, edgecolor="white", linewidth=0.6)
    ax.axvline(0, color=GOLD, lw=1.4, ls="--")
    ax.set_xlabel("residual: actual − predicted ($ thousands)")
    ax.set_ylabel("houses")
    ax.set_title("Error distribution (test set)")
    ax.text(
        0.98,
        0.95,
        f"median ${np.median(residuals) * 1000:,.0f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color=MUTED,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_importance(importance: pd.Series, path: str | Path, top_n: int = 18) -> None:
    _style()
    top = importance.head(top_n).iloc[::-1]
    labels = [pretty_feature(name) for name in top.index]
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.barh(labels, top.values, color=FOREST, height=0.62)
    ax.set_xlabel("XGBoost gain importance")
    ax.set_title("What drives the estimate")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_learning_curve(evals: dict, best_iteration: int, path: str | Path) -> None:
    _style()
    train = evals["validation_0"]["rmse"]
    val = evals["validation_1"]["rmse"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(range(1, len(train) + 1), train, color=MUTED, lw=1.3, label="train")
    ax.plot(range(1, len(val) + 1), val, color=FOREST, lw=1.7, label="validation")
    ax.axvline(best_iteration + 1, color=GOLD, lw=1.2, ls="--")
    ax.annotate(
        f"best iteration {best_iteration + 1}",
        (best_iteration + 1, val[best_iteration]),
        textcoords="offset points",
        xytext=(8, 4),
        fontsize=8.5,
        color=INK,
    )
    ax.set_xlabel("boosting round")
    ax.set_ylabel("RMSE (log price)")
    ax.set_title("XGBoost learning curve")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
