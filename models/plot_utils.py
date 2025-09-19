"""Plotting utilities for PE cashflow prediction models."""

from typing import Optional, Tuple
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_forecasts(
    history_df: pd.DataFrame,
    fund_id: int,
    indirect_forecast: Tuple[np.ndarray, np.ndarray, np.ndarray],
    direct_forecast: Tuple[np.ndarray, np.ndarray, np.ndarray],
    period_length: float = 0.25,
    output_path: Optional[str] = None,
):
    """Plot historical vs indirect/direct cumulative forecasts."""
    nav_i, calls_i, dists_i = indirect_forecast
    nav_d, calls_d, dists_d = direct_forecast

    hist = history_df[history_df["fund_id"] == fund_id].sort_values("time")
    if hist.empty:
        raise ValueError(f"Fund {fund_id} not in dataframe")

    hist["cum_calls"] = hist["calls_pct"].cumsum()
    hist["cum_dists"] = hist["dists_pct"].cumsum()

    horizon = len(nav_i)
    t_last = hist["time"].iloc[-1]
    t_fore = t_last + np.arange(1, horizon + 1) * period_length

    fig, ax = plt.subplots(figsize=(10, 6))
    series = [
        ("Cum Calls %", hist["cum_calls"],
         np.cumsum(calls_i) + hist["cum_calls"].iloc[-1],
         np.cumsum(calls_d) + hist["cum_calls"].iloc[-1], "tab:blue"),
        ("Cum Dists %", hist["cum_dists"],
         np.cumsum(dists_i) + hist["cum_dists"].iloc[-1],
         np.cumsum(dists_d) + hist["cum_dists"].iloc[-1], "tab:orange"),
        ("NAV %", hist["nav_pct"], nav_i, nav_d, "tab:green"),
    ]
    for lbl, hist_y, ind_y, dir_y, col in series:
        ax.plot(hist["time"], hist_y, color=col, label=f"Hist {lbl}")
        ax.plot(t_fore, ind_y, "--", color=col, label=f"Indirect {lbl}")
        ax.plot(t_fore, dir_y,  ":", color=col, label=f"Direct {lbl}")

    ax.set(xlabel="Fund Age (years)", ylabel="% of Commitment",
           title=f"Fund {fund_id}: Historical & Forecast Cash-Flows")
    ax.grid(alpha=.3)
    ax.legend()

    if output_path:
        fig.savefig(output_path, dpi=150)
    return fig


def plot_convergence_curves(
    baseline_csv: Path,
    adv_csv: Optional[Path] = None,
    out_path: Optional[Path] = None,
    title: str = "Direct model convergence (baseline vs adversarial)",
    smooth: int = 1,
    logy: bool = False,
    label_base: str = "Baseline",
    label_other: str = "Adv",
):
    """Plot train/val/test losses (and GAN metrics if available) from history CSVs."""

    def _read_history(csv_path: Path) -> pd.DataFrame:
        df = pd.read_csv(csv_path)
        if "epoch" not in df.columns:
            raise ValueError(f"Missing 'epoch' column in {csv_path}")
        return df

    def _maybe_smooth(series: pd.Series, window: int) -> pd.Series:
        if window and window > 1:
            return series.rolling(window=window, center=True, min_periods=1).mean()
        return series

    baseline_csv = Path(baseline_csv)
    adv_csv = Path(adv_csv) if adv_csv else None
    base_df = _read_history(baseline_csv)
    adv_df = _read_history(adv_csv) if adv_csv else None

    cols = ["train_loss", "val_loss", "test_loss"]
    for c in cols:
        if c not in base_df.columns:
            raise ValueError(f"Baseline history missing '{c}' column: {baseline_csv}")
        if adv_df is not None and c not in adv_df.columns:
            raise ValueError(f"Adversarial history missing '{c}' column: {adv_csv}")

    # Figure layout: 2x2 grid, last panel for GAN metrics when adv provided
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    (ax_tr, ax_val), (ax_test, ax_gan) = axes

    # Helper to plot a single metric panel
    def plot_panel(ax, metric: str, ylabel: str):
        x_b = base_df["epoch"].values
        y_b = _maybe_smooth(base_df[metric], smooth)
        ax.plot(x_b, y_b, label=f"{label_base} {metric}", color="tab:blue", linewidth=1.8)

        if adv_df is not None:
            x_a = adv_df["epoch"].values
            y_a = _maybe_smooth(adv_df[metric], smooth)
            ax.plot(x_a, y_a, label=f"{label_other} {metric}", color="tab:red", linewidth=1.8)

        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        if logy:
            ax.set_yscale("log")

    # Plot panels
    plot_panel(ax_tr, "train_loss", "Train MSE (scaled)")
    plot_panel(ax_val, "val_loss", "Val MSE (scaled)")
    plot_panel(ax_test, "test_loss", "Test MSE (scaled)")

    # Best-epoch markers (by min val_loss)
    try:
        base_best_row = base_df["val_loss"].idxmin()
        ax_val.axvline(base_df.loc[base_best_row, "epoch"], color="tab:blue", linestyle=":", alpha=0.7)
    except Exception:
        pass
    if adv_df is not None:
        try:
            adv_best_row = adv_df["val_loss"].idxmin()
            ax_val.axvline(adv_df.loc[adv_best_row, "epoch"], color="tab:red", linestyle=":", alpha=0.7)
        except Exception:
            pass

    # Legends for top row panels
    ax_tr.legend(loc="best")
    ax_val.legend(loc="best")
    ax_test.legend(loc="best")

    # GAN metrics panel if available
    ax_gan.set_visible(False)
    if adv_df is not None and {"d_loss", "g_adv_loss"}.issubset(set(adv_df.columns)):
        ax_gan.set_visible(True)
        x_a = adv_df["epoch"].values
        d_loss = _maybe_smooth(adv_df["d_loss"], smooth)
        g_adv_loss = _maybe_smooth(adv_df["g_adv_loss"], smooth)
        ax_gan.plot(x_a, d_loss, label="Discriminator loss", color="tab:purple", linewidth=1.8)
        ax_gan.plot(x_a, g_adv_loss, label="Generator adv loss", color="tab:orange", linewidth=1.8)
        ax_gan.set_ylabel("GAN losses")
        ax_gan.set_xlabel("Epoch")
        ax_gan.grid(True, alpha=0.3)
        ax_gan.legend(loc="best")
    else:
        ax_gan.axis("off")

    # Titles and common X label
    ax_tr.set_title("Train loss")
    ax_val.set_title("Validation loss")
    ax_test.set_title("Test loss")
    for ax in (ax_tr, ax_val, ax_test):
        ax.set_xlabel("Epoch")

    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])

    if out_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        print(f"Saved figure to: {out_path}")

    return fig



def print_scenario_summary(
    nav_sims: np.ndarray,
    calls_sims: np.ndarray,
    dists_sims: np.ndarray,
    label: str = "Scenarios",
):
    """Quick stats (mean / 5th / 95th) for the last quarter of each path."""
    stats = [
        ("NAV %", nav_sims[:, -1]),
        ("Cum Calls %", calls_sims.cumsum(1)[:, -1]),
        ("Cum Dists %", dists_sims.cumsum(1)[:, -1]),
    ]
    print(f"\n{label} summary (final quarter):")
    for name, vec in stats:
        mean, p5, p95 = vec.mean(), *np.percentile(vec, (5, 95))
        print(f"  {name:<13} mean={mean:6.2f}, 5th={p5:6.2f}, 95th={p95:6.2f}")


def plot_forecast_scenarios(
    forecast_times: np.ndarray,
    base_nav: np.ndarray,
    base_calls: np.ndarray,
    base_dists: np.ndarray,
    nav_sims: np.ndarray,
    calls_sims: np.ndarray,
    dists_sims: np.ndarray,
    output_path: Optional[str] = None,
    n_plot: int = 50,
    cumulative: bool = False,
):
    """Plot simulated paths together with base forecast"""

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    titles = ["NAV %", "Cumulative Calls %" if cumulative else "Quarterly Calls %", "Cumulative Dists %" if cumulative else "Quarterly Dists %"]
    if cumulative:
        base_calls_plot = np.cumsum(base_calls)
        base_dists_plot = np.cumsum(base_dists)
        calls_sims_plot = calls_sims.cumsum(axis=1)
        dists_sims_plot = dists_sims.cumsum(axis=1)
    else:
        base_calls_plot = base_calls
        base_dists_plot = base_dists
        calls_sims_plot = calls_sims
        dists_sims_plot = dists_sims

    base_series = [base_nav, base_calls_plot, base_dists_plot]
    sims = [nav_sims, calls_sims_plot, dists_sims_plot]
    colors_base = ["tab:green", "tab:blue", "tab:orange"]

    rng = np.random.default_rng(0)
    idx = rng.choice(sims[0].shape[0], size=min(n_plot, sims[0].shape[0]), replace=False)

    for ax, title, base, sim_mat, c in zip(axes, titles, base_series, sims, colors_base):
        # sample paths
        for row in sim_mat[idx]:
            ax.plot(forecast_times, row, color=c, alpha=0.15, linewidth=1)
        # base forecast emphasised
        ax.plot(forecast_times, base, color=c, linewidth=2.5, label="Base forecast")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[-1].set_xlabel("Forecast horizon")
    fig.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150)
    return fig
