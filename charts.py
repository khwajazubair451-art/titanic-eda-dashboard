"""Reusable, clearly labeled Matplotlib chart builders for EDA and Streamlit."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PALETTE = {
    "primary": "#2563EB",
    "secondary": "#0EA5E9",
    "survived": "#10B981",
    "not_survived": "#EF4444",
    "accent": "#F59E0B",
    "neutral": "#475569",
}


def _apply_clean_style(ax: plt.Axes) -> None:
    """Apply consistent axis styling across all figures."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)


def plot_histogram(df: pd.DataFrame, column: str = "age", bins: int = 25) -> plt.Figure:
    """Create a labeled histogram with mean and median reference lines."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    values = df[column].dropna()

    ax.hist(
        values,
        bins=bins,
        color=PALETTE["primary"],
        edgecolor="white",
        alpha=0.85,
    )
    mean_val = float(values.mean())
    median_val = float(values.median())
    ax.axvline(mean_val, color=PALETTE["not_survived"], linestyle="--", linewidth=1.8, label=f"Mean: {mean_val:.2f}")
    ax.axvline(median_val, color=PALETTE["accent"], linestyle="-.", linewidth=1.8, label=f"Median: {median_val:.2f}")

    label_name = column.replace("_", " ").title()
    unit = " (USD)" if column == "fare" else " (Years)" if column == "age" else ""
    ax.set_title(f"Distribution of Passenger {label_name}", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(f"{label_name}{unit}", fontsize=11)
    ax.set_ylabel("Passenger Count", fontsize=11)
    ax.legend(frameon=True)
    _apply_clean_style(ax)
    fig.tight_layout()
    return fig


def plot_count_plot(
    df: pd.DataFrame,
    category: str = "class",
    hue: str = "survived_label",
) -> plt.Figure:
    """Create a grouped count plot with annotated bar counts."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    plot_df = df.copy()
    if hue not in plot_df.columns and "survived" in plot_df.columns:
        plot_df["survived_label"] = plot_df["survived"].map({0: "Did Not Survive", 1: "Survived"})

    order = ["First", "Second", "Third"] if category == "class" else sorted(plot_df[category].dropna().unique())
    counts = pd.crosstab(plot_df[category], plot_df[hue]).reindex(order).fillna(0)

    hue_cols = [col for col in ["Did Not Survive", "Survived"] if col in counts.columns]
    if not hue_cols:
        hue_cols = list(counts.columns)
    counts = counts[hue_cols]

    x = np.arange(len(counts.index))
    width = 0.36
    colors = [PALETTE["not_survived"], PALETTE["survived"]]

    for idx, col in enumerate(counts.columns):
        offset = (idx - (len(counts.columns) - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            counts[col].values,
            width=width,
            label=col,
            color=colors[idx % len(colors)],
            alpha=0.9,
            edgecolor="white",
        )
        for bar in bars:
            height = int(bar.get_height())
            ax.annotate(
                f"{height}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    cat_label = category.replace("_", " ").title()
    ax.set_title(f"Passenger Count by {cat_label} and Survival Status", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(cat_label, fontsize=11)
    ax.set_ylabel("Number of Passengers", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels([str(v).title() for v in counts.index], fontsize=10)
    ax.legend(title="Survival Status", frameon=True)
    _apply_clean_style(ax)
    fig.tight_layout()
    return fig


def plot_box_plot(
    df: pd.DataFrame,
    value_col: str = "fare",
    group_col: str = "class",
    title_suffix: str = "",
) -> plt.Figure:
    """Create a labeled box plot grouped by a categorical column."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    groups = ["First", "Second", "Third"] if group_col == "class" else sorted(df[group_col].dropna().unique())
    data = [df.loc[df[group_col] == grp, value_col].dropna().values for grp in groups]

    box = ax.boxplot(
        data,
        tick_labels=[str(g).title() for g in groups],
        patch_artist=True,
        medianprops={"color": "#1E293B", "linewidth": 2},
        whiskerprops={"color": PALETTE["neutral"]},
        capprops={"color": PALETTE["neutral"]},
        flierprops={"marker": "o", "markersize": 4, "markerfacecolor": PALETTE["accent"], "alpha": 0.65},
    )

    box_colors = ["#3B82F6", "#0EA5E9", "#6366F1"]
    for patch, color in zip(box["boxes"], box_colors * ((len(groups) // 3) + 1)):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    val_label = value_col.replace("_", " ").title()
    grp_label = group_col.replace("_", " ").title()
    unit = " (USD)" if value_col == "fare" else " (Years)" if value_col == "age" else ""
    ax.set_title(f"{val_label} Distribution by {grp_label}{title_suffix}", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(grp_label, fontsize=11)
    ax.set_ylabel(f"{val_label}{unit}", fontsize=11)
    _apply_clean_style(ax)
    fig.tight_layout()
    return fig


def plot_scatter_plot(
    df: pd.DataFrame,
    x_col: str = "age",
    y_col: str = "fare",
) -> plt.Figure:
    """Create a labeled scatter plot colored by survival status."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    plot_df = df.copy()
    if "survived_label" not in plot_df.columns:
        plot_df["survived_label"] = plot_df["survived"].map({0: "Did Not Survive", 1: "Survived"})

    status_styles = [
        ("Did Not Survive", PALETTE["not_survived"], "o"),
        ("Survived", PALETTE["survived"], "^"),
    ]
    for status, color, marker in status_styles:
        subset = plot_df[plot_df["survived_label"] == status]
        ax.scatter(
            subset[x_col],
            subset[y_col],
            c=color,
            marker=marker,
            alpha=0.72,
            edgecolors="white",
            linewidth=0.5,
            s=52,
            label=status,
        )

    x_label = x_col.replace("_", " ").title()
    y_label = y_col.replace("_", " ").title()
    y_vals = plot_df[y_col].dropna()
    if not y_vals.empty:
        y_min, y_max = float(y_vals.min()), float(y_vals.max())
        y_span = max(y_max - y_min, 1.0)
        ax.set_ylim(y_min - 0.05 * y_span, y_max + 0.20 * y_span)
    ax.set_title(f"{x_label} vs. {y_label} by Survival Status", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(f"{x_label} (Years)" if x_col == "age" else x_label, fontsize=11)
    ax.set_ylabel(f"{y_label} (USD)" if y_col == "fare" else y_label, fontsize=11)
    ax.legend(title="Outcome", loc="upper left", ncol=2, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Create an annotated correlation heatmap of numeric features."""
    numeric_cols = [
        c for c in ["survived", "pclass", "age", "sibsp", "parch", "fare"]
        if c in df.columns
    ]
    corr = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson Correlation (r)", fontsize=10)

    labels = [c.replace("_", " ").title() for c in corr.columns]
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)

    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            val = corr.values[i, j]
            text_color = "white" if abs(val) > 0.45 else "#0F172A"
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9.5,
                fontweight="bold",
            )

    ax.set_title("Correlation Heatmap of Numeric Features", fontsize=13, fontweight="bold", pad=14)
    fig.tight_layout()
    return fig
