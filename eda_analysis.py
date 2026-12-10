"""Standalone EDA script: explores raw data, cleans anomalies, and saves all 5 charts."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from charts import (
    plot_box_plot,
    plot_correlation_heatmap,
    plot_count_plot,
    plot_histogram,
    plot_scatter_plot,
)
from data_processing import clean_titanic_data, load_raw_data


BASE_DIR = Path(__file__).resolve().parent
RAW_CSV = BASE_DIR / "titanic.csv"
CLEANED_CSV = BASE_DIR / "titanic_cleaned.csv"
FIGURES_DIR = BASE_DIR / "figures"


def run_eda() -> None:
    """Execute full EDA pipeline, print audit summary, and export cleaned CSV + charts."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = load_raw_data(RAW_CSV)

    print("=== 1. RAW DATASET OVERVIEW ===")
    print(f"Shape: {raw_df.shape[0]} rows x {raw_df.shape[1]} columns")
    print("\nMissing values (before cleaning):")
    print(raw_df.isnull().sum()[raw_df.isnull().sum() > 0])
    print(f"\nExact duplicate rows: {raw_df.duplicated().sum()}")
    print(f"Invalid fare (<= 0) records: {(raw_df['fare'] <= 0).sum()}")

    cleaned_df, report = clean_titanic_data(raw_df, cap_outliers=True)
    cleaned_df.to_csv(CLEANED_CSV, index=False)

    print("\n=== 2. CLEANING SUMMARY ===")
    print(f"Duplicates removed: {report.duplicates_removed}")
    print(f"Dropped high-null columns: {report.dropped_columns}")
    print(f"Invalid fares replaced with class median: {report.invalid_fares_fixed}")
    print(f"Invalid ages fixed: {report.invalid_ages_fixed}")
    print(f"Missing values remaining: {report.missing_after or 'None (0)'}")
    print(f"Cleaned shape: {report.cleaned_rows} rows x {report.cleaned_cols} columns")

    print("\n=== 3. IQR OUTLIER BOUNDS (CAPPED) ===")
    print(report.iqr_table.to_string(index=False))

    print("\n=== 4. SUMMARY STATISTICS (CLEANED) ===")
    print(cleaned_df[["survived", "pclass", "age", "sibsp", "parch", "fare"]].describe().round(2))

    # Generate all 5 required labeled visualizations
    chart_specs = [
        ("01_histogram_age.png", plot_histogram(cleaned_df, column="age")),
        ("02_countplot_survival_by_class.png", plot_count_plot(cleaned_df, category="class")),
        ("03_boxplot_fare_by_class.png", plot_box_plot(cleaned_df, value_col="fare", group_col="class", title_suffix=" (IQR Capped)")),
        ("04_scatterplot_age_vs_fare.png", plot_scatter_plot(cleaned_df, x_col="age", y_col="fare")),
        ("05_correlation_heatmap.png", plot_correlation_heatmap(cleaned_df)),
    ]

    for filename, fig in chart_specs:
        out_path = FIGURES_DIR / filename
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    run_eda()
