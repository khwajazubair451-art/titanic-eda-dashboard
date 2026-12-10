"""Data loading, quality inspection, cleaning, and IQR outlier handling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pandas as pd


NUMERIC_EDA_COLS = ["survived", "pclass", "age", "sibsp", "parch", "fare"]
OUTLIER_COLS = ["age", "fare"]


@dataclass
class CleaningReport:
    """Summary metrics produced during the EDA data-cleaning pipeline."""

    raw_rows: int
    raw_cols: int
    duplicates_removed: int
    missing_before: dict[str, int]
    missing_after: dict[str, int]
    dropped_columns: list[str]
    invalid_fares_fixed: int
    invalid_ages_fixed: int
    iqr_table: pd.DataFrame
    cleaned_rows: int
    cleaned_cols: int


def load_raw_data(csv_path: str | Path) -> pd.DataFrame:
    """Load the raw Titanic CSV file."""
    return pd.read_csv(csv_path)


def compute_iqr_bounds(series: pd.Series) -> dict[str, float | int]:
    """Calculate Q1, Q3, IQR, fence bounds, and outlier count for a numeric series."""
    clean_s = series.dropna()
    q1 = float(clean_s.quantile(0.25))
    q3 = float(clean_s.quantile(0.75))
    iqr = q3 - q1
    raw_lower = q1 - 1.5 * iqr
    lower_bound = max(0.0, raw_lower)
    upper_bound = q3 + 1.5 * iqr
    outliers_low = int((clean_s < lower_bound).sum())
    outliers_high = int((clean_s > upper_bound).sum())
    return {
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "lower_bound": round(lower_bound, 4),
        "upper_bound": round(upper_bound, 4),
        "outliers_detected": outliers_low + outliers_high,
    }


def clean_titanic_data(
    raw_df: pd.DataFrame,
    cap_outliers: bool = True,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Run the full EDA cleaning pipeline: duplicates, missing values, invalid values, IQR outliers."""
    df = raw_df.copy()
    raw_rows, raw_cols = df.shape
    missing_before = {col: int(cnt) for col, cnt in df.isnull().sum().items() if cnt > 0}

    # 1. Remove exact duplicate rows
    duplicates_removed = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # 2. Handle missing values
    # 'deck' has >75% missing values, so dropping avoids noisy imputation.
    dropped_columns: list[str] = []
    if "deck" in df.columns and df["deck"].isnull().mean() > 0.5:
        df = df.drop(columns=["deck"])
        dropped_columns.append("deck")

    # Impute age using (pclass, sex) group medians, then global median as fallback
    group_age_medians = df.groupby(["pclass", "sex"])["age"].transform("median")
    df["age"] = df["age"].fillna(group_age_medians).fillna(df["age"].median())

    # Impute categorical embarkation columns with their mode
    for col in ("embarked", "embark_town"):
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode().iloc[0])

    # 3. Handle invalid values
    # Fares <= 0 are invalid for ticketed classes; replace with pclass median of positive fares
    invalid_fare_mask = df["fare"] <= 0
    invalid_fares_fixed = int(invalid_fare_mask.sum())
    if invalid_fares_fixed > 0:
        valid_fare_medians = (
            df.loc[df["fare"] > 0]
            .groupby("pclass")["fare"]
            .median()
        )
        df.loc[invalid_fare_mask, "fare"] = (
            df.loc[invalid_fare_mask, "pclass"].map(valid_fare_medians)
        )

    # Guard against impossible ages (< 0 or > 120)
    invalid_age_mask = (df["age"] < 0) | (df["age"] > 120)
    invalid_ages_fixed = int(invalid_age_mask.sum())
    if invalid_ages_fixed > 0:
        df.loc[invalid_age_mask, "age"] = df.loc[~invalid_age_mask, "age"].median()

    # 4. Detect and optionally cap outliers using the IQR method
    iqr_rows: list[dict[str, float | int | str]] = []
    for col in OUTLIER_COLS:
        stats = compute_iqr_bounds(df[col])
        iqr_rows.append({"feature": col, **stats})
        if cap_outliers:
            df[col] = df[col].clip(
                lower=stats["lower_bound"],
                upper=stats["upper_bound"],
            )

    iqr_table = pd.DataFrame(iqr_rows)
    df["survived_label"] = df["survived"].map({0: "Did Not Survive", 1: "Survived"})

    missing_after = {col: int(cnt) for col, cnt in df.isnull().sum().items() if cnt > 0}
    report = CleaningReport(
        raw_rows=raw_rows,
        raw_cols=raw_cols,
        duplicates_removed=duplicates_removed,
        missing_before=missing_before,
        missing_after=missing_after,
        dropped_columns=dropped_columns,
        invalid_fares_fixed=invalid_fares_fixed,
        invalid_ages_fixed=invalid_ages_fixed,
        iqr_table=iqr_table,
        cleaned_rows=df.shape[0],
        cleaned_cols=df.shape[1],
    )
    return df, report
