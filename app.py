"""Interactive Streamlit Dashboard for Titanic EDA, Cleaning & Survival Insights."""

from __future__ import annotations

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from charts import (
    plot_box_plot,
    plot_correlation_heatmap,
    plot_count_plot,
    plot_histogram,
    plot_scatter_plot,
)
from data_processing import clean_titanic_data, load_raw_data


DATA_PATH = BASE_DIR / "titanic.csv"

st.set_page_config(
    page_title="Titanic EDA & Survival Insights",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def get_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, object]:
    """Load raw data and produce cleaned (IQR-capped and uncapped) versions."""
    raw_df = load_raw_data(DATA_PATH)
    cleaned_capped_df, report = clean_titanic_data(raw_df, cap_outliers=True)
    cleaned_uncapped_df, _ = clean_titanic_data(raw_df, cap_outliers=False)
    raw_view = raw_df.copy()
    raw_view["survived_label"] = raw_view["survived"].map({0: "Did Not Survive", 1: "Survived"})
    return raw_view, cleaned_uncapped_df, cleaned_capped_df, report


def _render_matplotlib(fig: plt.Figure) -> None:
    """Display a Matplotlib figure in Streamlit and close it cleanly."""
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def main() -> None:
    """Render the Streamlit dashboard."""
    raw_df, uncapped_df, capped_df, report = get_datasets()

    st.title("🚢 Titanic EDA & Survival Insights Dashboard")
    st.markdown(
        "End-to-end **Exploratory Data Analysis (EDA)** covering missing value imputation, "
        "duplicate removal, invalid value correction, **IQR outlier treatment**, and interactive visualizations."
    )

    # --- Sidebar Filters ---
    st.sidebar.header("🎛️ Dashboard Filters")
    dataset_mode = st.sidebar.radio(
        "Dataset Stage",
        options=[
            "Cleaned (IQR Capped)",
            "Cleaned (Outliers Kept)",
            "Raw Dataset",
        ],
        index=0,
    )

    if dataset_mode == "Cleaned (IQR Capped)":
        active_df = capped_df.copy()
    elif dataset_mode == "Cleaned (Outliers Kept)":
        active_df = uncapped_df.copy()
    else:
        active_df = raw_df.copy()

    class_options = ["First", "Second", "Third"]
    selected_classes = st.sidebar.multiselect(
        "Passenger Class",
        options=class_options,
        default=class_options,
    )

    sex_options = sorted(active_df["sex"].dropna().unique().tolist())
    selected_sex = st.sidebar.multiselect(
        "Gender",
        options=sex_options,
        default=sex_options,
    )

    town_options = sorted(active_df["embark_town"].dropna().unique().tolist())
    selected_towns = st.sidebar.multiselect(
        "Embarkation Town",
        options=town_options,
        default=town_options,
    )

    survival_filter = st.sidebar.selectbox(
        "Survival Status",
        options=["All", "Survived", "Did Not Survive"],
        index=0,
    )

    age_series = active_df["age"].dropna()
    min_age = float(age_series.min()) if not age_series.empty else 0.0
    max_age = float(age_series.max()) if not age_series.empty else 80.0
    age_range = st.sidebar.slider(
        "Age Range (Years)",
        min_value=float(int(min_age)),
        max_value=float(int(max_age) + 1),
        value=(float(int(min_age)), float(int(max_age) + 1)),
    )

    # Apply filters
    mask = (
        active_df["class"].isin(selected_classes)
        & active_df["sex"].isin(selected_sex)
        & (
            active_df["embark_town"].isin(selected_towns)
            | active_df["embark_town"].isna()
        )
        & (
            active_df["age"].between(age_range[0], age_range[1])
            | active_df["age"].isna()
        )
    )
    if survival_filter == "Survived":
        mask &= active_df["survived"] == 1
    elif survival_filter == "Did Not Survive":
        mask &= active_df["survived"] == 0

    filtered_df = active_df.loc[mask].copy()

    # --- Key Metrics ---
    st.subheader("📌 Key Metrics")
    total_passengers = len(filtered_df)
    total_base = len(active_df)
    survivors = int(filtered_df["survived"].sum()) if total_passengers else 0
    survival_rate = (survivors / total_passengers * 100) if total_passengers else 0.0
    avg_age = float(filtered_df["age"].mean()) if filtered_df["age"].notna().any() else 0.0
    median_fare = float(filtered_df["fare"].median()) if filtered_df["fare"].notna().any() else 0.0

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Passengers", f"{total_passengers:,}", f"of {total_base:,}")
    m2.metric("Survivors", f"{survivors:,}")
    m3.metric("Survival Rate", f"{survival_rate:.1f}%")
    m4.metric("Average Age", f"{avg_age:.1f} yrs")
    m5.metric("Median Fare", f"${median_fare:.2f}")

    if filtered_df.empty:
        st.warning("No records match the current sidebar filters. Please widen your selection.")
        return

    # --- Tabs ---
    tab_charts, tab_eda, tab_data = st.tabs(
        ["📊 Visual Analytics (5 Charts)", "🧹 EDA & IQR Outlier Report", "🗂️ Data Explorer"]
    )

    with tab_charts:
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("#### 1. Histogram")
            hist_col = st.selectbox("Select feature for Histogram", ["age", "fare"], key="hist_col")
            bins = st.slider("Number of Bins", 10, 45, 25, key="hist_bins")
            _render_matplotlib(plot_histogram(filtered_df, column=hist_col, bins=bins))

        with col_right:
            st.markdown("#### 2. Count Plot")
            count_cat = st.selectbox(
                "Group Count Plot by",
                ["class", "sex", "embark_town"],
                key="count_cat",
            )
            _render_matplotlib(plot_count_plot(filtered_df, category=count_cat))

        col_left2, col_right2 = st.columns(2)

        with col_left2:
            st.markdown("#### 3. Box Plot")
            box_val = st.selectbox("Numeric feature for Box Plot", ["fare", "age"], key="box_val")
            box_grp = st.selectbox("Group Box Plot by", ["class", "sex"], key="box_grp")
            _render_matplotlib(plot_box_plot(filtered_df, value_col=box_val, group_col=box_grp))

        with col_right2:
            st.markdown("#### 4. Scatter Plot")
            st.caption("Age vs. Fare colored by Survival Status")
            _render_matplotlib(plot_scatter_plot(filtered_df, x_col="age", y_col="fare"))

        st.markdown("#### 5. Correlation Heatmap")
        _render_matplotlib(plot_correlation_heatmap(filtered_df))

    with tab_eda:
        st.markdown("### Data Quality & Cleaning Summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw Rows", f"{report.raw_rows}", f"-{report.duplicates_removed} duplicates")
        c2.metric("Missing Cells Fixed", f"{sum(report.missing_before.values())}", "0 remaining")
        c3.metric("Invalid Fares (<= 0) Fixed", f"{report.invalid_fares_fixed}")
        c4.metric("IQR Outliers Capped", f"{int(report.iqr_table['outliers_detected'].sum())}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Missing Values Before Cleaning**")
            missing_df = pd.DataFrame(
                list(report.missing_before.items()),
                columns=["Column", "Missing Count"],
            )
            st.dataframe(missing_df, width="stretch", hide_index=True)
            st.info(
                f"Dropped column(s) with >50% nulls: **{', '.join(report.dropped_columns)}**. "
                "Imputed `age` via `(pclass, sex)` medians and `embarked`/`embark_town` via mode. "
                "Replaced `fare <= 0` with `pclass` positive median fare."
            )

        with col_b:
            st.markdown("**IQR Outlier Detection & Capping Thresholds**")
            st.dataframe(report.iqr_table, width="stretch", hide_index=True)

        st.markdown("### Before vs. After IQR Outlier Capping (Fare by Class)")
        b1, b2 = st.columns(2)
        with b1:
            _render_matplotlib(
                plot_box_plot(uncapped_df, value_col="fare", group_col="class", title_suffix=" (Before IQR)")
            )
        with b2:
            _render_matplotlib(
                plot_box_plot(capped_df, value_col="fare", group_col="class", title_suffix=" (After IQR)")
            )

    with tab_data:
        st.markdown("### Filtered Dataset Preview")
        st.dataframe(filtered_df.head(50), width="stretch")

        st.markdown("### Descriptive Statistics")
        st.dataframe(
            filtered_df[["survived", "pclass", "age", "sibsp", "parch", "fare"]].describe().round(2),
            width="stretch",
        )

        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Filtered Data as CSV",
            data=csv_bytes,
            file_name="titanic_filtered_eda.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
