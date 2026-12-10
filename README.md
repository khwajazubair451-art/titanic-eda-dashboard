# Titanic EDA & Interactive Survival Dashboard

An end-to-end **Exploratory Data Analysis (EDA)** and **Streamlit** dashboard project analyzing passenger demographics, ticket fares, data quality anomalies, and survival patterns on the Titanic dataset.

## Project Structure

- `app.py` — Interactive Streamlit dashboard with sidebar filters, KPI metrics, all 5 visualizations, and an EDA & IQR Outlier Audit tab
- `eda_analysis.py` — Standalone reproducible EDA script that cleans the dataset and exports labeled figures to `figures/`
- `data_processing.py` — Modular data cleaning pipeline (duplicates, missing values, invalid values, and IQR outlier handling)
- `charts.py` — Labeled Matplotlib visualization functions
- `titanic.csv` — Raw dataset (891 rows x 15 columns)
- `titanic_cleaned.csv` — Cleaned and IQR-treated dataset (784 rows x 15 columns)
- `figures/` — Exported PNG charts (histogram, count plot, box plot, scatter plot, correlation heatmap)
- `requirements.txt` — Python dependencies for local runs and Streamlit Cloud deployment

## EDA & Data Cleaning Pipeline

1. **Duplicate Removal**: Identified and removed **107** exact duplicate rows (`891 -> 784` rows).
2. **Missing Value Handling**:
   - Dropped `deck` (>77% missing values in raw data).
   - Imputed `age` (177 missing) using `(pclass, sex)` group medians.
   - Imputed `embarked` and `embark_town` (2 missing each) using the column mode.
3. **Invalid Value Handling**:
   - Detected **10** deduplicated records (15 raw) with non-positive ticket fares (`fare <= 0`) and replaced them with the median positive fare of each passenger's `pclass`.
4. **Outlier Treatment (IQR Method)**:
   - Computed $Q_1$, $Q_3$, and $\text{IQR} = Q_3 - Q_1$ for `age` and `fare`, applying standard $1.5 \times \text{IQR}$ fence bounds (non-negative lower bound `0.0`):
     - `age`: $Q_1 = 22.00$, $Q_3 = 38.00$, $\text{IQR} = 16.00$, upper bound = `62.00` (**15** outliers capped)
     - `fare`: $Q_1 = 8.05$, $Q_3 = 34.74$, $\text{IQR} = 26.69$, upper bound = `74.78` (**97** outliers capped)

## Visualizations Included

All 5 visualizations are labeled with titles, axis labels, units, and legends:
1. **Histogram** — Passenger Age / Fare distribution with mean and median lines
2. **Count Plot** — Survival breakdown across Passenger Class, Gender, or Embarkation Town
3. **Box Plot** — Fare / Age distribution across classes (with Before vs. After IQR comparison)
4. **Scatter Plot** — Age vs. Fare colored by Survival Status
5. **Correlation Heatmap** — Annotated Pearson correlation matrix across numeric features

## Run Locally

```bash
pip install -r requirements.txt
python eda_analysis.py
streamlit run app.py
```

## Live App

- **Streamlit Cloud**: *(https://titanic-eda-dashboard-gpjvbf6cb7dnx9bsvrwcag.streamlit.app/)*
