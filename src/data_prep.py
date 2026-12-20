"""Data loading, auditing, cleaning, and leakage-free feature engineering."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


RAW_DATA_PATH = Path("data/raw/telco_customer_churn.csv")
PROCESSED_DATA_PATH = Path("data/processed/telco_churn_clean.csv")

ADDON_SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def audit_raw_data(df: pd.DataFrame) -> dict:
    """Return a structured data-quality audit dictionary for the raw dataset."""
    blank_counts = (
        df.astype(str).apply(lambda col: col.str.strip().eq("")).sum().to_dict()
    )
    blank_counts = {k: int(v) for k, v in blank_counts.items() if v > 0}

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_customer_ids": int(df["customerID"].duplicated().sum())
        if "customerID" in df.columns
        else 0,
        "null_counts": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "blank_string_counts": blank_counts,
        "target_distribution": df["Churn"].value_counts(dropna=False).to_dict()
        if "Churn" in df.columns
        else {},
    }


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic, row-level domain features without data leakage."""
    out = df.copy()

    # Count of active add-on services
    out["NumAddOnServices"] = (
        out[ADDON_SERVICE_COLS].apply(lambda col: col.eq("Yes")).sum(axis=1)
    )

    # Whether customer uses an automatic payment method
    out["HasAutoPay"] = np.where(
        out["PaymentMethod"].astype(str).str.contains("automatic", case=False, na=False),
        "Yes",
        "No",
    )

    # Effective average monthly spend across tenure
    out["AvgMonthlySpend"] = np.where(
        out["tenure"] > 0,
        out["TotalCharges"] / out["tenure"],
        out["MonthlyCharges"],
    ).round(2)

    # Tenure cohorts for interpretability and segmentation
    out["TenureGroup"] = pd.cut(
        out["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12m", "13-24m", "25-48m", "49-72m"],
    ).astype(str)

    return out


def clean_telco_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco Customer Churn dataframe and add domain features."""
    cleaned = df.copy()

    # Strip leading/trailing whitespace from string columns
    obj_cols = cleaned.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    # Drop exact duplicate rows if any exist
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Drop non-predictive identifier
    if "customerID" in cleaned.columns:
        cleaned = cleaned.drop(columns=["customerID"])

    # Convert TotalCharges to numeric; blank strings (tenure == 0) become NaN
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    # Deterministic domain rule: new customers with tenure == 0 have 0.0 total charges
    zero_tenure_mask = cleaned["TotalCharges"].isna() & (cleaned["tenure"] == 0)
    cleaned.loc[zero_tenure_mask, "TotalCharges"] = 0.0

    # Standardize SeniorCitizen from 0/1 to No/Yes for consistent categorical handling
    if pd.api.types.is_numeric_dtype(cleaned["SeniorCitizen"]):
        cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].map({0: "No", 1: "Yes"})

    # Encode target Churn -> ChurnFlag (1 = Yes, 0 = No)
    if "Churn" in cleaned.columns:
        cleaned["ChurnFlag"] = cleaned["Churn"].map({"Yes": 1, "No": 0})
        cleaned = cleaned.drop(columns=["Churn"])

    cleaned = add_engineered_features(cleaned)
    return cleaned


def run_data_prep(
    raw_path: Path = RAW_DATA_PATH,
    processed_path: Path = PROCESSED_DATA_PATH,
) -> tuple[pd.DataFrame, dict]:
    """Load raw data, audit it, clean it, save processed CSV, and return both."""
    raw_df = pd.read_csv(raw_path)
    audit = audit_raw_data(raw_df)
    cleaned_df = clean_telco_data(raw_df)

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(processed_path, index=False)
    return cleaned_df, audit


if __name__ == "__main__":
    df_clean, audit_report = run_data_prep()
    print("Raw Audit:", audit_report)
    print("Cleaned Shape:", df_clean.shape)
    print("Remaining Nulls:", int(df_clean.isna().sum().sum()))
    print("Target Balance:\n", df_clean["ChurnFlag"].value_counts(normalize=True).round(4))
