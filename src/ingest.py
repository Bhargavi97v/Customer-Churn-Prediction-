
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pandas as pd

# Define the required columns for the Telco Churn dataset
#If any column is missing, the pipeline stops early with a clear error instead of failing later in a confusing way
REQUIRED_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]


@dataclass(frozen=True)
class IngestConfig:
    raw_path: Path = Path("data/raw/telco_churn.csv")
    processed_dir: Path = Path("data/processed")
    save_processed: bool = True

# Validate that the dataframe has all required columns
def validate_schema(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}\n"
            f"Found columns: {list(df.columns)}"
        )

# Clean the TotalCharges column by converting it to numeric
def clean_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    """
    Telco churn datasets often store TotalCharges as string with blanks.
    Convert to numeric, coerce bad values to NaN.
    """
    out = df.copy()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    return out

# Generate a basic profile of the dataframe
def basic_profile(df: pd.DataFrame) -> dict:
    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "churn_rate": float((df["Churn"].astype(str).str.lower() == "yes").mean()),
        "missing_by_col": df.isna().mean().sort_values(ascending=False).to_dict(),
        "dtypes": df.dtypes.astype(str).to_dict(),
    }


def ingest(cfg: IngestConfig = IngestConfig()) -> tuple[pd.DataFrame, dict]:
    if not cfg.raw_path.exists():
        raise FileNotFoundError(
            f"Raw CSV not found at: {cfg.raw_path}\n"
            f"Place the dataset there or update IngestConfig.raw_path."
        )

    df = pd.read_csv(cfg.raw_path)
    validate_schema(df)

    df = clean_total_charges(df)

    profile = basic_profile(df)

    if cfg.save_processed:
        cfg.processed_dir.mkdir(parents=True, exist_ok=True)
        processed_path = cfg.processed_dir / "telco_churn_cleaned.csv"
        df.to_csv(processed_path, index=False)

    return df, profile


if __name__ == "__main__":
    df, profile = ingest()
    print("✅ Ingestion complete.")
    print(f"Rows: {profile['rows']} | Cols: {profile['cols']} | Churn rate: {profile['churn_rate']:.3f}")
    # Show top 5 missing columns
    missing_sorted = list(profile["missing_by_col"].items())[:5]
    print("Top missing columns (fraction):")
    for col, frac in missing_sorted:
        print(f"  - {col}: {frac:.3f}")
