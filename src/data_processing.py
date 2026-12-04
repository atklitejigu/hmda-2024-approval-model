"""Clean the 2024 HMDA file. Run from the project root: python3 -m src.data_processing"""
import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED, DATA_RAW

RAW_FILE = "hmda2024_dcmetro.csv"


def load_raw_data(filename):
    return pd.read_csv(DATA_RAW / filename)


def create_approval_flag(df):
    """Keep decided applications. Approved = originated (1) or approved, not accepted (2)."""
    df = df[df["action_taken"].isin([1, 2, 3])].copy()
    df["approval_flag"] = df["action_taken"].isin([1, 2]).astype(int)
    return df


def create_income_bins(df):
    """Income bins in thousands; missing or non positive income becomes Unknown."""
    income = df["income"].where(df["income"] > 0)
    df["income_bin"] = pd.cut(income, bins=[0, 75, 150, 250, np.inf],
                              labels=["<$75K", "$75K-$150K", "$150K-$250K", "$250K+"],
                              right=False)
    df["income_bin"] = df["income_bin"].cat.add_categories(["Unknown"]).fillna("Unknown")
    return df


def create_income_flag(df):
    df["income_flag"] = "Valid"
    df.loc[df["income"].isna(), "income_flag"] = "Missing"
    df.loc[df["income"] == 0, "income_flag"] = "Zero"
    df.loc[df["income"] < 0, "income_flag"] = "Negative"
    return df


def create_log_loan_amount(df):
    df["log_loan_amount"] = np.log(df["loan_amount"].where(df["loan_amount"] > 0))
    return df


def clean_race(df):
    labels = {
        "Black or African American": "Black",
        "2 or more minority races": "Mixed minority",
        "Native Hawaiian or Other Pacific Islander": "Pacific Islander",
        "American Indian or Alaska Native": "Native American",
    }
    df["race_cat"] = df["derived_race"].replace(labels)
    return df[df["race_cat"] != "Free Form Text Only"]


def main():
    df = load_raw_data(RAW_FILE)
    df = create_approval_flag(df)
    df = create_income_bins(df)
    df = create_income_flag(df)
    df = create_log_loan_amount(df)
    df = clean_race(df)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out = DATA_PROCESSED / "hmda_2024_dcmetro_clean.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} rows to {out}")


if __name__ == "__main__":
    main()
