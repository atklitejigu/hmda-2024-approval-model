"""Fit the race x income logit models. Run from the project root: python3 -m src.modeling"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src.config import DATA_PROCESSED, OUTPUT_CHARTS, OUTPUT_MODELS
from src.insights import clean_variable_name, generate_insights

FORMULA = """approval_flag ~ C(race_cat, Treatment(reference='White'))
    * C(income_bin, Treatment(reference='<$75K')) + log_loan_amount"""


def load_data():
    return pd.read_csv(DATA_PROCESSED / "hmda_2024_dcmetro_clean.csv")


def run_logit(df):
    return smf.logit(FORMULA, data=df).fit(disp=False)


def save_results(results, summary_file, odds_file):
    (OUTPUT_MODELS / summary_file).write_text(results.summary().as_text())
    pd.DataFrame({
        "variable": results.params.index,
        "coefficient": results.params.values,
        "odds_ratio": np.exp(results.params.values),
    }).to_csv(OUTPUT_MODELS / odds_file, index=False)


def plot_odds_ratios(results, filename, include_interactions=False):
    odds = np.exp(results.params).drop("Intercept")
    is_interaction = odds.index.str.contains(":")
    odds = odds[is_interaction if include_interactions else ~is_interaction].sort_values()

    plt.figure(figsize=(10, 8))
    plt.barh([clean_variable_name(v).replace("$", r"\$") for v in odds.index], odds.values)
    plt.axvline(1, linestyle="--", color="grey")
    plt.title("Odds ratios" + (" (race x income interactions)" if include_interactions
                               else " (main effects)"))
    plt.xlabel("Odds ratio (1 = same odds as the comparison group)")
    plt.tight_layout()
    plt.savefig(OUTPUT_CHARTS / filename)
    plt.close()


def fit_and_save(df, tag):
    results = run_logit(df)
    save_results(results, f"logit_{tag}_with_interaction.txt", f"odds_{tag}.csv")
    plot_odds_ratios(results, f"main_effects_{tag}.png")
    plot_odds_ratios(results, f"interactions_{tag}.png", include_interactions=True)
    print(f"\n{tag}: {int(results.nobs):,} applications")
    for line in generate_insights(pd.read_csv(OUTPUT_MODELS / f"odds_{tag}.csv")):
        print(" ", line)


def main():
    df = load_data()
    fit_and_save(df, "full")
    fit_and_save(df[df["income_bin"] != "Unknown"].copy(), "no_unknown")


if __name__ == "__main__":
    main()
