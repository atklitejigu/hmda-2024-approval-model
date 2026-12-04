"""Readable labels and rule-based insights from the saved odds ratios."""
import re

RACE = r"C\(race_cat, Treatment\(reference='White'\)\)\[T\.(.+?)\]"
INCOME = r"C\(income_bin, Treatment\(reference='<\$75K'\)\)\[T\.(.+?)\]"


def _income(level):
    return level.replace("-", " to ").replace("$250K+", "over $250K")


def clean_variable_name(var):
    """Turn a statsmodels term into a plain label."""
    race = re.search(RACE, var)
    income = re.search(INCOME, var)
    if race and income:
        return f"{race.group(1)}, income {_income(income.group(1))}"
    if race:
        return f"Race: {race.group(1)}"
    if income:
        return f"Income: {_income(income.group(1))}"
    return {"log_loan_amount": "Loan amount (log)"}.get(var, var)


def generate_insights(odds_df, n=5):
    """List the largest positive and negative effects, labels cleaned."""
    df = odds_df[odds_df["variable"] != "Intercept"].copy()
    df["clean_var"] = df["variable"].apply(clean_variable_name)
    df = df.sort_values("odds_ratio", ascending=False)

    insights = [f"{r.clean_var}: odds ratio {r.odds_ratio:.2f}"
                for r in df.head(n).itertuples()]
    insights += [f"{r.clean_var}: odds ratio {r.odds_ratio:.2f}"
                 for r in df.tail(n).iloc[::-1].itertuples()]
    return insights
