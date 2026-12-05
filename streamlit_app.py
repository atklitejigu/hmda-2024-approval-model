"""Streamlit app for the 2024 HMDA approval model. Run: streamlit run streamlit_app.py"""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.insights import clean_variable_name

RESULTS = Path(__file__).resolve().parent / "outputs" / "model_results"
CHARTS = Path(__file__).resolve().parent / "outputs" / "charts"
MODELS = {
    "All applications": "full",
    "Excluding unknown income": "no_unknown",
}


def answer_question(query, df):
    """Answer common questions from the odds ratios using preset rules."""
    query = query.lower()
    race = df[df["clean_var"].str.startswith("Race: ")
              & (df["clean_var"] != "Race: Race Not Available")]
    income = df[df["clean_var"].str.startswith("Income: ")]

    if "income" in query:
        top = income.loc[income["odds_ratio"].idxmax()]
        return (f"Among White applicants, income {top['clean_var'].removeprefix('Income: ')} has the highest approval "
                f"odds, {top['odds_ratio']:.2f} times those of income under $75K.")
    if "race" in query or "disparit" in query:
        low = race.loc[race["odds_ratio"].idxmin()]
        return (f"At income under $75K, {low['clean_var'].removeprefix('Race: ')} applicants have "
                f"the lowest approval odds relative to White applicants: odds ratio "
                f"{low['odds_ratio']:.2f}, about {(1 - low['odds_ratio']) * 100:.0f}% lower odds. "
                "Small groups have wide confidence intervals; see the full model output. "
                "Other income levels add the interaction terms.")
    if "interaction" in query or "difference" in query:
        black = df[df["clean_var"].str.startswith("Black, income")]
        return ("Interaction terms show whether the race gap changes with income. For Black "
                "applicants they range from "
                f"{black['odds_ratio'].min():.2f} to {black['odds_ratio'].max():.2f}; values "
                "below 1 mean a wider gap than at income under $75K.")
    if "loan" in query:
        loan = df.loc[df["clean_var"] == "Loan amount (log)", "odds_ratio"].iloc[0]
        return (f"A one unit increase in log loan amount (roughly 2.7 times the loan size) "
                f"multiplies approval odds by {loan:.2f}.")
    return "Try a question about income, race disparities, interactions or loan size."


st.set_page_config(page_title="HMDA 2024 Approval Model", layout="wide")
st.title("Mortgage approval by race and income: 2024 HMDA, Arlington, Alexandria, Reston Division")
st.caption("Logistic regression of approval on race, income band, their interaction and loan size.")

choice = st.radio("Sample", list(MODELS), horizontal=True)
tag = MODELS[choice]

df = pd.read_csv(RESULTS / f"odds_{tag}.csv")
df = df[df["variable"] != "Intercept"].copy()
df["clean_var"] = df["variable"].apply(clean_variable_name)

st.subheader("Main effects")
st.image(str(CHARTS / f"main_effects_{tag}.png"), width=900)
st.subheader("Race x income interactions")
st.image(str(CHARTS / f"interactions_{tag}.png"), width=900)

st.subheader("Odds ratios")
table = df.set_index("clean_var")[["odds_ratio"]].rename(columns={"odds_ratio": "Odds ratio"})
table.index.name = "Variable"
st.dataframe(table.style.format("{:.3f}"), width="stretch", height=35 * (len(table) + 1) + 3)
st.caption("Comparison groups: White applicants with income under $75K. Race effects apply at "
           "income under $75K; interaction terms show how the gap changes at higher incomes.")

with st.expander("Full model output"):
    st.text((RESULTS / f"logit_{tag}_with_interaction.txt").read_text())

st.subheader("Ask about the results")
st.caption("Answers are computed from the odds ratios above using preset rules, "
           "not a language model.")
query = st.text_input("Ask about income, race disparities, interactions or loan size:")
if query:
    st.info(answer_question(query, df))
