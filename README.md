# Mortgage Approval by Race and Income: 2024 HMDA, Arlington, Alexandria, Reston Division

Does the racial gap in mortgage approval shrink as income rises? This project fits logistic regression models of approval on race, income band, their interaction and loan size, using 2024 Home Mortgage Disclosure Act (HMDA) data for the Arlington, Alexandria, Reston metropolitan division (MSA/MD 11694), and presents the results in a Streamlit app.

## Key findings (all applications, 81,352 decisions)

* **Income is the strongest predictor.** Among White applicants, approval odds for income bands above $75K are 2.5 to 3.1 times those of applicants under $75K.
* **Race gaps remain after controlling for income and loan size.** At income under $75K, approval odds relative to White applicants are 0.66 for Black applicants and 0.52 for Asian applicants.
* **For Black applicants the gap widens at higher incomes.** The interaction terms are 0.77 at $150K to $250K (p = 0.005) and 0.66 above $250K (p < 0.001), so at the top band Black applicants' approval odds are about 0.44 times those of White applicants with the same income.
* Results are nearly identical when applications with unknown income are excluded (75,890 decisions).

## Data

Public 2024 HMDA loan level records for the Arlington, Alexandria, Reston metropolitan division (MSA/MD 11694), part of the DC metro area, from the [FFIEC Data Browser](https://ffiec.cfpb.gov/data-browser/). The raw and processed files are not included because of their size. Download the file, name it `hmda2024_dcmetro.csv` and place it in `data/raw/`.

## Method

1. **Sample:** decided applications only (originated, approved but not accepted, or denied). Approved = originated or approved but not accepted.
2. **Variables:** race from HMDA `derived_race` (free form text entries removed; "Race Not Available" kept as its own group); income in four bands plus Unknown for missing or non positive values; log of loan amount.
3. **Model:** logit of approval on race x income band plus log loan amount. Comparison group: White applicants with income under $75K. Fit twice: all applications, and excluding unknown income.

## Limitations

* Public HMDA data has no credit scores, assets or employment history, so the remaining gaps are differences in outcomes after these controls, not proof of discrimination.
* The model does not control for debt to income ratio, loan to value ratio or loan type. The [2025 follow up](https://github.com/atklitejigu/hmda-2025-approval-model) adds these controls and finds they explain about 44% of the Black and White gap.
* All loan purposes, lien positions and occupancy types are pooled.
* `derived_race` does not capture Hispanic ethnicity.
* Small groups (Pacific Islander, Native American, Mixed minority) have wide confidence intervals.

## Interactive app

The app shows both models, the charts, readable odds ratios, the full model output and a question box. The question box answers common questions (income, race disparities, interactions, loan size) from the odds ratios using preset rules; it does not use a language model.

## Project structure

```
src/
  config.py            paths
  data_processing.py   cleaning and variable construction
  modeling.py          logit models, odds ratios, charts
  insights.py          readable labels and largest effects
streamlit_app.py       interactive app
outputs/
  charts/              odds ratio charts for both models
  model_results/       model summaries and odds ratio tables
```

## How to run

```bash
pip3 install -r requirements.txt
python3 -m src.data_processing   # needs data/raw/hmda2024_dcmetro.csv
python3 -m src.modeling
streamlit run streamlit_app.py   # runs from the saved outputs alone
```

## Tools

Python (pandas, NumPy, statsmodels, Matplotlib), Streamlit
