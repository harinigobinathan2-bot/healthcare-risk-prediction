# High-Risk Patient Prediction System

A Streamlit app with three pages: **Risk Prediction**, **Analytics Dashboard**,
and **Model Performance**.

## Run the application

From the project root:

```powershell
streamlit run src/app.py
```

The app reads the cleaned and source records in `datasets/`, loads the selected
saved prediction pipeline, and displays the supplied model comparison metrics.
It does not modify the source data or model artifacts.

## Test each page

1. **Risk Prediction:** keep the default profile and select **Check Risk**.
   Confirm the result card displays the predicted class, adverse-outcome
   probability, decision cutoff, and progress bar. Review the short lists of
   factors that raised and lowered the score. Expand **Technical details** for
   the chart, formula, and feature values. Confirm the progress bar does not
   repeat the probability label. Set diastolic pressure equal to or above
   systolic pressure and submit to confirm a clear validation error appears
   instead of a prediction. Change condition and confirm its matching single
   ICD-10 code is filled automatically.
2. **Analytics Dashboard:** open the page and confirm the KPIs and four charts
   render. Apply a filter, then use **Reset filters**. Choose a combination
   with no matching records to confirm the empty-state message.
3. **Model Performance:** confirm all four metrics appear in the comparison
   table and grouped bar chart, with Logistic Regression highlighted.

The adverse outcome rate uses records marked `adverse_outcome = 1`, which in
the supplied data represents Deteriorated and Deceased outcomes. Dashboard
summaries are descriptive and unadjusted.