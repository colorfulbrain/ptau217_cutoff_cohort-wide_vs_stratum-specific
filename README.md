# ptau217_cutoff_cohort-wide_vs_stratum-specific
assess whether stratum-specific ptau217 cutoff would improve identification of beta-amyloid positivity

# Plasma p-tau217 cutoff stratification analyses

Analysis code for **Cohort-Wide vs Stratum-Specific Plasma p-tau217 Cutoffs for Detecting Amyloid PET Positivity**.

## Run

Use Python 3.10 or 3.11 in a separate environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_analysis.py
```

Alternatively open `analysis.ipynb` with Jupyter from the repository root and run all cells in order. The script and notebook contain the same analysis cells. Provide all seven CSV files described in DATA_DICTIONARY.md. Override the default paths using PTAU217_DATA_DIR and PTAU217_OUTPUT_DIR environment variables. Generated tables and figures go to outputs/. Analyses use 2000 bootstrap samples and can take substantial time. Arial is requested for figures; if unavailable Matplotlib may substitute another font.

## Statistical definitions

- Single cutoff: negative-group 90th percentile; positive if concentration > cutoff. Stratum cutoffs fall back to the cohort-wide training cutoff with fewer than 10 negative training observations.
- Accuracy: five repeats of PET-stratified 10-fold CV, paired within factor-complete samples. Bootstrap uses fixed, repeat-averaged person-level correctness; no refitting.
- Incremental AUC: mean OOF probabilities per participant, compared with measured biomarker concentration. Fixed-score bootstrap CIs are conditional approximations.
- Dual cutoffs: positive-group 10th and negative-group 90th percentiles; inclusive gray-zone bounds. Paired exact McNemar comparisons use the same factor-complete participants.
- Gray-zone stability: resample people, refit bounds, retain original strata. Frequencies are descriptive, not hypothesis-test P values. Legacy reversed stratum bounds classify the entire stratum as indeterminate; this did not occur in original-sample reported strata.
- Youden sensitivity analysis is in-sample, with >= cutoff classification, highest tied maximizing threshold, and a minimum of 50 observations and both PET classes per stratum. It is not cross-validated.
- eTable 1 describes subgroup performance under cohort-wide thresholds. eTable 2 contains fixed-cutoff apparent accuracy. eTable 6 distinguishes whole BMI-cohort baseline accuracy from factor-specific paired baseline accuracy.



