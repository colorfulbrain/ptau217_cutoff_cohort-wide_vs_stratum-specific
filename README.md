# ptau217_cutoff_cohort-wide_vs_stratum-specific
assess whether stratum-specific ptau217 cutoff would improve identification of beta-amyloid positivity

Code for *Cohort-Wide vs Stratum-Specific Plasma p-tau217 Cutoffs for Detecting Amyloid PET Positivity*.

## Contents

- `analysis.ipynb`: analyses, Table 1, eTables 1–6 and Figures 1–4.
- `run_analysis.py`: the same code in script form.
- `DATA_DICTIONARY.md`: input files and coding.
- `requirements.txt`: package dependencies.
- `environment_report.py`: records versions from the environment used to run the analyses.

Raw-data cleaning and participant-level data are not included. The notebook starts with prepared analytic CSV files. This release follows the author-provided notebook reported to run under Python 3.7.4; the exact package versions were not provided. Do not interpret requirements.txt as a tested environment lockfile.

## Run

Place the seven input CSV files in `data/` and start Jupyter from this repository directory. Open `analysis.ipynb`, restart the kernel and run all cells in order. Alternatively:

```bash
python -m pip install -r requirements.txt
python run_analysis.py
```

Use a separate environment. On Python 3.7, reuse the working study environment where possible. The dependency ranges also permit newer environments, which have not been validated against participant-level data. Results are written to `outputs/`. Bootstrap analyses can take considerable time. Arial is used for plotting when installed.

Set `PTAU217_DATA_DIR` and `PTAU217_OUTPUT_DIR` to override the default folders. Preserve analytic row order, strata, biomarker precision and missing APOE values. These affect reproducibility. After running in the intended environment, record the versions:

```bash
python environment_report.py
python -m pip freeze > requirements-lock.txt
```

Check the generated lockfile for local paths or private package URLs before sharing it. No historical version lockfile is supplied because the original package versions are unknown.

## Methods

Single cutoffs target 90% specificity using the negative-group 90th percentile; values strictly above the cutoff are positive. Accuracy uses five repeats of stratified 10-fold cross-validation. Accuracy CIs resample participants' fixed repeat-averaged correctness values, without refitting. Incremental AUC compares mean out-of-fold logistic probabilities with measured p-tau217 concentrations; its bootstrap also holds scores fixed.

Dual cutoffs use the positive-group 10th percentile and negative-group 90th percentile, with both boundaries included in the gray zone. Exact McNemar tests compare paired membership within the same factor-complete sample. Bootstrap stability reestimates bounds while retaining strata; frequencies are descriptive. Reversed stratum bounds retain the source implementation's all-indeterminate rule.

Youden analyses estimate and evaluate cutoffs in the same sample, with values at or above the cutoff positive. They are not cross-validated. Exploratory DeLong results and bootstrap tail measures are retained for provenance; they are not primary inferential results. eTable 6 distinguishes whole BMI-cohort accuracy from the factor-specific paired baseline accuracy.

## Data and reuse

Obtain participant data through the respective cohorts' approved access procedures. The code has no reuse license assigned yet; the authors should select one before public release. This package does not grant rights to cohort data.

## License

The analysis code is distributed under the MIT License.
Participant-level data are not included and remain subject to the access requirements of the respective cohorts.

If you use this code in your research, please cite the associated publication.

Repository: https://github.com/colorfulbrain/ptau217_cutoff_cohort-wide_vs_stratum-specific


