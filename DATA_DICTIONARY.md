# Input data

Supply four main analytic files (`lica.csv`, `a4.csv`, `adni.csv`, `cads.csv`) and three BMI-source files (`lica_bmi.csv`, `a4_bmi.csv`, `adni_bmi.csv`). Each row is one eligible participant. Keep the original analytic row order; do not include direct identifiers.

| Field | Coding |
|---|---|
| p_tau217 | Finite assay concentration: pg/mL for LiCA, ADNI and CADS; U/mL for A4/LEARN |
| ab_pet | 0 = negative, 1 = positive |
| age | Years |
| sex | F or M |
| education | Years |
| apoe4 | 0 = noncarrier, 1 = carrier, blank = missing |
| age_t3 | Original cohort age tertile, coded 0, 1, 2 |
| edu_med | 0 = below original cohort median, 1 = at or above median |
| sex_m | 0 = female, 1 = male; agrees with sex |
| BMI | kg/m², required in BMI-source files only; missing allowed |

Biomarker, PET, age, sex, education and grouping fields must be complete. Missing APOE values are retained for factor-specific exclusions. Eligibility, visit selection, deduplication and original group formation are performed outside this repository.

BMI files contain the eligible cohorts before restriction, including missing BMI values. Age tertiles are defined before restriction. The analysis retains BMI from 18.5 to 35 inclusive and then recomputes the education median. Do not supply already restricted BMI samples.

Expected main sample sizes: LiCA 1605, A4/LEARN 1484, ADNI 1058, CADS 344. Expected BMI-restricted sizes: 1438, 1356, 940; corresponding APOE-complete sizes: 1438, 1354, 900. These reference counts are not imposed on other datasets.
