"""Run from the repository root with prepared analytic CSV files."""
import matplotlib
matplotlib.use("Agg")


# Plasma p-tau217 cutoffs
from pathlib import Path
import os
import numpy as np
import pandas as pd
DATA_DIR = Path(os.environ.get('PTAU217_DATA_DIR', 'data')).resolve()
OUTPUT_DIR = Path(os.environ.get('PTAU217_OUTPUT_DIR', 'outputs')).resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_analytic_cohort(name, bmi=False):
    path = DATA_DIR / (name + '_bmi.csv' if bmi else name + '.csv')
    d = pd.read_csv(path)
    required = ['p_tau217', 'ab_pet', 'age', 'sex', 'education', 'apoe4', 'age_t3', 'edu_med', 'sex_m']
    if bmi:
        required += ['BMI']
    missing = sorted(set(required) - set(d.columns))
    if missing:
        raise ValueError('Missing analytic columns in {}: {}'.format(path.name, missing))
    if d[['p_tau217', 'ab_pet', 'age', 'sex', 'education']].isna().any().any():
        raise ValueError('Prepared analytic data must have complete biomarker, PET and demographic fields.')
    if not d.ab_pet.isin([0, 1]).all() or d.ab_pet.nunique() != 2:
        raise ValueError('PET status must contain both 0 and 1.')
    if not np.isfinite(d.p_tau217).all():
        raise ValueError('Biomarker values must be finite.')
    for col, levels in [('sex', ['F', 'M']), ('sex_m', [0, 1]), ('edu_med', [0, 1]), ('age_t3', [0, 1, 2]), ('apoe4', [0, 1])]:
        if not d[col].dropna().isin(levels).all():
            raise ValueError('Unexpected coding in {}.'.format(col))
    if d[['age_t3', 'edu_med', 'sex_m']].isna().any().any():
        raise ValueError('Prepared strata must be complete.')
    if not (d.sex_m == d.sex.map({'F': 0, 'M': 1})).all():
        raise ValueError('sex and sex_m must agree.')
    return d
lica = load_analytic_cohort('lica')
a4 = load_analytic_cohort('a4')
adni = load_analytic_cohort('adni')
cads = load_analytic_cohort('cads')


# Cohort summaries
from scipy.stats import kruskal, chi2_contingency

def cohort_descriptives(df, name):
    n = len(df)
    n_pos = int(df.ab_pet.sum())
    n_neg = n - n_pos
    age_m, age_sd = (df.age.mean(), df.age.std())
    men = int((df.sex == 'M').sum())
    men_pct = men / n * 100
    apoe = df['apoe4']
    if not apoe.dropna().isin([0, 1]).all():
        raise ValueError(f'{name}: apoe4 must contain only 0, 1, or NaN')
    e4_known = int(apoe.notna().sum())
    e4_missing = int(apoe.isna().sum())
    e4 = int(apoe.eq(1).sum())
    e4_pct = e4 / e4_known * 100 if e4_known else float('nan')
    pt_med = df.p_tau217.median()
    pt_q1, pt_q3 = df.p_tau217.quantile([0.25, 0.75]).values
    print(f'\n=== {name} (N={n}) ===')
    print(f'  Aβ+: {n_pos} ({n_pos / n * 100:.1f}%);  Aβ-: {n_neg} ({n_neg / n * 100:.1f}%)')
    print(f'  Age: mean {age_m:.1f} (SD {age_sd:.1f})')
    print(f'  Men: {men} ({men_pct:.1f}%)')
    print(f'  APOE e4+: {e4}/{e4_known} ({e4_pct:.1f}%); missing: {e4_missing}')
    print(f'  p-tau217: median {pt_med:.3f} (IQR {pt_q1:.3f}-{pt_q3:.3f})')
for name, df in [('LiCA', lica), ('A4/LEARN', a4), ('ADNI', adni), ('CADS', cads)]:
    cohort_descriptives(df, name)
all_df = pd.concat([lica.assign(cohort='LiCA'), a4.assign(cohort='A4/LEARN'), adni.assign(cohort='ADNI'), cads.assign(cohort='CADS')])
kw = kruskal(*[g.age for _, g in all_df.groupby('cohort')])
print(f'\nKruskal-Wallis age across cohorts: H={kw.statistic:.2f}, P={kw.pvalue:.4f}')
for var, label in [('sex', 'men'), ('apoe4', 'APOE e4')]:
    ct = pd.crosstab(all_df.cohort, all_df[var])
    chi2, p, dof, _ = chi2_contingency(ct)
    print(f'Chi-square {label}: chi2={chi2:.2f}, dof={dof}, P={p:.4f}')


# Table 1
import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu, chi2_contingency
import statsmodels.api as sm

def fmt_median_iqr(series, decimals=1):
    values = series.dropna()
    if values.empty:
        return '—'
    med = values.median()
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    return f'{med:.{decimals}f} ({q1:.{decimals}f}–{q3:.{decimals}f})'

def fmt_n_pct(n, total, decimals=1):
    if total == 0:
        return '—'
    return f'{n} ({100 * n / total:.{decimals}f})'

def fmt_n_over_total(n, total, decimals=1):
    if total == 0:
        return '—'
    return f'{n}/{total} ({100 * n / total:.{decimals}f})'

def fmt_p(p):
    if not np.isfinite(p):
        return '—'
    if p < 0.001:
        return '<.001'
    if p > 0.99:
        return '>.99'
    decimals = 3 if p < 0.01 else 2
    return f'{p:.{decimals}f}'.lstrip('0')

def fmt_or(or_v, lo, hi, p):
    """Interaction OR (95% CI), P = .xx。"""
    p_text = fmt_p(p)
    if p_text == '—':
        p_label = 'P = —'
    elif p_text.startswith('<'):
        p_label = f'P < {p_text[1:]}'
    elif p_text.startswith('>'):
        p_label = f'P > {p_text[1:]}'
    else:
        p_label = f'P = {p_text}'
    return f'{or_v:.2f} ({lo:.2f}–{hi:.2f}), {p_label}'

def mw_p(a, b):
    a = a.dropna()
    b = b.dropna()
    if a.empty or b.empty:
        return np.nan
    return mannwhitneyu(a, b, alternative='two-sided').pvalue

def chi2_p(counts):
    counts = np.asarray(counts, dtype=int)
    if (counts.sum(axis=0) == 0).any():
        return np.nan
    if (counts.sum(axis=1) == 0).any():
        return np.nan
    return chi2_contingency(counts)[1]

def table1_prepare_factors(df):
    d = df.copy()
    required = ['p_tau217', 'ab_pet', 'age', 'sex', 'education', 'apoe4']
    missing = [col for col in required if col not in d.columns]
    if missing:
        raise ValueError('Required columns or results are missing.')
    for col in ['p_tau217', 'ab_pet', 'age', 'education', 'apoe4']:
        d[col] = pd.to_numeric(d[col], errors='raise')
    if not d['ab_pet'].dropna().isin([0, 1]).all():
        raise ValueError('PET status must contain valid binary outcomes.')
    if not d['sex'].dropna().isin(['F', 'M']).all():
        raise ValueError('Unexpected sex coding.')
    if not d['apoe4'].dropna().isin([0, 1]).all():
        raise ValueError('APOE status must be 0, 1, or missing.')
    d = d.dropna(subset=['p_tau217', 'ab_pet']).copy()
    d['ab_pet'] = d['ab_pet'].astype(int)
    if not np.isfinite(d['p_tau217']).all():
        raise ValueError('Values must be finite.')
    if 'age_t3' not in d.columns:
        raise ValueError('Check age-tertile coding (0, 1, 2).')
    age_group = d['age_t3']
    if pd.api.types.is_numeric_dtype(age_group.dtype):
        age_codes = pd.to_numeric(age_group, errors='raise').astype(float)
    else:
        labels = age_group.astype(str).str.strip()
        labels = labels.where(age_group.notna(), np.nan)
        observed = set(labels.dropna().unique())
        if observed.issubset({'T1', 'T2', 'T3'}):
            age_codes = labels.map({'T1': 0, 'T2': 1, 'T3': 2}).astype(float)
        else:
            age_codes = pd.to_numeric(labels, errors='raise').astype(float)
    observed_codes = set(age_codes.dropna().unique())
    if observed_codes == {1.0, 2.0, 3.0}:
        age_codes = age_codes - 1
    if not age_codes.dropna().isin([0, 1, 2]).all():
        raise ValueError('Check age-tertile coding (0, 1, 2).')
    d['age_t3'] = age_codes
    d['sex_m'] = d['sex'].map({'F': 0.0, 'M': 1.0})
    if 'edu_med' not in d.columns:
        median_education = d['education'].median()
        d['edu_med'] = (d['education'] >= median_education).astype(float).where(d['education'].notna())
    else:
        d['edu_med'] = pd.to_numeric(d['edu_med'], errors='raise').astype(float)
        if not d['edu_med'].dropna().isin([0, 1]).all():
            raise ValueError('Education groups must be 0, 1, or missing.')
        d.loc[d['education'].isna(), 'edu_med'] = np.nan
    return d

def cohort_rows(d, name, unit, pt_decimals=3):
    neg = d.loc[d['ab_pet'] == 0]
    pos = d.loc[d['ab_pet'] == 1]
    rows = [[f'{name} (N = {len(d):,}; Aβ− = {len(neg):,}, Aβ+ = {len(pos):,})', '', '', '', '']]
    rows.append(['Age, median (IQR), y', fmt_median_iqr(neg['age'], 1), fmt_median_iqr(pos['age'], 1), fmt_p(mw_p(neg['age'], pos['age'])), ''])

    def sex_counts(sub):
        female = int(sub['sex'].eq('F').sum())
        male = int(sub['sex'].eq('M').sum())
        return (female, male)
    f_neg, m_neg = sex_counts(neg)
    f_pos, m_pos = sex_counts(pos)
    rows.append(['Sex, female, No. (%)', fmt_n_pct(f_neg, f_neg + m_neg), fmt_n_pct(f_pos, f_pos + m_pos), fmt_p(chi2_p([[f_neg, m_neg], [f_pos, m_pos]])), ''])
    rows.append(['Education, median (IQR), y', fmt_median_iqr(neg['education'], 0), fmt_median_iqr(pos['education'], 0), fmt_p(mw_p(neg['education'], pos['education'])), ''])

    def apoe_counts(sub):
        carrier = int(sub['apoe4'].eq(1).sum())
        noncarrier = int(sub['apoe4'].eq(0).sum())
        known = carrier + noncarrier
        return (carrier, noncarrier, known)
    c_neg, nc_neg, known_neg = apoe_counts(neg)
    c_pos, nc_pos, known_pos = apoe_counts(pos)
    rows.append(['APOE ε4 carrier, No./total No. (%)', fmt_n_over_total(c_neg, known_neg), fmt_n_over_total(c_pos, known_pos), fmt_p(chi2_p([[c_neg, nc_neg], [c_pos, nc_pos]])), ''])
    rows.append([f'p-tau217, median (IQR), {unit}', fmt_median_iqr(neg['p_tau217'], pt_decimals), fmt_median_iqr(pos['p_tau217'], pt_decimals), fmt_p(mw_p(neg['p_tau217'], pos['p_tau217'])), ''])
    return rows

def interaction_or(d, factor):
    sub = d.dropna(subset=[factor, 'p_tau217', 'ab_pet']).copy()
    if sub['ab_pet'].nunique() != 2:
        raise ValueError('PET status must contain valid binary outcomes.')
    if sub[factor].nunique() < 2:
        raise ValueError('At least two observed levels are required.')
    pt_sd = sub['p_tau217'].std(ddof=1)
    if not np.isfinite(pt_sd) or pt_sd <= 0:
        raise ValueError('Biomarker SD must be positive and finite.')
    pt_z = ((sub['p_tau217'] - sub['p_tau217'].mean()) / pt_sd).to_numpy(dtype=float)
    fac = sub[factor].to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(sub)), pt_z, fac, pt_z * fac])
    model = sm.Logit(sub['ab_pet'].to_numpy(dtype=int), X).fit(disp=0)
    if not model.mle_retvals.get('converged', False):
        raise RuntimeError('Logistic regression did not converge.')
    ci = np.asarray(model.conf_int())[3]
    return (float(np.exp(model.params[3])), float(np.exp(ci[0])), float(np.exp(ci[1])), float(model.pvalues[3]))
COHORTS = ['LiCA', 'A4/LEARN', 'ADNI', 'CADS']

def build_table(dfs, units, pt_decimals_map):
    missing_cohorts = [name for name in COHORTS if name not in dfs]
    if missing_cohorts:
        raise ValueError('Missing cohort data.')
    prepared = {name: table1_prepare_factors(dfs[name]) for name in COHORTS}
    all_rows = [['Characteristic', 'Aβ PET negative', 'Aβ PET positive', 'P value', '']]
    for name in COHORTS:
        all_rows.extend(cohort_rows(prepared[name], name, units[name], pt_decimals_map.get(name, 3)))
    all_rows.append(['Interaction for Aβ PET positivity: p-tau217 × factor', '', '', '', ''])
    all_rows.append(['Factor', 'LiCA: interaction OR (95% CI), P', 'A4/LEARN: interaction OR (95% CI), P', 'ADNI: interaction OR (95% CI), P', 'CADS: interaction OR (95% CI), P'])
    factors = [('age_t3', 'Age (per tertile)'), ('sex_m', 'Sex (male vs female)'), ('edu_med', 'Education (high vs low)'), ('apoe4', 'APOE ε4 (carrier vs noncarrier)')]
    for factor, label in factors:
        row = [label]
        for name in COHORTS:
            result = interaction_or(prepared[name], factor)
            row.append(fmt_or(*result))
        all_rows.append(row)
    notes = ['Note: Continuous variables are presented as median (IQR) and categorical variables as No. (%), unless otherwise indicated. Comparisons between amyloid PET groups used 2-sided Mann–Whitney U tests for continuous variables and χ² tests for categorical variables.', 'APOE ε4 percentages and comparisons were based on participants with known genotype. Other descriptive summaries used available data for each variable.', 'Interaction ORs were estimated from separate logistic regression models containing standardized p-tau217, 1 factor, and their interaction. Plasma p-tau217 was standardized using the mean and sample SD of each cohort- and factor-specific analysis subset. Age tertiles were coded ordinally as 0, 1, and 2. High education was defined as educational attainment at or above the cohort-specific median. Interaction P values were obtained using Wald tests and were not adjusted for multiple comparisons.', 'Abbreviations: Aβ, amyloid-β; APOE, apolipoprotein E; CI, confidence interval; IQR, interquartile range; OR, odds ratio; PET, positron emission tomography; p-tau217, phosphorylated tau 217.']
    missing_genotype = [f"{name}, {prepared[name]['apoe4'].isna().sum()}" for name in COHORTS]
    notes.insert(2, 'Participants with missing APOE genotype: ' + '; '.join(missing_genotype) + '.')
    return (pd.DataFrame(all_rows, columns=['A', 'B', 'C', 'D', 'E']), notes)
table1_dfs = {'LiCA': lica, 'A4/LEARN': a4, 'ADNI': adni, 'CADS': cads}
table1_units = {'LiCA': 'pg/mL', 'A4/LEARN': 'U/mL', 'ADNI': 'pg/mL', 'CADS': 'pg/mL'}
table1_decimals = {name: 3 for name in COHORTS}
table_df, table_notes = build_table(table1_dfs, table1_units, table1_decimals)
with pd.ExcelWriter(OUTPUT_DIR / 'Table1.xlsx', engine='openpyxl') as writer:
    table_df.to_excel(writer, sheet_name='Table 1', index=False, header=False)
    worksheet = writer.sheets['Table 1']
    note_start = len(table_df) + 3
    for offset, note in enumerate(table_notes):
        worksheet.cell(row=note_start + offset, column=1, value=note)
print(table_df.to_string(index=False, header=False))
print('\n' + '\n\n'.join(table_notes))
print('Exported: Table1.xlsx')


# Biomarker associations
from scipy.stats import mannwhitneyu, spearmanr

def ab_strat_demo(df, name):
    """For each Aβ stratum, compute age/edu Spearman and sex/APOE Mann-Whitney."""
    for ab_val, ab_label in [(0, 'Aβ-'), (1, 'Aβ+')]:
        d = df[df.ab_pet == ab_val]
        print(f'\n--- {name} {ab_label} (n={len(d)}) ---')
        r_age, p_age = spearmanr(d.age, d.p_tau217)
        print(f'  Age vs p-tau217: Spearman r={r_age:.3f}, P={p_age:.3f}')
        r_edu, p_edu = spearmanr(d.education, d.p_tau217)
        print(f'  Education vs p-tau217: r={r_edu:.3f}, P={p_edu:.3f}')
        pt_m = d.loc[d.sex == 'M', 'p_tau217']
        pt_f = d.loc[d.sex == 'F', 'p_tau217']
        u, p_sex = mannwhitneyu(pt_m, pt_f, alternative='two-sided')
        print(f'  Sex: median male={pt_m.median():.3f}, female={pt_f.median():.3f}, P={p_sex:.3f}')
        pt_e4 = d.loc[d.apoe4 == 1, 'p_tau217']
        pt_ne4 = d.loc[d.apoe4 == 0, 'p_tau217']
        u, p_e4 = mannwhitneyu(pt_e4, pt_ne4, alternative='two-sided')
        print(f'  APOE: median e4+={pt_e4.median():.3f}, e4-={pt_ne4.median():.3f}, P={p_e4:.3f}')
for name, df in [('LiCA', lica), ('A4/LEARN', a4), ('ADNI', adni), ('CADS', cads)]:
    ab_strat_demo(df, name)


# Interaction and exploratory subgroup summaries
import statsmodels.api as sm
import numpy as np
from sklearn.metrics import confusion_matrix

def prepare_factors(df):
    d = df.copy()
    if d['age_t3'].dtype.kind not in 'iuf':
        label_map = {'T1': 0, 'T2': 1, 'T3': 2, '1': 0, '2': 1, '3': 2}
        d['age_t3'] = d['age_t3'].astype(str).str.strip().map(label_map).astype(float)
    else:
        d['age_t3'] = d['age_t3'].astype(float)
    if 'sex_m' not in d.columns:
        d['sex_m'] = (d['sex'] == 'M').astype(float)
    if 'edu_med' not in d.columns:
        med = d['education'].median()
        d['edu_med'] = (d['education'] >= med).astype(float)
    d['apoe4'] = d['apoe4'].astype(float)
    return d

def interaction_or(df, factor):
    d = prepare_factors(df).dropna(subset=[factor, 'p_tau217', 'ab_pet'])
    pt_z = ((d.p_tau217 - d.p_tau217.mean()) / d.p_tau217.std()).values
    fac = d[factor].values.astype(float)
    X = np.column_stack([np.ones(len(d)), pt_z, fac, pt_z * fac])
    m = sm.Logit(d.ab_pet.values, X).fit(disp=0)
    return (np.exp(m.params[3]), np.exp(m.conf_int()[3]), m.pvalues[3])
print('=== Interaction OR (p-tau217 x factor) ===')
for name, df in [('LiCA', lica), ('A4/LEARN', a4), ('ADNI', adni), ('CADS', cads)]:
    print(f'\n{name}:')
    for factor, label in [('age_t3', 'Age per tertile'), ('sex_m', 'Sex (M)'), ('edu_med', 'Education high'), ('apoe4', 'APOE e4')]:
        or_v, ci, p = interaction_or(df, factor)
        print(f'  {label}: OR {or_v:.2f} ({ci[0]:.2f}-{ci[1]:.2f}), P={p:.3f}')

def stratum_performance(df, factor_col):
    d = prepare_factors(df).dropna(subset=[factor_col, 'p_tau217', 'ab_pet'])
    global_cut = np.quantile(d.loc[d.ab_pet == 0, 'p_tau217'], 0.9)
    out = {}
    for lvl in sorted(d[factor_col].dropna().unique()):
        sub = d[d[factor_col] == lvl]
        pred = (sub.p_tau217 > global_cut).astype(int)
        tn, fp, fn, tp = confusion_matrix(sub.ab_pet, pred, labels=[0, 1]).ravel()
        spec = tn / (tn + fp) if tn + fp > 0 else np.nan
        sens = tp / (tp + fn) if tp + fn > 0 else np.nan
        acc = (tp + tn) / len(sub)
        out[lvl] = dict(n=len(sub), spec=round(spec, 3), sens=round(sens, 3), acc=round(acc, 3))
    return (global_cut, out)
print('\n=== Stratum-specific performance at global 90% spec cutoff ===')
for name, df in [('LiCA', lica), ('A4/LEARN', a4), ('ADNI', adni), ('CADS', cads)]:
    print(f'\n--- {name} ---')
    for factor, col in [('Age tertile', 'age_t3'), ('Sex', 'sex_m'), ('Education', 'edu_med'), ('APOE e4', 'apoe4')]:
        cut, strata = stratum_performance(df, col)
        print(f'  {factor} (global cutoff={cut:.3f}):')
        for lvl, r in strata.items():
            print(f"    stratum {lvl}: n={r['n']}, spec={r['spec']}, sens={r['sens']}, acc={r['acc']}")
print('\n=== Summary across all strata and cohorts ===')
all_specs, all_sens, all_accs = ([], [], [])
for name, df in [('LiCA', lica), ('A4/LEARN', a4), ('ADNI', adni), ('CADS', cads)]:
    for col in ['age_t3', 'sex_m', 'edu_med', 'apoe4']:
        cut, strata = stratum_performance(df, col)
        for lvl, r in strata.items():
            all_specs.append(r['spec'])
            all_sens.append(r['sens'])
            all_accs.append(r['acc'])
print(f'Spec range: {min(all_specs):.2f}-{max(all_specs):.2f}')
print(f'Acc range:  {min(all_accs):.2f}-{max(all_accs):.2f}')
print(f'Sens range: {min(all_sens):.2f}-{max(all_sens):.2f}')


# Single-cutoff uncertainty
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
try:
    from scipy.stats import binomtest as _bt

    def exact_binom_p(k, n):
        return _bt(k, n, 0.5).pvalue
except ImportError:
    from scipy.stats import binom_test as _bt

    def exact_binom_p(k, n):
        return _bt(k, n, 0.5)

def prepare_factors(df):
    d = df.copy()
    if d['age_t3'].dtype.kind not in 'iuf':
        m = {'T1': 0, 'T2': 1, 'T3': 2, '1': 0, '2': 1, '3': 2}
        d['age_t3'] = d['age_t3'].astype(str).str.strip().map(m).astype(float)
    else:
        d['age_t3'] = d['age_t3'].astype(float)
    if 'sex_m' not in d.columns:
        d['sex_m'] = (d['sex'] == 'M').astype(float)
    if 'edu_med' not in d.columns:
        d['edu_med'] = (d['education'] >= d['education'].median()).astype(float)
    d['apoe4'] = d['apoe4'].astype(float)
    return d

def cutoff_90spec_boot(df, n_boot=2000, seed=42):
    neg = df.loc[df.ab_pet == 0, 'p_tau217'].values
    cut = np.quantile(neg, 0.9)
    rng = np.random.default_rng(seed)
    boots = [np.quantile(rng.choice(neg, len(neg), replace=True), 0.9) for _ in range(n_boot)]
    return (cut, np.percentile(boots, 2.5), np.percentile(boots, 97.5))
for name, df in [('LiCA', lica), ('A4/LEARN', a4), ('ADNI', adni), ('CADS', cads)]:
    d = prepare_factors(df)
    cut, lo, hi = cutoff_90spec_boot(d)
    print(f'\n=== {name} ===')
    print(f'  90% spec cutoff: {cut:.3f} ({lo:.3f}-{hi:.3f})')


# Primary cross-validated accuracy
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

def prepare_factors(df):
    d = df.copy()
    if d['age_t3'].dtype.kind not in 'iuf':
        m = {'T1': 0, 'T2': 1, 'T3': 2, '1': 0, '2': 1, '3': 2}
        d['age_t3'] = d['age_t3'].astype(str).str.strip().map(m).astype(float)
    else:
        d['age_t3'] = d['age_t3'].astype(float)
    if 'sex_m' not in d.columns:
        d['sex_m'] = (d['sex'] == 'M').astype(float)
    if 'edu_med' not in d.columns:
        d['edu_med'] = (d['education'] >= d['education'].median()).astype(float)
    d['apoe4'] = d['apoe4'].astype(float)
    return d

def _oof_correct_pair(x, y, s, n_splits, n_repeats, seed_base=0, min_neg_per_stratum=10):
    """Return (single_correct, strat_correct), each shape (n_repeats, n), dtype float.
    Entry [rep, i] = 1 if OOF prediction for person i in repeat rep is correct,
    0 if wrong, NaN if person i was not in any test fold in that repeat
    (cannot happen with StratifiedKFold, kept for safety)."""
    n = len(x)
    single = np.full((n_repeats, n), np.nan, dtype=float)
    strat = np.full((n_repeats, n), np.nan, dtype=float)
    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed_base + rep)
        for tr, te in skf.split(x, y):
            cut_s = np.quantile(x[tr][y[tr] == 0], 0.9)
            pred_s = (x[te] > cut_s).astype(int)
            single[rep, te] = (pred_s == y[te]).astype(float)
            pred_t = np.zeros(len(te), dtype=int)
            for lvl in np.unique(s[tr]):
                neg = x[tr][(s[tr] == lvl) & (y[tr] == 0)]
                if len(neg) >= min_neg_per_stratum:
                    cut = np.quantile(neg, 0.9)
                else:
                    cut = cut_s
                mask = s[te] == lvl
                pred_t[mask] = (x[te][mask] > cut).astype(int)
            strat[rep, te] = (pred_t == y[te]).astype(float)
    return (single, strat)

def _person_delta(single, strat):
    """Per-person mean-over-repeats difference (stratified - single) in pp.
    NaN-safe: uses nanmean per person; persons with all-NaN get NaN."""
    with np.errstate(invalid='ignore'):
        d_i = np.nanmean(strat, axis=0) - np.nanmean(single, axis=0)
    return d_i * 100.0

def cv_accuracy_with_ci(df, n_splits=10, n_repeats=5, n_boot=2000, seed=42, min_neg_per_stratum=10):
    """Single-cutoff CV accuracy, with person-bootstrap 95% CI.
    Point estimate and CI come from the same person-level statistic:
    acc_i = mean over repeats of OOF correctness for person i; then
    point = mean(acc_i), CI = percentile of bootstrap mean(acc_i)."""
    x = df.p_tau217.values
    y = df.ab_pet.values
    s = np.zeros_like(x)
    single, _ = _oof_correct_pair(x, y, s, n_splits, n_repeats, seed_base=0, min_neg_per_stratum=min_neg_per_stratum)
    acc_i = np.nanmean(single, axis=0)
    point = float(np.nanmean(acc_i))
    rng = np.random.default_rng(seed)
    n = len(acc_i)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        boot.append(np.nanmean(acc_i[idx]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return (point, lo, hi)

def cv_delta_oof_personboot(df, factor_col, n_splits=10, n_repeats=5, n_boot=2000, seed=42, min_neg_per_stratum=10):
    d = prepare_factors(df).dropna(subset=[factor_col]).reset_index(drop=True)
    x = d.p_tau217.values
    y = d.ab_pet.values
    s = d[factor_col].values
    single, strat = _oof_correct_pair(x, y, s, n_splits, n_repeats, seed_base=0, min_neg_per_stratum=min_neg_per_stratum)
    delta_i = _person_delta(single, strat)
    point = float(np.nanmean(delta_i))
    rng = np.random.default_rng(seed)
    n = len(delta_i)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[b] = np.nanmean(delta_i[idx])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return (point, float(lo), float(hi))
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression

def youden_cutoff(df):
    fpr, tpr, thr = roc_curve(df.ab_pet, df.p_tau217)
    return thr[np.argmax(tpr - fpr)]

def adjusted_auc(df):
    d = df.copy()
    d['age_g'] = pd.qcut(d.age, 3, labels=False)
    d['edu_g'] = (d.education >= d.education.median()).astype(int)
    if 'sex_m' not in d.columns:
        d['sex_m'] = (d.sex == 'M').astype(int)
    base_auc, results = (None, {})
    for factor, col in [('age', 'age_g'), ('sex', 'sex_m'), ('education', 'edu_g'), ('APOE', 'apoe4')]:
        sub = d.dropna(subset=[col, 'p_tau217', 'ab_pet']).reset_index(drop=True)
        y = sub.ab_pet.values
        pp = sub.p_tau217.values
        b0 = roc_auc_score(y, pp)
        X = np.column_stack([pp, sub[col].values])
        pred = LogisticRegression(max_iter=1000, solver='lbfgs').fit(X, y).predict_proba(X)[:, 1]
        b1 = roc_auc_score(y, pred)
        if factor == 'age':
            base_auc = b0
        results[factor] = b1 - b0
    return (base_auc, results)
acc_r = {}
factor_map = [('age', 'age_t3', 'Age'), ('sex', 'sex_m', 'Sex'), ('education', 'edu_med', 'Education'), ('APOE', 'apoe4', 'APOE ε4')]
for name, df in [('LiCA', lica), ('A4/LEARN', a4), ('ADNI', adni), ('CADS', cads)]:
    d = prepare_factors(df)
    acc, acc_lo, acc_hi = cv_accuracy_with_ci(d, n_boot=2000, seed=42)
    print(f'\n=== {name} ===')
    print(f'  CV accuracy: {acc:.3f} (95% CI {acc_lo:.3f}-{acc_hi:.3f})')
    for factor, col, figure_label in factor_map:
        diff, dlo, dhi = cv_delta_oof_personboot(df, col)
        acc_r[figure_label, name] = (float(diff), float(dlo), float(dhi))
        print(f'  Stratified {factor}: {diff:+.1f} pp (95% CI {dlo:+.1f} to {dhi:+.1f})')


# Primary incremental AUC and exploratory DeLong analysis
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

def delong_roc_test(y, pred_base, pred_adj, check=True):
    """DeLong test comparing two correlated ROC curves on the same data.
    Ties are given 0.5 weight so that V10.mean() == roc_auc_score (Mann-Whitney)."""
    y = np.asarray(y).astype(int)
    pred_base = np.asarray(pred_base, dtype=float)
    pred_adj = np.asarray(pred_adj, dtype=float)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())

    def placement_values(pred):
        pos = pred[y == 1]
        neg = pred[y == 0]
        V10 = np.array([(neg < p).mean() + 0.5 * (neg == p).mean() for p in pos])
        V01 = np.array([(pos > n).mean() + 0.5 * (pos == n).mean() for n in neg])
        return (V10, V01)
    V10_b, V01_b = placement_values(pred_base)
    V10_a, V01_a = placement_values(pred_adj)
    if check:
        auc_b = roc_auc_score(y, pred_base)
        auc_a = roc_auc_score(y, pred_adj)
        assert abs(V10_b.mean() - auc_b) < 1e-09, f'base AUC mismatch: {V10_b.mean():.12f} vs {auc_b:.12f}'
        assert abs(V10_a.mean() - auc_a) < 1e-09, f'adj AUC mismatch: {V10_a.mean():.12f} vs {auc_a:.12f}'
    S10 = np.cov(np.column_stack([V10_b, V10_a]), rowvar=False, ddof=1) / n_pos
    S01 = np.cov(np.column_stack([V01_b, V01_a]), rowvar=False, ddof=1) / n_neg
    S = S10 + S01
    diff = V10_a.mean() - V10_b.mean()
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if var <= 0:
        return 1.0
    z = diff / np.sqrt(var)
    return 2 * norm.sf(abs(z))

def oof_delta_auc(df, cov_col, n_splits=10, n_repeats=5, C=1.0, seed_cv=0):
    """Repeated-CV out-of-fold ΔAUC.
    Point estimate = mean over repeats of per-repeat OOF ΔAUC
                     (identical definition to Figure 3B Panel B).
    Returns (point, oof_base_mean, oof_adj_mean, y).
    The averaged OOF scores are used only for the bootstrap CI/P (fixed
    predictions, no refitting), mirroring Figure 3's person-bootstrap.
    """
    d = df[['p_tau217', 'ab_pet', cov_col]].dropna().reset_index(drop=True)
    x, y, c = (d.p_tau217.values, d.ab_pet.values, d[cov_col].values)
    n = len(d)
    oof_base_score = np.zeros((n_repeats, n))
    oof_adj_score = np.zeros((n_repeats, n))
    rep_deltas = []
    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed_cv + rep)
        oof_base = np.full(n, np.nan)
        oof_adj = np.full(n, np.nan)
        for tr, te in skf.split(x, y):
            oof_base[te] = x[te]
            clf = LogisticRegression(max_iter=1000, solver='lbfgs', C=C)
            clf.fit(np.column_stack([x[tr], c[tr]]), y[tr])
            oof_adj[te] = clf.predict_proba(np.column_stack([x[te], c[te]]))[:, 1]
        oof_base_score[rep] = oof_base
        oof_adj_score[rep] = oof_adj
        rep_deltas.append(roc_auc_score(y, oof_adj) - roc_auc_score(y, oof_base))
    point = float(np.mean(rep_deltas))
    return (point, oof_base_score.mean(axis=0), oof_adj_score.mean(axis=0), y)

def boot_p_from_oof(y, oof_base_mean, oof_adj_mean, n_boot=2000, seed_boot=42):
    """Person-level bootstrap on fixed OOF scores (no refitting).
    Returns 95% CI and two-sided bootstrap P = 2*min(P(Δ≤0), P(Δ≥0)).
    NOTE: point estimate is NOT computed here -- it comes from oof_delta_auc
    (mean of per-repeat ΔAUC), so that Result4 matches Figure 3B Panel B."""
    n = len(y)
    rng = np.random.default_rng(seed_boot)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        deltas.append(roc_auc_score(y[idx], oof_adj_mean[idx]) - roc_auc_score(y[idx], oof_base_mean[idx]))
    deltas = np.asarray(deltas)
    deltas = deltas[np.isfinite(deltas)]
    if len(deltas) < 100:
        return (np.nan, np.nan, np.nan)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_le0 = (np.sum(deltas <= 0) + 1) / (len(deltas) + 1)
    p_ge0 = (np.sum(deltas >= 0) + 1) / (len(deltas) + 1)
    p_two = 2 * min(p_le0, p_ge0)
    return (lo, hi, min(p_two, 1.0))

def grouped(df):
    """Figure 3B grouping: age tertile, education median split (>= median).
    Column names aligned with Figure 3 / prepare_factors:
    age_t3, edu_med, sex_m."""
    d = df.copy()
    if d['age_t3'].dtype.kind not in 'iuf':
        m = {'T1': 0, 'T2': 1, 'T3': 2, '1': 0, '2': 1, '3': 2}
        d['age_t3'] = d['age_t3'].astype(str).str.strip().map(m).astype(float)
    else:
        d['age_t3'] = d['age_t3'].astype(float)
    if 'edu_med' not in d.columns:
        d['edu_med'] = (d.education >= d.education.median()).astype(float)
    if 'sex_m' not in d.columns:
        d['sex_m'] = (d.sex == 'M').astype(float)
    d['apoe4'] = d['apoe4'].astype(float)
    return d
print('=== Incremental AUC: primary OOF bootstrap P; DeLong as sensitivity ===')
auc_r = {}
auc_factor_map = [('age', 'age_t3', 'Age'), ('sex', 'sex_m', 'Sex'), ('education', 'edu_med', 'Education'), ('APOE', 'apoe4', 'APOE ε4')]
print('=== Incremental AUC: averaged OOF scores; bootstrap CI/P; in-sample DeLong sensitivity ===')
for name, df in [('LiCA', lica), ('A4/LEARN', a4), ('ADNI', adni), ('CADS', cads)]:
    d = grouped(df)
    print(f'\n{name}:')
    for factor, col, figure_label in auc_factor_map:
        _, base_mean, adj_mean, y = oof_delta_auc(d, col, C=1.0)
        pt = roc_auc_score(y, adj_mean) - roc_auc_score(y, base_mean)
        lo, hi, p_boot = boot_p_from_oof(y, base_mean, adj_mean)
        auc_r[figure_label, name] = (float(pt), float(lo), float(hi))
        sub = d.dropna(subset=[col, 'p_tau217', 'ab_pet']).reset_index(drop=True)
        ys = sub.ab_pet.values.astype(int)
        pp = sub.p_tau217.values
        X = np.column_stack([pp, sub[col].values])
        pred_adj = LogisticRegression(max_iter=1000, solver='lbfgs', C=1.0).fit(X, ys).predict_proba(X)[:, 1]
        auc_b = roc_auc_score(ys, pp)
        auc_a = roc_auc_score(ys, pred_adj)
        p_delong = delong_roc_test(ys, pp, pred_adj)
        print(f'  {factor:9s} OOF Δ={pt:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}), P_boot={p_boot:.4f} | sensitivity DeLong: base={auc_b:.3f}, adj={auc_a:.3f}, Δ={auc_a - auc_b:+.3f}, P={p_delong:.4f}')


# Paired gray-zone comparisons
import numpy as np
import pandas as pd
import scipy.stats as scipy_stats

def gray_exact_binom_p(k, n):
    if n == 0:
        return 1.0
    if hasattr(scipy_stats, 'binomtest'):
        return float(scipy_stats.binomtest(k, n, p=0.5, alternative='two-sided').pvalue)
    return float(scipy_stats.binom_test(k, n, p=0.5, alternative='two-sided'))

def gray_fmt_p(p):
    if p < 0.001:
        return '< .001'
    if p > 0.99:
        return '> .99'
    decimals = 3 if p < 0.01 else 2
    return '= ' + f'{p:.{decimals}f}'.lstrip('0')

def gray_prepare_factors(df):
    d = df.copy()
    required = ['p_tau217', 'ab_pet', 'age_t3', 'apoe4']
    missing = [col for col in required if col not in d.columns]
    if missing:
        raise ValueError(f'Missing required columns: {missing}')
    for col in ['p_tau217', 'ab_pet', 'apoe4']:
        d[col] = pd.to_numeric(d[col], errors='raise')
    d = d.dropna(subset=['p_tau217', 'ab_pet']).copy()
    if not np.isfinite(d['p_tau217']).all():
        raise ValueError('p_tau217 contains nonfinite values.')
    if not d['ab_pet'].isin([0, 1]).all():
        raise ValueError('ab_pet must be coded as 0 or 1.')
    d['ab_pet'] = d['ab_pet'].astype(int)
    age = d['age_t3']
    if pd.api.types.is_numeric_dtype(age.dtype):
        age_codes = age.astype(float)
    else:
        labels = age.astype(str).str.strip()
        labels = labels.where(age.notna(), np.nan)
        observed = set(labels.dropna().unique())
        if observed.issubset({'T1', 'T2', 'T3'}):
            age_codes = labels.map({'T1': 0, 'T2': 1, 'T3': 2}).astype(float)
        else:
            age_codes = pd.to_numeric(labels, errors='raise').astype(float)
    if set(age_codes.dropna().unique()) == {1.0, 2.0, 3.0}:
        age_codes = age_codes - 1
    if not age_codes.dropna().isin([0, 1, 2]).all():
        raise ValueError('Unexpected age-tertile coding.')
    d['age_t3'] = age_codes
    if 'sex_m' not in d.columns:
        if 'sex' not in d.columns:
            raise ValueError('Missing both sex_m and sex.')
        if not d['sex'].dropna().isin(['F', 'M']).all():
            raise ValueError('sex must be coded as F or M.')
        d['sex_m'] = d['sex'].map({'F': 0.0, 'M': 1.0})
    else:
        d['sex_m'] = pd.to_numeric(d['sex_m'], errors='raise').astype(float)
    if 'sex' in d.columns:
        d.loc[d['sex'].isna(), 'sex_m'] = np.nan
    if 'edu_med' not in d.columns:
        if 'education' not in d.columns:
            raise ValueError('Missing both edu_med and education.')
        education = pd.to_numeric(d['education'], errors='raise')
        d['edu_med'] = (education >= education.median()).astype(float).where(education.notna())
    else:
        d['edu_med'] = pd.to_numeric(d['edu_med'], errors='raise').astype(float)
    if 'education' in d.columns:
        d.loc[d['education'].isna(), 'edu_med'] = np.nan
    for col in ['sex_m', 'edu_med', 'apoe4']:
        if not d[col].dropna().isin([0, 1]).all():
            raise ValueError(f'Unexpected binary coding in {col}.')
    return d.reset_index(drop=True)

def gray_dual_cutoffs(d):
    positive = d.loc[d['ab_pet'] == 1, 'p_tau217']
    negative = d.loc[d['ab_pet'] == 0, 'p_tau217']
    if positive.empty or negative.empty:
        raise ValueError('The analysis sample must contain both PET outcome classes.')
    lower = float(np.quantile(positive, 0.1))
    upper = float(np.quantile(negative, 0.9))
    return (lower, upper)

def gray_membership(pt, lower, upper):
    return pt.ge(lower) & pt.le(upper)

def gray_compare_factor(prepared_df, factor_col):
    d = prepared_df.dropna(subset=[factor_col]).copy().reset_index(drop=True)
    if d.empty:
        raise ValueError(f'No observations available for {factor_col}.')
    lower_global, upper_global = gray_dual_cutoffs(d)
    if lower_global > upper_global:
        raise ValueError(f'{factor_col}: cohort-wide lower bound exceeds upper bound.')
    gray_global = gray_membership(d['p_tau217'], lower_global, upper_global)
    gray_stratified = pd.Series(False, index=d.index)
    n_fallback = 0
    n_reversed = 0
    for level in sorted(d[factor_col].unique()):
        mask = d[factor_col].eq(level)
        sub = d.loc[mask]
        positive = sub.loc[sub['ab_pet'] == 1, 'p_tau217']
        negative = sub.loc[sub['ab_pet'] == 0, 'p_tau217']
        if len(positive) < 10 or len(negative) < 10:
            gray_stratified.loc[mask] = gray_global.loc[mask]
            n_fallback += 1
            continue
        lower_stratum = float(np.quantile(positive, 0.1))
        upper_stratum = float(np.quantile(negative, 0.9))
        if lower_stratum > upper_stratum:
            gray_stratified.loc[mask] = True
            n_reversed += 1
        else:
            gray_stratified.loc[mask] = gray_membership(sub['p_tau217'], lower_stratum, upper_stratum).to_numpy()
    global_pct = float(gray_global.mean() * 100)
    stratified_pct = float(gray_stratified.mean() * 100)
    global_only = int((gray_global & ~gray_stratified).sum())
    stratified_only = int((~gray_global & gray_stratified).sum())
    p_value = gray_exact_binom_p(stratified_only, global_only + stratified_only)
    return {'N': len(d), 'Cohort_wide_lower': lower_global, 'Cohort_wide_upper': upper_global, 'Cohort_wide_gray_pct': global_pct, 'Stratum_specific_gray_pct': stratified_pct, 'Delta_gray_pp': stratified_pct - global_pct, 'McNemar_P': p_value, 'N_global_only': global_only, 'N_stratified_only': stratified_only, 'Fallback_strata': n_fallback, 'Reversed_bound_strata': n_reversed}
gray_result_rows = []
for name, source in [('LiCA', lica), ('A4/LEARN', a4), ('ADNI', adni), ('CADS', cads)]:
    d = gray_prepare_factors(source)
    lower, upper = gray_dual_cutoffs(d)
    if lower > upper:
        raise ValueError(f'{name}: cohort-wide lower bound exceeds upper bound.')
    overall_gray = gray_membership(d['p_tau217'], lower, upper).mean() * 100
    print(f'\n=== {name} ===')
    print(f'  Overall N: {len(d):,}')
    print(f'  Lower cutoff (target 90% sensitivity): {lower:.3f}')
    print(f'  Upper cutoff (target 90% specificity): {upper:.3f}')
    print(f'  Overall cohort-wide gray zone: {overall_gray:.1f}%')
    for factor, col in [('Age', 'age_t3'), ('Sex', 'sex_m'), ('Education', 'edu_med'), ('APOE ε4', 'apoe4')]:
        result = gray_compare_factor(d, col)
        gray_result_rows.append({'Cohort': name, 'Factor': factor, **result})
        print(f"  {factor}: N = {result['N']:,}; cohort-wide = {result['Cohort_wide_gray_pct']:.1f}%; stratum-specific = {result['Stratum_specific_gray_pct']:.1f}%; exact McNemar P {gray_fmt_p(result['McNemar_P'])}")
        print(f"    Fallback strata: {result['Fallback_strata']}; reversed-bound strata: {result['Reversed_bound_strata']}")
gray_comparison_results = pd.DataFrame(gray_result_rows)


# Dual-cutoff uncertainty
import numpy as np
rng = np.random.default_rng(42)
n_boot = 2000
for name, df in [('LiCA', lica), ('A4/LEARN', a4), ('ADNI', adni), ('CADS', cads)]:
    pos = df.loc[df.ab_pet == 1, 'p_tau217'].values
    neg = df.loc[df.ab_pet == 0, 'p_tau217'].values
    lo = np.quantile(pos, 0.1)
    hi = np.quantile(neg, 0.9)
    pt = df.p_tau217.values
    gray = (np.greater_equal(pt, lo) & np.less_equal(pt, hi)).mean() * 100
    lo_b = [np.quantile(rng.choice(pos, len(pos), replace=True), 0.1) for _ in range(n_boot)]
    hi_b = [np.quantile(rng.choice(neg, len(neg), replace=True), 0.9) for _ in range(n_boot)]
    gray_b = []
    for _ in range(n_boot):
        idx = rng.choice(len(df), len(df), replace=True)
        gray_b.append((np.greater_equal(pt[idx], lo) & np.less_equal(pt[idx], hi)).mean() * 100)
    print(f'{name}:')
    print(f'  lower: {lo:.3f} ({np.percentile(lo_b, 2.5):.3f}-{np.percentile(lo_b, 97.5):.3f})')
    print(f'  upper: {hi:.3f} ({np.percentile(hi_b, 2.5):.3f}-{np.percentile(hi_b, 97.5):.3f})')
    print(f'  gray:  {gray:.1f}% ({np.percentile(gray_b, 2.5):.1f}-{np.percentile(gray_b, 97.5):.1f})')


# Gray-zone bootstrap stability
import numpy as np
rng = np.random.default_rng(42)
n_boot = 2000

def prepare_factors(df):
    d = df.copy()
    if d['age_t3'].dtype.kind not in 'iuf':
        m = {'T1': 0, 'T2': 1, 'T3': 2, '1': 0, '2': 1, '3': 2}
        d['age_t3'] = d['age_t3'].astype(str).str.strip().map(m).astype(float)
    else:
        d['age_t3'] = d['age_t3'].astype(float)
    if 'sex_m' not in d.columns:
        d['sex_m'] = (d.sex == 'M').astype(float)
    if 'edu_med' not in d.columns:
        d['edu_med'] = (d.education >= d.education.median()).astype(float)
    d['apoe4'] = d.apoe4.astype(float)
    return d

def gray_pct(pt, lo, hi):
    return (np.greater_equal(pt, lo) & np.less_equal(pt, hi)).mean() * 100

def stratified_gray(d, fcol, levels):
    lo_g = np.quantile(d.loc[d.ab_pet == 1, 'p_tau217'], 0.1)
    hi_g = np.quantile(d.loc[d.ab_pet == 0, 'p_tau217'], 0.9)
    g_g = gray_pct(d.p_tau217.values, lo_g, hi_g)
    total = 0
    n = 0
    for lv in levels:
        sub = d[d[fcol] == lv]
        pos = sub.loc[sub.ab_pet == 1, 'p_tau217']
        neg = sub.loc[sub.ab_pet == 0, 'p_tau217']
        if len(pos) >= 10 and len(neg) >= 10:
            lo_s = np.quantile(pos, 0.1)
            hi_s = np.quantile(neg, 0.9)
            g = 100.0 if lo_s > hi_s else gray_pct(sub.p_tau217.values, lo_s, hi_s)
        else:
            g = gray_pct(sub.p_tau217.values, lo_g, hi_g)
        total += g * len(sub)
        n += len(sub)
    return (g_g, total / n)
for name, df in [('LiCA', lica), ('A4/LEARN', a4), ('ADNI', adni), ('CADS', cads)]:
    print(f'\n=== {name} ===')
    for factor, col in [('age', 'age_t3'), ('sex', 'sex_m'), ('education', 'edu_med'), ('APOE', 'apoe4')]:
        d = prepare_factors(df).dropna(subset=[col]).copy()
        levels = sorted(d[col].dropna().unique())
        g_g, g_s = stratified_gray(d, col, levels)
        n_enlarge = 0
        for _ in range(n_boot):
            idx = rng.choice(len(d), len(d), replace=True)
            db = d.iloc[idx]
            g_gb, g_sb = stratified_gray(db, col, levels)
            if g_sb > g_gb:
                n_enlarge += 1
        p_stab = n_enlarge / n_boot * 100
        print(f'  {factor}: global={g_g:.1f}%, stratified={g_s:.1f}%, P(strat>global)={p_stab:.0f}%')


# Exploratory Youden sensitivity analysis
import pandas as pd
import numpy as np
import scipy.stats as scipy_stats
from sklearn.metrics import roc_curve

def youden_exact_binom_p(k, n):
    if n == 0:
        return 1.0
    if hasattr(scipy_stats, 'binomtest'):
        return float(scipy_stats.binomtest(k, n, p=0.5, alternative='two-sided').pvalue)
    return float(scipy_stats.binom_test(k, n, p=0.5, alternative='two-sided'))

def youden_fmt_p(p):
    """Format P values without rounding the underlying estimates."""
    if p < 0.001:
        return '< .001'
    if p > 0.99:
        return '> .99'
    decimals = 3 if p < 0.01 else 2
    return '= ' + f'{p:.{decimals}f}'.lstrip('0')

def prepare_factors_youden(df):
    d = df.copy()
    required = ['p_tau217', 'ab_pet', 'age', 'sex', 'education', 'apoe4']
    missing = [col for col in required if col not in d.columns]
    if missing:
        raise ValueError(f'Missing required columns: {missing}')
    for col in ['p_tau217', 'ab_pet', 'age', 'education', 'apoe4']:
        d[col] = pd.to_numeric(d[col], errors='raise')
    if not d['ab_pet'].dropna().isin([0, 1]).all():
        raise ValueError('ab_pet must be coded as 0 or 1.')
    if not d['sex'].dropna().isin(['F', 'M']).all():
        raise ValueError('sex must be coded as F or M.')
    if not d['apoe4'].dropna().isin([0, 1]).all():
        raise ValueError('apoe4 must be coded as 0, 1, or missing.')
    if 'age_t3' not in d.columns:
        d['age_t3'] = pd.qcut(d['age'], 3, labels=[0, 1, 2])
    d['sex_m'] = d['sex'].map({'F': 0.0, 'M': 1.0})
    d['edu_med'] = (d['education'] >= d['education'].median()).astype(float).where(d['education'].notna())
    return d

def youden_cutoff(x, y):
    """
    Select the highest threshold maximizing sensitivity + specificity - 1.
    Classification rule: concentration >= cutoff.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    if not np.isfinite(x).all():
        raise ValueError('p_tau217 contains missing or nonfinite values.')
    if not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
        raise ValueError('The analysis sample must contain both PET outcome classes.')
    fpr, tpr, thresholds = roc_curve(y, x, drop_intermediate=False)
    return float(thresholds[np.argmax(tpr - fpr)])

def diagnostic_metrics(y, pred):
    y = np.asarray(y)
    pred = np.asarray(pred)
    return {'Sensitivity': float(pred[y == 1].mean()), 'Specificity': float((pred[y == 0] == 0).mean()), 'Accuracy': float((pred == y).mean())}
youden_cohorts = [('LiCA', lica), ('A4/LEARN', a4), ('ADNI', adni), ('CADS', cads)]
youden_factors = [('Age', 'age_t3'), ('Sex', 'sex_m'), ('Education', 'edu_med'), ('APOE ε4', 'apoe4')]
rows_global = []
rows_comparison = []
rows_cutoffs = []
for name, source in youden_cohorts:
    base = prepare_factors_youden(source)
    complete = base.dropna(subset=['p_tau217', 'ab_pet']).copy().reset_index(drop=True)
    x = complete['p_tau217'].to_numpy(dtype=float)
    y = complete['ab_pet'].to_numpy()
    cut = youden_cutoff(x, y)
    y = y.astype(int)
    pred = (x >= cut).astype(int)
    metrics = diagnostic_metrics(y, pred)
    rows_global.append({'Analysis': 'Global Youden performance', 'Cohort': name, 'Factor': 'Overall', 'N': len(complete), 'Cutoff_global': cut, 'Sensitivity_global': metrics['Sensitivity'], 'Specificity_global': metrics['Specificity'], 'Acc_global': metrics['Accuracy']})
    for factor, col in youden_factors:
        d = complete.dropna(subset=[col]).copy().reset_index(drop=True)
        if d.empty:
            raise ValueError(f'{name} / {factor}: no available participants.')
        x = d['p_tau217'].to_numpy(dtype=float)
        y = d['ab_pet'].to_numpy(dtype=int)
        strata = d[col].to_numpy()
        cut_global = youden_cutoff(x, y)
        pred_global = (x >= cut_global).astype(int)
        pred_stratified = np.full(len(d), -1, dtype=int)
        for level in pd.unique(strata):
            mask = strata == level
            n_stratum = int(mask.sum())
            use_stratum_cutoff = n_stratum >= 50 and np.unique(y[mask]).size == 2
            cut_stratum = youden_cutoff(x[mask], y[mask]) if use_stratum_cutoff else cut_global
            pred_stratified[mask] = (x[mask] >= cut_stratum).astype(int)
            rows_cutoffs.append({'Cohort': name, 'Factor': factor, 'Level': level, 'N': n_stratum, 'N_Ab_positive': int((y[mask] == 1).sum()), 'Cutoff': cut_stratum, 'Used_global_fallback': not use_stratum_cutoff})
        if not np.isin(pred_stratified, [0, 1]).all():
            raise RuntimeError(f'{name} / {factor}: incomplete stratum-specific predictions.')
        metrics_global = diagnostic_metrics(y, pred_global)
        metrics_stratified = diagnostic_metrics(y, pred_stratified)
        correct_global = pred_global == y
        correct_stratified = pred_stratified == y
        n_improved = int((~correct_global & correct_stratified).sum())
        n_worsened = int((correct_global & ~correct_stratified).sum())
        p_value = youden_exact_binom_p(n_improved, n_improved + n_worsened)
        rows_comparison.append({'Analysis': 'Stratified comparison', 'Cohort': name, 'Factor': factor, 'N': len(d), 'N_excluded_factor_missing': len(complete) - len(d), 'Cutoff_global': cut_global, 'Sensitivity_global': metrics_global['Sensitivity'], 'Specificity_global': metrics_global['Specificity'], 'Acc_global': metrics_global['Accuracy'], 'Sensitivity_stratified': metrics_stratified['Sensitivity'], 'Specificity_stratified': metrics_stratified['Specificity'], 'Acc_stratified': metrics_stratified['Accuracy'], 'Delta_pp': 100 * (metrics_stratified['Accuracy'] - metrics_global['Accuracy']), 'N_improved': n_improved, 'N_worsened': n_worsened, 'McNemar_P': p_value})
eTable5_global = pd.DataFrame(rows_global)
eTable5_comparison = pd.DataFrame(rows_comparison)
eTable5_cutoffs = pd.DataFrame(rows_cutoffs)
eTable5 = eTable5_comparison[['Cohort', 'Factor', 'N', 'Acc_global', 'Acc_stratified', 'Delta_pp', 'McNemar_P']].copy().reset_index(drop=True)
if len(eTable5) != 16:
    raise RuntimeError('Expected 16 cohort-by-factor comparisons.')
if not np.allclose(eTable5['Delta_pp'], 100 * (eTable5['Acc_stratified'] - eTable5['Acc_global']), atol=1e-10, rtol=0):
    raise RuntimeError('Accuracy differences are internally inconsistent.')
print('Cohort-wide Youden cutoffs and apparent performance:')
print(eTable5_global[['Cohort', 'N', 'Cutoff_global', 'Sensitivity_global', 'Specificity_global', 'Acc_global']].to_string(index=False, float_format=lambda value: f'{value:.3f}'))
print('\nPaired apparent-accuracy comparisons under Youden cutoffs:')
for row in eTable5_comparison.itertuples(index=False):
    print(f'  {row.Cohort} / {row.Factor}: N = {row.N:,}; cohort-wide = {100 * row.Acc_global:.1f}%; stratum-specific = {100 * row.Acc_stratified:.1f}%; difference = {row.Delta_pp:+.1f} percentage points; exact McNemar P {youden_fmt_p(row.McNemar_P)}')
print('\nNote: Cutoffs and apparent performance were estimated in the same participants. These analyses were not cross-validated. P values were not adjusted for multiple comparisons.')


# eTable 1
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

def et1_prepare_factors(df):
    """Use the same factor definitions as the main analysis."""
    d = df.copy()
    if d['age_t3'].dtype.kind not in 'iuf':
        mapping = {'T1': 0, 'T2': 1, 'T3': 2, '1': 0, '2': 1, '3': 2}
        d['age_t3'] = d['age_t3'].astype(str).str.strip().map(mapping).astype(float)
    else:
        d['age_t3'] = d['age_t3'].astype(float)
    if 'sex_m' not in d.columns:
        d['sex_m'] = (d['sex'] == 'M').astype(float)
    if 'edu_med' not in d.columns:
        d['edu_med'] = (d['education'] >= d['education'].median()).astype(float)
    d['apoe4'] = d['apoe4'].astype(float)
    return d.reset_index(drop=True)

def et1_person_oof_accuracy(d, n_splits=10, n_repeats=5):
    """Return each participant's mean correctness across repeated OOF predictions."""
    x = d['p_tau217'].to_numpy(dtype=float)
    y = d['ab_pet'].to_numpy()
    if not np.isfinite(x).all() or pd.isna(y).any():
        raise ValueError('Values must be finite.')
    if not np.isin(y, [0, 1]).all():
        raise ValueError('Invalid input in et1_person_oof_accuracy.')
    counts = pd.Series(y).value_counts()
    if len(counts) != 2 or counts.min() < n_splits:
        raise ValueError('Each PET class must have at least 10 participants.')
    correct = np.full((n_repeats, len(d)), np.nan, dtype=float)
    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rep)
        for train_idx, test_idx in skf.split(x, y):
            train_negative = x[train_idx][y[train_idx] == 0]
            cutoff = np.quantile(train_negative, 0.9)
            pred = (x[test_idx] > cutoff).astype(int)
            correct[rep, test_idx] = (pred == y[test_idx]).astype(float)
    if not np.isfinite(correct).all():
        raise ValueError('Values must be finite.')
    return correct.mean(axis=0)

def et1_diagnostic_metrics(x, y, cutoff):
    """In-sample performance at the cohort-wide global cutoff."""
    pred = (x > cutoff).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    def safe_divide(a, b):
        return a / b if b > 0 else np.nan
    return {'Sens': safe_divide(tp, tp + fn), 'Spec': safe_divide(tn, tn + fp), 'Acc': float((pred == y).mean()), 'PPV': safe_divide(tp, tp + fp), 'NPV': safe_divide(tn, tn + fn)}
rows = []
for name, df in [('LiCA', lica), ('A4/LEARN', a4), ('ADNI', adni), ('CADS', cads)]:
    d = et1_prepare_factors(df)
    x = d['p_tau217'].to_numpy(dtype=float)
    y = d['ab_pet'].to_numpy()
    acc_i = et1_person_oof_accuracy(d, n_splits=10, n_repeats=5)
    overall_cv = float(acc_i.mean())
    global_cut = float(np.quantile(x[y == 0], 0.9))
    q1 = d['age'].quantile(1 / 3)
    q2 = d['age'].quantile(2 / 3)
    edu_median = d['education'].median()
    age_labels = {0: f"[{d['age'].min():g}, {q1:g}]", 1: f'({q1:g}, {q2:g}]', 2: f"({q2:g}, {d['age'].max():g}]"}
    rows.append({'Cohort': name, 'Factor': 'Global', 'Level': 'All', 'N': len(d), 'Global_cutoff': global_cut, **et1_diagnostic_metrics(x, y, global_cut), 'Acc_CV': overall_cv, 'Dev_CV_pp': 0.0})
    for factor, col in [('age', 'age_t3'), ('sex', 'sex_m'), ('education', 'edu_med'), ('APOE', 'apoe4')]:
        for lv in sorted(d[col].dropna().unique()):
            mask = d[col].eq(lv).to_numpy()
            sub = d.loc[mask]
            xs = sub['p_tau217'].to_numpy(dtype=float)
            ys = sub['ab_pet'].to_numpy()
            if factor == 'age':
                level = age_labels[int(lv)]
            elif factor == 'sex':
                level = 'Male' if lv == 1 else 'Female'
            elif factor == 'education':
                level = f'High (>={edu_median:g} yr)' if lv == 1 else f'Low (<{edu_median:g} yr)'
            else:
                level = 'e4 carrier' if lv == 1 else 'Non-carrier'
            subgroup_cv = float(acc_i[mask].mean())
            rows.append({'Cohort': name, 'Factor': factor, 'Level': level, 'N': len(sub), 'Global_cutoff': global_cut, **et1_diagnostic_metrics(xs, ys, global_cut), 'Acc_CV': subgroup_cv, 'Dev_CV_pp': (subgroup_cv - overall_cv) * 100})
eTable1 = pd.DataFrame(rows)
eTable1_display = eTable1.copy()
for col in ['Global_cutoff', 'Sens', 'Spec', 'Acc', 'PPV', 'NPV', 'Acc_CV']:
    eTable1_display[col] = eTable1[col].map(lambda value: f'{value:.3f}' if pd.notna(value) else 'NA')
eTable1_display['Dev_CV_pp'] = eTable1['Dev_CV_pp'].map(lambda value: f'{value:+.1f}')
eTable1_display.loc[eTable1['Factor'].eq('Global'), 'Dev_CV_pp'] = 'reference'
print(eTable1_display.to_string(index=False))


# eTable 2 and shared helpers
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
ET_COHORTS = [('LiCA', lica), ('A4/LEARN', a4), ('ADNI', adni), ('CADS', cads)]
ET_FACTORS = [('Age', 'age_t3'), ('Sex', 'sex_m'), ('Education', 'edu_med'), ('APOE ε4', 'apoe4')]

def et_prepare(df):
    """Copy data, preserve existing strata, and retain missing factor values."""
    d = df.copy()
    for col in ['p_tau217', 'ab_pet', 'age', 'education', 'apoe4']:
        d[col] = pd.to_numeric(d[col], errors='raise')
    d = d.dropna(subset=['p_tau217', 'ab_pet']).copy()
    if not np.isfinite(d['p_tau217']).all():
        raise ValueError('p_tau217 contains nonfinite values.')
    if not d['ab_pet'].isin([0, 1]).all():
        raise ValueError('ab_pet must contain only 0 and 1.')
    d['ab_pet'] = d['ab_pet'].astype(int)
    if 'age_t3' not in d.columns:
        d['age_t3'] = pd.qcut(d['age'], 3, labels=[0, 1, 2])
    elif not is_numeric_dtype(d['age_t3'].dtype):
        original = d['age_t3']
        mapped = original.astype(str).str.strip().map({'T1': 0, 'T2': 1, 'T3': 2, '1': 0, '2': 1, '3': 2})
        if (original.notna() & mapped.isna()).any():
            raise ValueError('Unrecognized age_t3 labels.')
        d['age_t3'] = mapped
    d['age_t3'] = d['age_t3'].astype(float)
    if not d['sex'].dropna().isin(['F', 'M']).all():
        raise ValueError('sex must be coded as F or M.')
    d['sex_m'] = d['sex'].map({'F': 0, 'M': 1}).astype(float)
    if 'edu_med' not in d.columns:
        d['edu_med'] = (d['education'] >= d['education'].median()).astype(float)
    else:
        d['edu_med'] = d['edu_med'].astype(float)
    d.loc[d['education'].isna(), 'edu_med'] = np.nan
    for col, allowed in [('age_t3', [0, 1, 2]), ('sex_m', [0, 1]), ('edu_med', [0, 1]), ('apoe4', [0, 1])]:
        if not d[col].dropna().isin(allowed).all():
            raise ValueError(f'Unexpected coding in {col}.')
    return d.reset_index(drop=True)

def et_level_label(d, col, level):
    """Readable labels; age intervals match cohort-wide tertile boundaries."""
    if col == 'age_t3':
        q1, q2 = d['age'].quantile([1 / 3, 2 / 3])
        minimum, maximum = (d['age'].min(), d['age'].max())

        def age_text(value):
            return f'{value:.4f}'.rstrip('0').rstrip('.')
        bounds = [f'[{age_text(minimum)}, {age_text(q1)}]', f'({age_text(q1)}, {age_text(q2)}]', f'({age_text(q2)}, {age_text(maximum)}]']
        return bounds[int(level)]
    if col == 'sex_m':
        return {0: 'Female', 1: 'Male'}[int(level)]
    if col == 'edu_med':
        median = d['education'].median()
        return f'Low (<{median:g} yr)' if int(level) == 0 else f'High (≥{median:g} yr)'
    return {0: 'Non-carrier', 1: 'ε4 carrier'}[int(level)]

def et_p_text(value):
    """Journal-style display; underlying DataFrame values stay numeric."""
    if pd.isna(value):
        return ''
    if value < 0.001:
        return '<.001'
    if value > 0.99:
        return '>.99'
    return f'{value:.3f}' if value < 0.01 else f'{value:.2f}'

def et2_fixed_delta_ci(delta_person, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(delta_person)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[b] = delta_person[idx].mean()
    return np.percentile(boot, [2.5, 97.5])
et2_rows = []
for cohort, df in ET_COHORTS:
    d = et_prepare(df)
    negative = d.loc[d['ab_pet'] == 0, 'p_tau217'].to_numpy()
    if len(negative) == 0:
        raise ValueError(f'{cohort}: no Aβ-negative participants.')
    cutoff_global = float(np.quantile(negative, 0.9))
    for factor, col in ET_FACTORS:
        for level in sorted(d[col].dropna().unique()):
            sub = d.loc[d[col] == level]
            x = sub['p_tau217'].to_numpy()
            y = sub['ab_pet'].to_numpy()
            negative_stratum = x[y == 0]
            fallback = len(negative_stratum) < 10
            cutoff_stratum = cutoff_global if fallback else float(np.quantile(negative_stratum, 0.9))
            correct_global = (x > cutoff_global) == y
            correct_stratum = (x > cutoff_stratum) == y
            delta_person = 100 * (correct_stratum.astype(float) - correct_global.astype(float))
            ci_low, ci_high = et2_fixed_delta_ci(delta_person)
            et2_rows.append({'Cohort': cohort, 'Factor': factor, 'Level': et_level_label(d, col, level), 'N': len(sub), 'Cutoff_global': cutoff_global, 'Cutoff_stratum': cutoff_stratum, 'Used_global_fallback': fallback, 'Acc_global': float(correct_global.mean()), 'Acc_stratum': float(correct_stratum.mean()), 'Delta_pp': float(delta_person.mean()), 'Delta_CI_low': float(ci_low), 'Delta_CI_high': float(ci_high)})
eTable2 = pd.DataFrame(et2_rows)
print(eTable2.to_string(index=False, formatters={'Cutoff_global': '{:.3f}'.format, 'Cutoff_stratum': '{:.3f}'.format, 'Acc_global': '{:.3f}'.format, 'Acc_stratum': '{:.3f}'.format, 'Delta_pp': '{:.2f}'.format, 'Delta_CI_low': '{:.2f}'.format, 'Delta_CI_high': '{:.2f}'.format}))


# eTable 3
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

def et3_mean_oof_scores(sub, n_splits=10, n_repeats=5):
    y = sub['ab_pet'].to_numpy(dtype=int)
    x = sub['p_tau217'].to_numpy(dtype=float)
    cov = sub['covariate'].to_numpy(dtype=float)
    if np.bincount(y, minlength=2).min() < n_splits:
        raise ValueError('Each outcome class must contain at least 10 participants.')
    X = np.column_stack([x, cov])
    oof = np.full((n_repeats, len(sub)), np.nan)
    for repeat in range(n_repeats):
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=repeat)
        for train, test in cv.split(X, y):
            model = LogisticRegression(solver='lbfgs', C=1.0, max_iter=1000)
            model.fit(X[train], y[train])
            oof[repeat, test] = model.predict_proba(X[test])[:, 1]
    if not np.isfinite(oof).all():
        raise ValueError('Incomplete or nonfinite OOF predictions.')
    return (y, x, oof.mean(axis=0))

def et3_bootstrap_auc(y, base, adjusted, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    differences = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if np.unique(y[idx]).size < 2:
            continue
        differences.append(roc_auc_score(y[idx], adjusted[idx]) - roc_auc_score(y[idx], base[idx]))
    differences = np.asarray(differences)
    if len(differences) == 0:
        raise ValueError('No valid two-class bootstrap samples.')
    ci_low, ci_high = np.percentile(differences, [2.5, 97.5])
    p_lower = (np.sum(differences <= 0) + 1) / (len(differences) + 1)
    p_upper = (np.sum(differences >= 0) + 1) / (len(differences) + 1)
    tail_measure = min(1.0, 2 * min(p_lower, p_upper))
    return (ci_low, ci_high, tail_measure, len(differences))

def et3_delong_p(y, base, adjusted):
    """Exploratory in-sample comparison, with half weight for ties."""
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if min(n_pos, n_neg) < 2:
        return np.nan

    def placements(scores):
        positive = scores[y == 1]
        negative = scores[y == 0]
        comparison = (positive[:, None] > negative[None, :]).astype(float) + 0.5 * (positive[:, None] == negative[None, :])
        return (comparison.mean(axis=1), comparison.mean(axis=0))
    pos_base, neg_base = placements(base)
    pos_adjusted, neg_adjusted = placements(adjusted)
    pos_difference = pos_adjusted - pos_base
    neg_difference = neg_adjusted - neg_base
    auc_difference = roc_auc_score(y, adjusted) - roc_auc_score(y, base)
    variance = np.var(pos_difference, ddof=1) / n_pos + np.var(neg_difference, ddof=1) / n_neg
    if variance <= 0:
        return 1.0 if np.isclose(auc_difference, 0) else np.nan
    return float(2 * norm.sf(abs(auc_difference) / np.sqrt(variance)))
et3_rows = []
et3_in_sample_rows = []
for cohort, df in ET_COHORTS:
    d = et_prepare(df)
    for factor, col in ET_FACTORS:
        sub = d[['p_tau217', 'ab_pet', col]].dropna().rename(columns={col: 'covariate'}).reset_index(drop=True)
        y, base, adjusted = et3_mean_oof_scores(sub)
        auc_base = float(roc_auc_score(y, base))
        auc_adjusted = float(roc_auc_score(y, adjusted))
        ci_low, ci_high, tail, n_valid = et3_bootstrap_auc(y, base, adjusted)
        et3_rows.append({'Cohort': cohort, 'Factor': factor, 'N': len(sub), 'AUC_base': auc_base, 'AUC_adj': auc_adjusted, 'Delta_AUC': auc_adjusted - auc_base, 'CI_low': float(ci_low), 'CI_high': float(ci_high), 'Bootstrap_tail_measure': float(tail), 'N_boot_valid': n_valid})
        X = sub[['p_tau217', 'covariate']].to_numpy(dtype=float)
        model = LogisticRegression(solver='lbfgs', C=1.0, max_iter=1000).fit(X, y)
        fitted = model.predict_proba(X)[:, 1]
        auc_adjusted_in = float(roc_auc_score(y, fitted))
        et3_in_sample_rows.append({'Cohort': cohort, 'Factor': factor, 'N': len(sub), 'AUC_base_in_sample': auc_base, 'AUC_adj_in_sample': auc_adjusted_in, 'Delta_AUC_in_sample': auc_adjusted_in - auc_base, 'In_sample_DeLong_P': et3_delong_p(y, base, fitted)})
eTable3 = pd.DataFrame(et3_rows)
eTable3_in_sample = pd.DataFrame(et3_in_sample_rows)
print('Primary OOF results')
print(eTable3.to_string(index=False, formatters={'AUC_base': '{:.3f}'.format, 'AUC_adj': '{:.3f}'.format, 'Delta_AUC': '{:.4f}'.format, 'CI_low': '{:.4f}'.format, 'CI_high': '{:.4f}'.format, 'Bootstrap_tail_measure': '{:.4f}'.format}))
print('\nSeparate exploratory in-sample results')
print(eTable3_in_sample.to_string(index=False, formatters={'AUC_base_in_sample': '{:.3f}'.format, 'AUC_adj_in_sample': '{:.3f}'.format, 'Delta_AUC_in_sample': '{:.4f}'.format, 'In_sample_DeLong_P': et_p_text}))


# eTable 4
import numpy as np
import pandas as pd
import scipy.stats as scipy_stats

def et4_exact_p(b, c):
    """Exact McNemar P value, compatible with old and new SciPy."""
    n_discordant = int(b + c)
    if n_discordant == 0:
        return 1.0
    if hasattr(scipy_stats, 'binomtest'):
        return float(scipy_stats.binomtest(int(b), n_discordant, p=0.5, alternative='two-sided').pvalue)
    return float(scipy_stats.binom_test(int(b), n_discordant, p=0.5, alternative='two-sided'))

def et4_prepare(df):
    d = df.copy()
    d = d.dropna(subset=['p_tau217', 'ab_pet']).reset_index(drop=True)
    d['p_tau217'] = pd.to_numeric(d['p_tau217'], errors='raise')
    d['ab_pet'] = pd.to_numeric(d['ab_pet'], errors='raise')
    if not np.isfinite(d['p_tau217']).all():
        raise ValueError('p_tau217 contains nonfinite values.')
    if not d['ab_pet'].isin([0, 1]).all():
        raise ValueError('ab_pet must contain only 0 and 1.')
    d['ab_pet'] = d['ab_pet'].astype(int)
    if 'age_t3' not in d.columns:
        d['age_t3'] = pd.qcut(d['age'], 3, labels=[0, 1, 2])
    elif not pd.api.types.is_numeric_dtype(d['age_t3'].dtype):
        original = d['age_t3']
        mapped = original.astype(str).str.strip().map({'T1': 0, 'T2': 1, 'T3': 2, '1': 0, '2': 1, '3': 2})
        if (original.notna() & mapped.isna()).any():
            raise ValueError('Unrecognized age_t3 labels.')
        d['age_t3'] = mapped
    d['age_t3'] = d['age_t3'].astype(float)
    if not d['sex'].dropna().isin(['F', 'M']).all():
        raise ValueError('sex must be coded as F or M.')
    d['sex_m'] = d['sex'].map({'F': 0, 'M': 1}).astype(float)
    if 'edu_med' not in d.columns:
        d['edu_med'] = (d['education'] >= d['education'].median()).astype(float)
    d['edu_med'] = d['edu_med'].astype(float)
    d.loc[d['education'].isna(), 'edu_med'] = np.nan
    d['apoe4'] = pd.to_numeric(d['apoe4'], errors='raise')
    for col, allowed in [('age_t3', [0, 1, 2]), ('sex_m', [0, 1]), ('edu_med', [0, 1]), ('apoe4', [0, 1])]:
        if not d[col].dropna().isin(allowed).all():
            raise ValueError(f'Unexpected coding in {col}.')
    return d

def et4_bounds(d):
    positive = d.loc[d['ab_pet'] == 1, 'p_tau217'].to_numpy()
    negative = d.loc[d['ab_pet'] == 0, 'p_tau217'].to_numpy()
    if len(positive) == 0 or len(negative) == 0:
        raise ValueError('Both PET outcome classes are required.')
    return (float(np.quantile(positive, 0.1)), float(np.quantile(negative, 0.9)))

def et4_gray(x, lower, upper):
    return (x >= lower) & (x <= upper)

def et4_p_text(value):
    if pd.isna(value):
        return ''
    if value < 0.001:
        return '<.001'
    if value > 0.99:
        return '>.99'
    digits = 3 if value < 0.01 else 2
    return f'{value:.{digits}f}'.lstrip('0')
et4_rng = np.random.default_rng(42)
et4_rows = []
for cohort, source in [('LiCA', lica), ('A4/LEARN', a4), ('ADNI', adni), ('CADS', cads)]:
    base = et4_prepare(source)
    lower, upper = et4_bounds(base)
    mask_global = et4_gray(base['p_tau217'].to_numpy(), lower, upper)
    boot = np.empty(2000)
    for b in range(2000):
        idx = et4_rng.integers(0, len(base), len(base))
        boot[b] = 100 * mask_global[idx].mean()
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])
    et4_rows.append({'Cohort': cohort, 'Factor': 'Global', 'N_analysis': len(base), 'Global_lower': lower, 'Global_upper': upper, 'Global_gray_pct': float(100 * mask_global.mean()), 'Stratified_gray_pct': np.nan, 'Delta_gray_pp': np.nan, 'Global_gray_CI_low': float(ci_low), 'Global_gray_CI_high': float(ci_high), 'McNemar_P': np.nan, 'N_global_only': np.nan, 'N_stratified_only': np.nan, 'Fallback_strata': np.nan, 'Reversed_bound_strata': np.nan})
    for factor, col in [('Age', 'age_t3'), ('Sex', 'sex_m'), ('Education', 'edu_med'), ('APOE ε4', 'apoe4')]:
        d = base.dropna(subset=[col]).reset_index(drop=True)
        lower, upper = et4_bounds(d)
        x = d['p_tau217'].to_numpy()
        levels = d[col].to_numpy()
        mask_global = et4_gray(x, lower, upper)
        mask_stratified = np.zeros(len(d), dtype=bool)
        fallback_count = 0
        reversed_count = 0
        for level in sorted(d[col].unique()):
            selected = levels == level
            sub = d.loc[selected]
            n_positive = int((sub['ab_pet'] == 1).sum())
            n_negative = int((sub['ab_pet'] == 0).sum())
            if min(n_positive, n_negative) < 10:
                mask_stratified[selected] = mask_global[selected]
                fallback_count += 1
                continue
            lower_s, upper_s = et4_bounds(sub)
            if lower_s > upper_s:
                mask_stratified[selected] = True
                reversed_count += 1
            else:
                mask_stratified[selected] = et4_gray(x[selected], lower_s, upper_s)
        global_only = int((mask_global & ~mask_stratified).sum())
        stratified_only = int((~mask_global & mask_stratified).sum())
        global_pct = float(100 * mask_global.mean())
        stratified_pct = float(100 * mask_stratified.mean())
        et4_rows.append({'Cohort': cohort, 'Factor': factor, 'N_analysis': len(d), 'Global_lower': lower, 'Global_upper': upper, 'Global_gray_pct': global_pct, 'Stratified_gray_pct': stratified_pct, 'Delta_gray_pp': stratified_pct - global_pct, 'Global_gray_CI_low': np.nan, 'Global_gray_CI_high': np.nan, 'McNemar_P': et4_exact_p(stratified_only, global_only), 'N_global_only': global_only, 'N_stratified_only': stratified_only, 'Fallback_strata': fallback_count, 'Reversed_bound_strata': reversed_count})
eTable4 = pd.DataFrame(et4_rows)
print(eTable4.to_string(index=False, na_rep='', formatters={'Global_lower': '{:.3f}'.format, 'Global_upper': '{:.3f}'.format, 'Global_gray_pct': '{:.1f}'.format, 'Stratified_gray_pct': '{:.1f}'.format, 'Delta_gray_pp': '{:.1f}'.format, 'Global_gray_CI_low': '{:.1f}'.format, 'Global_gray_CI_high': '{:.1f}'.format, 'McNemar_P': et4_p_text}))


# eTable 5
import numpy as np
import pandas as pd
if 'eTable5_comparison' not in globals():
    raise RuntimeError('Invalid input in analysis.')
required_columns = ['Cohort', 'Factor', 'N', 'Acc_global', 'Acc_stratified', 'Delta_pp', 'McNemar_P']
missing = [col for col in required_columns if col not in eTable5_comparison.columns]
if missing:
    raise ValueError('Required columns or results are missing.')
eTable5 = eTable5_comparison[required_columns].copy()
eTable5['Factor'] = eTable5['Factor'].replace({'age': 'Age', 'sex': 'Sex', 'education': 'Education', 'APOE': 'APOE ε4', 'APOE e4': 'APOE ε4'})
numeric_columns = ['N', 'Acc_global', 'Acc_stratified', 'Delta_pp', 'McNemar_P']
for col in numeric_columns:
    eTable5[col] = pd.to_numeric(eTable5[col], errors='raise')
if not np.isfinite(eTable5[numeric_columns].to_numpy()).all():
    raise ValueError('Values must be finite.')
if ((eTable5['N'] <= 0) | (eTable5['N'] % 1 != 0)).any():
    raise ValueError('Invalid input in analysis.')
eTable5['N'] = eTable5['N'].astype(int)
for col in ['Acc_global', 'Acc_stratified', 'McNemar_P']:
    if not eTable5[col].between(0, 1).all():
        raise ValueError('Invalid input in analysis.')
expected_delta = 100 * (eTable5['Acc_stratified'] - eTable5['Acc_global'])
if not np.allclose(eTable5['Delta_pp'], expected_delta, atol=1e-10, rtol=0):
    raise ValueError('Invalid input in analysis.')
cohort_order = ['LiCA', 'A4/LEARN', 'ADNI', 'CADS']
factor_order = ['Age', 'Sex', 'Education', 'APOE ε4']
expected_pairs = {(cohort, factor) for cohort in cohort_order for factor in factor_order}
if eTable5.duplicated(['Cohort', 'Factor']).any():
    raise ValueError('Duplicate cohort, factor, or subgroup rows.')
actual_pairs = set(zip(eTable5['Cohort'], eTable5['Factor']))
if actual_pairs != expected_pairs:
    raise ValueError('Unexpected cohort-by-factor comparisons.')
eTable5 = eTable5.assign(_cohort_order=eTable5['Cohort'].map({name: i for i, name in enumerate(cohort_order)}), _factor_order=eTable5['Factor'].map({name: i for i, name in enumerate(factor_order)})).sort_values(['_cohort_order', '_factor_order']).drop(columns=['_cohort_order', '_factor_order']).reset_index(drop=True)

def et5_p_text(value):
    if value < 0.001:
        return '<.001'
    if value > 0.99:
        return '>.99'
    return f'{value:.3f}' if value < 0.01 else f'{value:.2f}'
print(eTable5.to_string(index=False, formatters={'Acc_global': '{:.3f}'.format, 'Acc_stratified': '{:.3f}'.format, 'Delta_pp': '{:.1f}'.format, 'McNemar_P': et5_p_text}))
print('\nNote: Youden cutoffs were derived and evaluated in the same participants. Global and stratified strategies were compared within the same factor-specific complete analysis subset. P values are from the two-sided exact McNemar test and are unadjusted for multiple comparisons.')


# eTable 6: BMI sensitivity analysis
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

def et6_read_data():
    return [('LiCA', load_analytic_cohort('lica', bmi=True)), ('A4/LEARN', load_analytic_cohort('a4', bmi=True)), ('ADNI', load_analytic_cohort('adni', bmi=True))]

def et6_prepare(df):
    d = df.copy()
    for col in ['p_tau217', 'ab_pet', 'age', 'education', 'apoe4', 'BMI']:
        d[col] = pd.to_numeric(d[col], errors='raise' if col != 'BMI' else 'coerce')
    if not d['ab_pet'].isin([0, 1]).all():
        raise ValueError('ab_pet must contain only 0 and 1.')
    if not np.isfinite(d['p_tau217']).all():
        raise ValueError('p_tau217 contains nonfinite values.')
    if not d['sex'].dropna().isin(['F', 'M']).all():
        raise ValueError('sex must be coded as F or M.')
    if not d['apoe4'].dropna().isin([0, 1]).all():
        raise ValueError('apoe4 must be coded as 0 or 1.')
    d['ab_pet'] = d['ab_pet'].astype(int)
    if 'age_t3' not in d.columns or not pd.api.types.is_numeric_dtype(d['age_t3'].dtype):
        d['age_t3'] = pd.qcut(d['age'], 3, labels=[0, 1, 2]).astype(float)
    d['sex_m'] = d['sex'].map({'F': 0, 'M': 1}).astype(float)
    d.loc[(d['BMI'] < 10) | (d['BMI'] > 60), 'BMI'] = np.nan
    return d

def et6_oof_correct(d, factor_col=None):
    x = d['p_tau217'].to_numpy(dtype=float)
    y = d['ab_pet'].to_numpy(dtype=int)
    n = len(d)
    if np.bincount(y, minlength=2).min() < 10:
        raise ValueError('Each PET outcome class must contain at least 10 participants.')
    global_correct = np.full((5, n), np.nan)
    stratified_correct = np.full((5, n), np.nan)
    if factor_col is not None:
        strata = d[factor_col].to_numpy()
    for repeat in range(5):
        cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=repeat)
        for train, test in cv.split(x, y):
            negative = x[train][y[train] == 0]
            cutoff_global = np.quantile(negative, 0.9)
            prediction_global = x[test] > cutoff_global
            global_correct[repeat, test] = prediction_global == y[test]
            if factor_col is None:
                continue
            prediction_stratified = np.full(len(test), -1, dtype=int)
            for level in np.unique(strata[test]):
                negative_stratum = x[train][(strata[train] == level) & (y[train] == 0)]
                cutoff_stratum = np.quantile(negative_stratum, 0.9) if len(negative_stratum) >= 10 else cutoff_global
                selected = strata[test] == level
                prediction_stratified[selected] = (x[test][selected] > cutoff_stratum).astype(int)
            if (prediction_stratified < 0).any():
                raise ValueError('Some held-out predictions were not assigned.')
            stratified_correct[repeat, test] = prediction_stratified == y[test]
    if not np.isfinite(global_correct).all():
        raise ValueError('Incomplete global OOF predictions.')
    global_person = global_correct.mean(axis=0)
    if factor_col is None:
        return (global_person, None)
    if not np.isfinite(stratified_correct).all():
        raise ValueError('Incomplete stratified OOF predictions.')
    return (global_person, stratified_correct.mean(axis=0))

def et6_mean_ci(values, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(values)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[b] = values[idx].mean()
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])
    return (float(values.mean()), float(ci_low), float(ci_high))
et6_rows = []
for cohort, source in et6_read_data():
    d = et6_prepare(source)
    n_total = len(d)
    n_bmi = int(d['BMI'].notna().sum())
    filtered = d.loc[d['BMI'].between(18.5, 35)].copy()
    n_filtered = len(filtered)
    education_median = filtered['education'].median()
    filtered['edu_med'] = (filtered['education'] >= education_median).astype(float)
    filtered.loc[filtered['education'].isna(), 'edu_med'] = np.nan
    cohort_correct, _ = et6_oof_correct(filtered)
    cohort_accuracy, cohort_low, cohort_high = et6_mean_ci(cohort_correct)
    for factor, col in [('Age', 'age_t3'), ('Sex', 'sex_m'), ('Education', 'edu_med'), ('APOE ε4', 'apoe4')]:
        sub = filtered.dropna(subset=[col]).reset_index(drop=True)
        global_person, stratified_person = et6_oof_correct(sub, col)
        delta_person = 100 * (stratified_person - global_person)
        delta, ci_low, ci_high = et6_mean_ci(delta_person)
        et6_rows.append({'Cohort': cohort, 'N_total': n_total, 'N_BMI': n_bmi, 'N_filtered': n_filtered, 'Factor': factor, 'N_analysis': len(sub), 'Acc_global_CV': cohort_accuracy, 'Acc_global_CI_low': cohort_low, 'Acc_global_CI_high': cohort_high, 'Acc_global_CV_paired': float(global_person.mean()), 'Acc_stratified_CV': float(stratified_person.mean()), 'Delta_pp': delta, 'CI_low': ci_low, 'CI_high': ci_high})
eTable6 = pd.DataFrame(et6_rows)
print(eTable6.to_string(index=False, formatters={'Acc_global_CV': '{:.3f}'.format, 'Acc_global_CI_low': '{:.3f}'.format, 'Acc_global_CI_high': '{:.3f}'.format, 'Acc_global_CV_paired': '{:.3f}'.format, 'Acc_stratified_CV': '{:.3f}'.format, 'Delta_pp': '{:.2f}'.format, 'CI_low': '{:.2f}'.format, 'CI_high': '{:.2f}'.format}))
assert np.allclose(eTable6['Delta_pp'], 100 * (eTable6['Acc_stratified_CV'] - eTable6['Acc_global_CV_paired']), atol=1e-10, rtol=0)


# Export eTables
from pathlib import Path
import pandas as pd
tables = {}
for i in range(1, 7):
    name = f'eTable{i}'
    table = globals().get(name)
    if not isinstance(table, pd.DataFrame) or table.empty:
        raise ValueError('Invalid input in analysis.')
    tables[name] = table
output = OUTPUT_DIR / 'eTables_1-6.xlsx'
with pd.ExcelWriter(output, engine='openpyxl') as writer:
    for name, table in tables.items():
        table.to_excel(writer, sheet_name=name, index=False)
print(f'Saved: {output.resolve()}')


# Figure 1
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from scipy.stats import mannwhitneyu
dfs = {'LiCA': lica, 'A4/LEARN': a4, 'ADNI': adni, 'CADS': cads}
colors = {'LiCA': '#2166ac', 'A4/LEARN': '#b2182b', 'ADNI': '#4dac26', 'CADS': '#8073ac'}
units = {'LiCA': 'pg/mL', 'A4/LEARN': 'U/mL', 'ADNI': 'pg/mL', 'CADS': 'pg/mL'}
n = len(dfs)
assert len(colors) == n and len(units) == n, 'Unexpected input dimensions or coding.'
REQ_COLS = ['p_tau217', 'ab_pet', 'age_t3', 'sex_m', 'edu_med', 'apoe4']
for name, df in dfs.items():
    missing = [c for c in REQ_COLS if c not in df.columns]
    assert not missing, 'Unexpected input dimensions or coding.'
    ab = set(df['ab_pet'].dropna().unique())
    assert ab <= {0, 1}, 'Unexpected input dimensions or coding.'
RNG = np.random.default_rng(42)

def add_strata(d, name):
    d = d.copy()
    age = d['age_t3']
    if not pd.api.types.is_numeric_dtype(age):
        age = age.astype(str).str.strip().map({'T1': 0, 'T2': 1, 'T3': 2, '1': 0, '2': 1, '3': 2})
    d['age_g'] = age.map({0: 'Young', 1: 'Middle', 2: 'Old'})
    d['edu_g'] = d['edu_med'].map({False: 'Low Edu', True: 'High Edu'})
    d['sex_g'] = d['sex_m'].map({0: 'Female', 1: 'Male'})
    d['apoe_g'] = d['apoe4'].map({0: 'Non-E4', 1: 'E4+'})
    return d

def mwu_two_sided(va, vb):
    try:
        _, p = mannwhitneyu(va, vb, alternative='two-sided')
    except TypeError:
        _, p = mannwhitneyu(va, vb)
    return p
fig = plt.figure(figsize=(5 * n, 17))
gs = fig.add_gridspec(4, n, hspace=0.32, wspace=0.18)
for i, (name, df) in enumerate(dfs.items()):
    ax = fig.add_subplot(gs[0, i])
    d = df[['p_tau217', 'ab_pet']].dropna()
    fpr, tpr, _ = roc_curve(d.ab_pet, d.p_tau217)
    ax.plot(fpr, tpr, color=colors[name], lw=2.5, label=f'AUC={auc(fpr, tpr):.3f}')
    ax.plot([0, 1], [0, 1], 'k--', lw=0.8, alpha=0.5)
    ax.scatter(fpr[np.argmin(np.abs(fpr - 0.1))], tpr[np.argmin(np.abs(fpr - 0.1))], s=80, color='black', zorder=5)
    ax.set_title(name, fontweight='bold', fontsize=16)
    ax.legend(loc='lower right', fontsize=10)
    ax.set_xlabel('1 − Specificity', fontsize=11, fontweight='bold')
    ax.set_ylabel('Sensitivity', fontsize=11, fontweight='bold')

def plot_strata(ax, d_sub, name, color, show_ylabel=False):
    d = add_strata(d_sub, name)
    groups = [('Age', 'age_g', ['Young', 'Middle', 'Old'], [(0, 2)]), ('Sex', 'sex_g', ['Female', 'Male'], [(0, 1)]), ('Education', 'edu_g', ['High Edu', 'Low Edu'], [(0, 1)]), ('APOE ε4', 'apoe_g', ['Non-E4', 'E4+'], [(0, 1)])]
    pos = 0
    positions = []
    data = []
    labels = []
    pair_pos = []
    for gname, gcol, levels, pairs in groups:
        gstart = pos
        for lv in levels:
            vals = d[d[gcol] == lv].p_tau217.dropna().values
            data.append(vals)
            positions.append(pos)
            labels.append(lv)
            rng = np.random.default_rng(42)
            ax.scatter(pos + rng.normal(0, 0.07, len(vals)), vals, alpha=0.3, s=8, color=color, zorder=1)
            pos += 1
        for a, b in pairs:
            va = d[d[gcol] == levels[a]].p_tau217.dropna().values
            vb = d[d[gcol] == levels[b]].p_tau217.dropna().values
            if len(va) > 5 and len(vb) > 5:
                p = mwu_two_sided(va, vb)
                pair_pos.append((gstart + a, gstart + b, p))
        pos += 1.2
    bp = ax.boxplot(data, positions=positions, patch_artist=True, showfliers=False, widths=0.6)
    for patch in bp['boxes']:
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=8.5, rotation=35, fontweight='bold', ha='right', rotation_mode='anchor')
    ymin, ymax = ax.get_ylim()
    for pa, pb, p in pair_pos:
        y = ymax * 1.02
        ax.plot([pa, pb], [y, y], 'k-', lw=1)
        stars = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'NS'
        ax.text((pa + pb) / 2, y, f'{stars}', ha='center', fontsize=9)
    ax.set_ylim(ymin, ymax * 1.15)
    if show_ylabel:
        ax.set_ylabel(f'p-tau217', fontsize=11, fontweight='bold')
for i, (name, df) in enumerate(dfs.items()):
    d = df[['p_tau217', 'ab_pet', 'age_t3', 'sex_m', 'edu_med', 'apoe4']].dropna(subset=['p_tau217', 'ab_pet']).copy()
    axB = fig.add_subplot(gs[1, i])
    plot_strata(axB, d[d.ab_pet == 1], name, '#d6604d', show_ylabel=i == 0)
    axC = fig.add_subplot(gs[2, i])
    plot_strata(axC, d[d.ab_pet == 0], name, '#999999', show_ylabel=i == 0)
fig.canvas.draw()
for row, title in [(1, 'Aβ-positive'), (2, 'Aβ-negative')]:
    left_position = gs[row, 0].get_position(fig)
    right_position = gs[row, n - 1].get_position(fig)
    x_center = (left_position.x0 + right_position.x1) / 2
    fig.text(x_center, left_position.y1 + 0.008, title, fontsize=16, fontweight='bold', fontfamily='Arial', ha='center', va='bottom', color='black')
for row, label in enumerate(['A', 'B', 'C']):
    panel_position = gs[row, 0].get_position(fig)
    fig.text(panel_position.x0 - 0.035, panel_position.y1 + 0.012, label, fontsize=16, fontweight='bold', fontfamily='Arial', ha='left', va='bottom', color='black')
fig.savefig(OUTPUT_DIR / 'fig1.pdf', dpi=300, bbox_inches='tight')


# Figure 2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.size': 11, 'font.family': 'Arial', 'font.weight': 'bold', 'axes.titleweight': 'bold', 'axes.labelweight': 'bold'})
if 'eTable1' not in globals():
    raise RuntimeError('Invalid input in analysis.')
required_columns = ['Cohort', 'Factor', 'Level', 'N', 'Global_cutoff', 'Sens', 'Spec', 'Acc_CV']
missing = [col for col in required_columns if col not in eTable1.columns]
if missing:
    raise ValueError('Required columns or results are missing.')
fig2_source = eTable1[required_columns].copy()
factor_map = {'global': 'Global', 'age': 'Age', 'sex': 'Sex', 'education': 'Education', 'apoe': 'APOE ε4', 'apoe e4': 'APOE ε4', 'apoe ε4': 'APOE ε4'}
fig2_source['Factor'] = fig2_source['Factor'].astype(str).str.strip().str.lower().map(factor_map)
if fig2_source['Factor'].isna().any():
    raise ValueError('Invalid input in analysis.')
numeric_columns = ['N', 'Global_cutoff', 'Sens', 'Spec', 'Acc_CV']
for col in numeric_columns:
    fig2_source[col] = pd.to_numeric(fig2_source[col], errors='raise')
if not np.isfinite(fig2_source[numeric_columns].to_numpy()).all():
    raise ValueError('Values must be finite.')
for col in ['Sens', 'Spec', 'Acc_CV']:
    if not fig2_source[col].between(0, 1).all():
        raise ValueError('Invalid input in analysis.')
if fig2_source.duplicated(['Cohort', 'Factor', 'Level']).any():
    raise ValueError('Duplicate cohort, factor, or subgroup rows.')
cohort_order = ['LiCA', 'A4/LEARN', 'ADNI', 'CADS']
if set(fig2_source['Cohort']) != set(cohort_order):
    raise ValueError('Invalid input in analysis.')
size_map = {('Age', 'Young'): 60, ('Age', 'Mid'): 110, ('Age', 'Old'): 160, ('Sex', '0'): 60, ('Sex', '1'): 140, ('Education', '0'): 60, ('Education', '1'): 140, ('APOE ε4', '0'): 60, ('APOE ε4', '1'): 140}

def fig2_subgroup_order(factor, label):
    """Sort existing table labels without redefining strata."""
    text = str(label).strip()
    if factor == 'Age':
        lower = text.lstrip('[(').split(',')[0]
        return float(lower)
    text = text.lower()
    if factor == 'Sex':
        mapping = {'female': 0, 'male': 1}
        if text in mapping:
            return mapping[text]
    elif factor == 'Education':
        if text.startswith('low'):
            return 0
        if text.startswith('high'):
            return 1
    elif factor == 'APOE ε4':
        if text.startswith('non'):
            return 0
        if 'carrier' in text:
            return 1
    raise ValueError('Invalid input in fig2_subgroup_order.')
overall_rows = []
rows = []
for cname in cohort_order:
    cohort_data = fig2_source.loc[fig2_source['Cohort'] == cname]
    global_rows = cohort_data.loc[cohort_data['Factor'] == 'Global']
    if len(global_rows) != 1:
        raise ValueError('Invalid input in analysis.')
    global_row = global_rows.iloc[0]
    overall_rows.append({'cohort': cname, 'sens': float(global_row['Sens']), 'spec': float(global_row['Spec']), 'acc': float(global_row['Acc_CV'])})
    for fname in ['Age', 'Sex', 'Education', 'APOE ε4']:
        sub = cohort_data.loc[cohort_data['Factor'] == fname].copy()
        expected = 3 if fname == 'Age' else 2
        if len(sub) != expected:
            raise ValueError('Invalid input in analysis.')
        sub['_order'] = sub['Level'].map(lambda label: fig2_subgroup_order(fname, label))
        if sub['_order'].duplicated().any():
            raise ValueError('Duplicate cohort, factor, or subgroup rows.')
        sub = sub.sort_values('_order').reset_index(drop=True)
        strata = ['Young', 'Mid', 'Old'] if fname == 'Age' else ['0', '1']
        for stratum, (_, row) in zip(strata, sub.iterrows()):
            rows.append({'cohort': cname, 'factor': fname, 'stratum': stratum, 'sens': float(row['Sens']), 'spec': float(row['Spec']), 'acc': float(row['Acc_CV']), 'size': size_map[fname, stratum]})
overall = pd.DataFrame(overall_rows)
res = pd.DataFrame(rows)
cohorts = {'LiCA': '#2166ac', 'A4/LEARN': '#b2182b', 'ADNI': '#4dac26', 'CADS': '#8073ac'}
markers = {'Age': 'o', 'Sex': 's', 'Education': '^', 'APOE ε4': 'D'}
factor_bg = {'Age': '#c6dbef', 'Sex': '#fdd0a2', 'Education': '#c7e9c0', 'APOE ε4': '#fcbba1'}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={'width_ratios': [1.3, 1.3]})
for _, r in res.iterrows():
    ax1.scatter(r['spec'], r['sens'], c=cohorts[r['cohort']], marker=markers[r['factor']], s=r['size'], edgecolors='black', linewidth=0.8, alpha=0.85, zorder=3)
for _, o in overall.iterrows():
    ax1.scatter(o['spec'], o['sens'], c=cohorts[o['cohort']], marker='*', s=400, edgecolors='black', linewidth=1.0, zorder=5)
ax1.axvline(0.9, color='gray', ls='--', lw=1, alpha=0.6)
ax1.set_xlabel('Specificity')
ax1.set_ylabel('Sensitivity')
ax1.set_xlim(0.73, 1.0)
ax1.set_ylim(0.5, 0.95)
for side in ['top', 'right']:
    ax1.spines[side].set_visible(False)
leg_cohort = [Line2D([0], [0], marker='o', color='w', markerfacecolor=cohorts[name], markeredgecolor='black', markersize=10, label=name) for name in cohort_order]
leg1 = ax1.legend(handles=leg_cohort, fontsize=9, loc='upper right', title='Cohort', title_fontsize=10)
ax1.add_artist(leg1)
factor_leg = [Line2D([0], [0], marker='o', color='w', markerfacecolor='none', markeredgecolor='black', markersize=5, label='Age:Young'), Line2D([0], [0], marker='o', color='w', markerfacecolor='none', markeredgecolor='black', markersize=8, label='Age:Mid'), Line2D([0], [0], marker='o', color='w', markerfacecolor='none', markeredgecolor='black', markersize=11, label='Age:Old'), Line2D([0], [0], marker='s', color='w', markerfacecolor='none', markeredgecolor='black', markersize=5, label='Sex:Female'), Line2D([0], [0], marker='s', color='w', markerfacecolor='none', markeredgecolor='black', markersize=10, label='Sex:Male'), Line2D([0], [0], marker='^', color='w', markerfacecolor='none', markeredgecolor='black', markersize=5, label='Education:Low'), Line2D([0], [0], marker='^', color='w', markerfacecolor='none', markeredgecolor='black', markersize=10, label='Education:High'), Line2D([0], [0], marker='D', color='w', markerfacecolor='none', markeredgecolor='black', markersize=5, label='APOE ε4:non-carrier'), Line2D([0], [0], marker='D', color='w', markerfacecolor='none', markeredgecolor='black', markersize=10, label='APOE ε4:carrier'), Line2D([0], [0], marker='*', color='w', markerfacecolor='gray', markeredgecolor='black', markersize=10, label='Overall')]
ax1.legend(handles=factor_leg, fontsize=8, loc='lower left', title='Factor (size = stratum)', title_fontsize=9)
factor_order = ['Age', 'Sex', 'Education', 'APOE ε4']
ordered_rows = []
for factor in factor_order:
    for cohort in cohort_order:
        selected = res.loc[(res['factor'] == factor) & (res['cohort'] == cohort)]
        for _, row in selected.iterrows():
            ordered_rows.append(row)
ordered = pd.DataFrame(ordered_rows).reset_index(drop=True)
start = 0
for factor in factor_order:
    n = int((ordered['factor'] == factor).sum())
    ax2.axhspan(start - 0.5, start + n - 0.5, color=factor_bg[factor], alpha=0.5, zorder=0)
    start += n
colors_b = [cohorts[name] for name in ordered['cohort']]
ax2.scatter(ordered['acc'], range(len(ordered)), c=colors_b, s=90, edgecolors='black', linewidth=0.8, zorder=3)
ax2.axvline(0.8, color='red', ls='--', lw=1, alpha=0.5)
overall_y = [-1, -2, -3, -4]
for i, (_, o) in enumerate(overall.iterrows()):
    ax2.scatter(o['acc'], overall_y[i], c=cohorts[o['cohort']], marker='*', s=300, edgecolors='black', linewidth=0.8, zorder=5)
ax2.axhspan(-3.5, -0.5, color='white', alpha=0.8, zorder=0)
yticklabels = []
for _, r in ordered.iterrows():
    if r['factor'] == 'Sex':
        label = 'Female' if r['stratum'] == '0' else 'Male'
    elif r['factor'] == 'Education':
        label = 'Low' if r['stratum'] == '0' else 'High'
    elif r['factor'] == 'APOE ε4':
        label = 'non-carrier' if r['stratum'] == '0' else 'carrier'
    else:
        label = r['stratum']
    yticklabels.append(f"{r['factor']}: {label} ({r['cohort'][:4]})")
all_yticks = overall_y + list(range(len(ordered)))
all_ylabels = ['Overall (LiCA)', 'Overall (A4/L)', 'Overall (ADNI)', 'Overall (CADS)'] + yticklabels
ax2.set_yticks(all_yticks)
ax2.set_yticklabels(all_ylabels, fontsize=8)
ax2.set_xlabel('Cross-validated accuracy')
ax2.set_xlim(0.65, 0.95)
ax2.invert_yaxis()
for side in ['top', 'right']:
    ax2.spines[side].set_visible(False)
ax2.legend(handles=leg_cohort, fontsize=9, loc='upper left', title='Cohort', title_fontsize=10)
plt.tight_layout()
for ax, label in zip([ax1, ax2], ['A', 'B']):
    ax.text(-0.12, 1.04, label, transform=ax.transAxes, fontsize=16, fontweight='bold', fontfamily='Arial', ha='left', va='bottom', clip_on=False)
plt.savefig(OUTPUT_DIR / 'fig2_stratum_perf.pdf', dpi=300, bbox_inches='tight')
plt.show()


# Figure 3
import numpy as np
import matplotlib.pyplot as plt
acc_results = acc_r.copy()
auc_results = auc_r.copy()
plt.rcParams.update({'font.size': 13, 'font.family': 'Arial', 'font.weight': 'bold', 'axes.titleweight': 'bold', 'axes.labelweight': 'bold'})
factors = ['Age', 'Sex', 'Education', 'APOE ε4']
cohorts = ['LiCA', 'A4/LEARN', 'ADNI', 'CADS']
factor_bg = ['#c6dbef', '#fdd0a2', '#c7e9c0', '#fcbba1']
required = [(f, c) for f in factors for c in cohorts]
for label, results in [('ΔAccuracy', acc_results), ('ΔAUC', auc_results)]:
    missing = [key for key in required if key not in results]
    if missing:
        raise ValueError(f'{label}: missing main-analysis results: {missing}')
    for key in required:
        values = np.asarray(results[key], dtype=float)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise ValueError(f'{label}: invalid result for {key}: {results[key]}')
        if values[1] > values[2]:
            raise ValueError(f'{label}: reversed CI for {key}: {results[key]}')
positions = {}
centers = {}
y = 0.0
for factor in factors:
    start = y
    for cohort in cohorts:
        positions[factor, cohort] = y
        y += 1
    centers[factor] = (start + y - 1) / 2
    y += 0.8
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 8), sharey=True, gridspec_kw={'width_ratios': [1.2, 1], 'wspace': 0.12})

def draw(ax, results, xlabel, title, is_auc=False):
    points = np.array([results[k][0] for k in required], dtype=float)
    lows = np.array([results[k][1] for k in required], dtype=float)
    highs = np.array([results[k][2] for k in required], dtype=float)
    xmin = min(0.0, points.min(), lows.min())
    xmax = max(0.0, points.max(), highs.max())
    span = max(xmax - xmin, 0.002 if is_auc else 0.5)
    offset = 0.035 * span
    for fi, factor in enumerate(factors):
        first = positions[factor, cohorts[0]]
        last = positions[factor, cohorts[-1]]
        ax.axhspan(first - 0.5, last + 0.5, alpha=0.4, color=factor_bg[fi], zorder=0)
    for key in required:
        point, lo, hi = map(float, results[key])
        row = positions[key]
        if lo <= 0 <= hi:
            color = '#666666'
        elif hi < 0:
            color = '#b2182b'
        else:
            color = '#4dac26'
        ax.hlines(row, lo, hi, color=color, linewidth=1.8, zorder=4)
        ax.vlines([lo, hi], row - 0.1, row + 0.1, color=color, linewidth=1.8, zorder=4)
        ax.plot(point, row, 'o', color=color, markersize=9, markeredgecolor='black', markeredgewidth=0.8, zorder=5)
        text = f'{point:+.4f}' if is_auc else f'{point:+.1f}'
        ax.text(max(point, hi) + offset, row, text, va='center', ha='left', fontsize=11, fontweight='bold')
    ax.axvline(0, color='black', lw=1.5)
    ax.set_yticks([positions[k] for k in required])
    ax.set_yticklabels([c for _, c in required], fontsize=13, fontweight='bold')
    ax.set_ylim(max(positions.values()) + 0.7, -0.8)
    ax.set_xlim(xmin - 0.08 * span, xmax + 0.38 * span)
    ax.set_xlabel(xlabel, fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=15, fontweight='bold')
    ax.tick_params(axis='x', labelsize=12)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
draw(ax1, acc_results, 'Δ Accuracy, percentage points', 'A. Classification Cross-Validated Accuracy')
draw(ax2, auc_results, 'Δ AUC', 'B. Discrimination (Incremental AUC)', is_auc=True)
for factor in factors:
    ax2.text(1.04, centers[factor], factor, transform=ax2.get_yaxis_transform(), rotation=90, va='center', ha='center', fontsize=14, fontweight='bold', style='italic', clip_on=False)
fig.subplots_adjust(left=0.1, right=0.93, bottom=0.1, top=0.92)
fig.savefig(OUTPUT_DIR / 'fig3_combined.pdf', dpi=300, bbox_inches='tight')
plt.show()


# Figure 4
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def fig4_prepare_factors(df):
    d = df.copy()
    required = ['p_tau217', 'ab_pet', 'age_t3', 'edu_med', 'apoe4']
    missing = [col for col in required if col not in d.columns]
    if missing:
        raise ValueError('Required columns or results are missing.')
    for col in ['p_tau217', 'ab_pet', 'apoe4']:
        d[col] = pd.to_numeric(d[col], errors='raise')
    original_age = d['age_t3']
    if pd.api.types.is_numeric_dtype(original_age.dtype):
        age_codes = pd.to_numeric(original_age, errors='raise').astype(float)
    else:
        labels = original_age.astype(str).str.strip()
        labels = labels.where(original_age.notna(), np.nan)
        observed = set(labels.dropna().unique())
        if observed.issubset({'T1', 'T2', 'T3'}):
            age_codes = labels.map({'T1': 0, 'T2': 1, 'T3': 2}).astype(float)
        else:
            age_codes = pd.to_numeric(labels, errors='raise').astype(float)
    if set(age_codes.dropna().unique()) == {1.0, 2.0, 3.0}:
        age_codes = age_codes - 1
    if not age_codes.dropna().isin([0, 1, 2]).all():
        raise ValueError('Check age-tertile coding (0, 1, 2).')
    d['age_t3'] = age_codes
    if 'sex_m' not in d.columns:
        if 'sex' not in d.columns:
            raise ValueError('Unexpected sex coding.')
        if not d['sex'].dropna().isin(['F', 'M']).all():
            raise ValueError('Unexpected sex coding.')
        d['sex_m'] = d['sex'].map({'F': 0.0, 'M': 1.0})
    else:
        d['sex_m'] = pd.to_numeric(d['sex_m'], errors='raise').astype(float)
        if 'sex' in d.columns:
            d.loc[d['sex'].isna(), 'sex_m'] = np.nan
    d['edu_med'] = pd.to_numeric(d['edu_med'], errors='raise').astype(float)
    if 'education' in d.columns:
        d.loc[d['education'].isna(), 'edu_med'] = np.nan
    for col in ['sex_m', 'edu_med', 'apoe4']:
        if not d[col].dropna().isin([0, 1]).all():
            raise ValueError('Invalid input in fig4_prepare_factors.')
    return d

def fig4_dual_cutoffs(d):
    pos = d.loc[d['ab_pet'] == 1, 'p_tau217']
    neg = d.loc[d['ab_pet'] == 0, 'p_tau217']
    if pos.empty or neg.empty:
        raise ValueError('Invalid input in fig4_dual_cutoffs.')
    lower = float(np.quantile(pos, 0.1))
    upper = float(np.quantile(neg, 0.9))
    return (lower, upper)

def fig4_gray_mask(pt, lower, upper):
    return pt.ge(lower) & pt.le(upper)
cohorts = [('LiCA', lica), ('A4/LEARN', a4), ('ADNI', adni), ('CADS', cads)]
factor_info = [('Age', 'age_t3', [0, 1, 2]), ('Sex', 'sex_m', [0, 1]), ('Education', 'edu_med', [0, 1]), ('APOE ε4', 'apoe4', [0, 1])]
units = {'LiCA': 'pg/mL', 'A4/LEARN': 'U/mL', 'ADNI': 'pg/mL', 'CADS': 'pg/mL'}
n_rows = len(factor_info)
n_cols = len(cohorts)
panels = {}
summary_rows = []
for c, (cohort_name, raw_df) in enumerate(cohorts):
    df = fig4_prepare_factors(raw_df)
    df = df.loc[df['ab_pet'].isin([0, 1]) & np.isfinite(df['p_tau217'])].copy()
    for r, (factor_name, factor_col, levels) in enumerate(factor_info):
        d = df.dropna(subset=[factor_col]).copy().reset_index(drop=True)
        if d.empty:
            raise ValueError('Invalid input in analysis.')
        if not d[factor_col].isin(levels).all():
            raise ValueError('Invalid input in analysis.')
        lower_global, upper_global = fig4_dual_cutoffs(d)
        if lower_global > upper_global:
            raise ValueError('Invalid input in analysis.')
        gray_global = fig4_gray_mask(d['p_tau217'], lower_global, upper_global)
        gray_stratum = pd.Series(False, index=d.index)
        cutoff_pairs = []
        n_fallback = 0
        n_reversed = 0
        for level in levels:
            mask = d[factor_col].eq(level)
            sub = d.loc[mask]
            if sub.empty:
                continue
            n_positive = int(sub['ab_pet'].eq(1).sum())
            n_negative = int(sub['ab_pet'].eq(0).sum())
            if n_positive >= 10 and n_negative >= 10:
                lower_stratum, upper_stratum = fig4_dual_cutoffs(sub)
            else:
                lower_stratum = lower_global
                upper_stratum = upper_global
                n_fallback += 1
            if lower_stratum > upper_stratum:
                gray_stratum.loc[mask] = True
                n_reversed += 1
            else:
                gray_stratum.loc[mask] = fig4_gray_mask(sub['p_tau217'], lower_stratum, upper_stratum).to_numpy()
            cutoff_pairs.append((lower_stratum, upper_stratum))
        global_pct = float(gray_global.mean() * 100)
        stratum_pct = float(gray_stratum.mean() * 100)
        panels[r, c] = {'data': d, 'lower': lower_global, 'upper': upper_global, 'pairs': cutoff_pairs, 'global_pct': global_pct, 'stratum_pct': stratum_pct, 'reversed_strata': n_reversed}
        summary_rows.append({'Cohort': cohort_name, 'Factor': factor_name, 'N': len(d), 'Cohort_wide_lower': lower_global, 'Cohort_wide_upper': upper_global, 'Cohort_wide_gray_pct': global_pct, 'Stratum_specific_gray_pct': stratum_pct, 'Delta_gray_pp': stratum_pct - global_pct, 'Fallback_strata': n_fallback, 'Reversed_bound_strata': n_reversed})
with plt.rc_context({'font.size': 10, 'font.family': 'Arial', 'font.weight': 'bold', 'axes.titleweight': 'bold', 'axes.labelweight': 'bold'}):
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 13.3), sharex='col', squeeze=False)
    for c, (cohort_name, _) in enumerate(cohorts):
        pooled_pt = pd.concat([panels[r, c]['data']['p_tau217'] for r in range(n_rows)], ignore_index=True)
        xmin = pooled_pt.quantile(0.005)
        xmax = pooled_pt.quantile(0.995)
        if xmin >= xmax:
            xmin = pooled_pt.min() - 0.01
            xmax = pooled_pt.max() + 0.01
        bins = np.linspace(xmin, xmax, 50)
        for r, (factor_name, _, _) in enumerate(factor_info):
            ax = axes[r, c]
            panel = panels[r, c]
            d = panel['data']
            ax.hist(d.loc[d['ab_pet'] == 0, 'p_tau217'], bins=bins, density=True, alpha=0.5, color='#999999', label='Aβ−')
            ax.hist(d.loc[d['ab_pet'] == 1, 'p_tau217'], bins=bins, density=True, alpha=0.5, color='#d6604d', label='Aβ+')
            ax.axvspan(panel['lower'], panel['upper'], alpha=0.15, color='#fdae61', zorder=1)
            ax.axvline(panel['lower'], color='black', lw=2, zorder=4, label='Cohort-wide cutoffs')
            ax.axvline(panel['upper'], color='black', lw=2, zorder=4)
            lower_outer = min((lower for lower, upper in panel['pairs']))
            upper_outer = max((upper for lower, upper in panel['pairs']))
            ax.axvline(lower_outer, color='#b2182b', ls='--', lw=1.5, zorder=5, label='Stratum-specific outer limits')
            ax.axvline(upper_outer, color='#b2182b', ls='--', lw=1.5, zorder=5)
            annotation = f"N = {len(d):,}\nGray zone\nCohort-wide: {panel['global_pct']:.1f}%\nStratum-specific: {panel['stratum_pct']:.1f}%"
            if panel['reversed_strata']:
                annotation += f"\nReversed-bound strata: {panel['reversed_strata']}"
            ax.text(0.97, 0.97, annotation, transform=ax.transAxes, ha='right', va='top', fontsize=8, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            if r == 0:
                ax.set_title(cohort_name, fontsize=13)
            if c == 0:
                ax.set_ylabel(f'{factor_name}\nDensity', fontsize=11)
            if r == n_rows - 1:
                ax.set_xlabel(f'p-tau217 ({units[cohort_name]})', fontsize=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=[0.035, 0.045, 1, 0.99])
    fig.canvas.draw()
    for r, label in enumerate(['A', 'B', 'C', 'D']):
        position = axes[r, 0].get_position()
        fig.text(0.05, position.y1 - 0.005, label, fontsize=16, fontweight='bold', fontfamily='Arial', ha='left', va='bottom', color='black')
    fig.savefig(OUTPUT_DIR / 'fig4_grayzone_stratified.pdf', dpi=300, bbox_inches='tight')
    plt.show()

