"""
analysis.py
===========
MortalityMap — Full Statistical Analysis Pipeline
Applies 6 peer-reviewed statistical methods to the Medicare dataset.

Methods:
  1. Descriptive Statistics & Normality Testing
  2. Kaplan-Meier Survival Analysis + Log-rank Test
  3. Cox Proportional Hazards Regression
  4. Poisson Regression (30-day Readmission)
  5. Principal Component Analysis (Comorbidity Structure)
  6. Multiple Comparison Correction

Usage:
    python src/analysis.py

All figures saved to: outputs/
All results printed to console.
"""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats

# Survival analysis
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import multivariate_logrank_test

# ML / Stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

# ── Paths ─────────────────────────────────────────────────────
ROOT    = Path(__file__).parent.parent
DATA    = ROOT / 'data' / 'medicare_synthetic.csv'
OUT     = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

# ── Plot Style ────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor':  '#0a0e1a',
    'axes.facecolor':    '#111828',
    'axes.edgecolor':    '#1e2d45',
    'axes.labelcolor':   '#b0bdd4',
    'xtick.color':       '#6b7a99',
    'ytick.color':       '#6b7a99',
    'text.color':        '#e8edf5',
    'grid.color':        '#1e2d45',
    'grid.linewidth':    0.5,
    'legend.facecolor':  '#111828',
    'legend.edgecolor':  '#1e2d45',
    'font.family':       'monospace',
    'axes.titlesize':    13,
    'axes.labelsize':    11,
})

COLORS = {
    'CHF':  '#ff6b6b',
    'COPD': '#00d4aa',
    'T2DM': '#ffd166',
    'accent': '#00d4aa',
    'gold': '#ffd166',
    'muted': '#6b7a99',
}

DIVIDER = "=" * 65


# ═════════════════════════════════════════════════════════════
#  LOAD DATA
# ═════════════════════════════════════════════════════════════
def load_data():
    if not DATA.exists():
        raise FileNotFoundError(
            f"\n❌  Data file not found: {DATA}\n"
            "    Please run: python src/generate_data.py  first.\n"
        )
    df = pd.read_csv(DATA, parse_dates=['admit_date'])
    print(f"\n✅  Loaded {len(df):,} patient records from {DATA.name}")
    return df


# ═════════════════════════════════════════════════════════════
#  1. DESCRIPTIVE STATISTICS
# ═════════════════════════════════════════════════════════════
def descriptive_statistics(df):
    print(f"\n{DIVIDER}")
    print("  STEP 1 — DESCRIPTIVE STATISTICS & NORMALITY TESTING")
    print(DIVIDER)

    numeric_cols = ['age_at_admission', 'cci_score', 'survival_days', 'prior_admits_12mo']

    print("\n── Overall Summary ──────────────────────────────────────")
    print(df[numeric_cols].describe().round(2).to_string())

    print("\n── Cohort Breakdown ─────────────────────────────────────")
    grp = df.groupby('primary_dx').agg(
        n            = ('patient_id', 'count'),
        mean_age     = ('age_at_admission', 'mean'),
        mortality_pct= ('event_occurred', lambda x: x.mean()*100),
        readmit_pct  = ('readmit_30d', lambda x: x.mean()*100),
        mean_cci     = ('cci_score', 'mean'),
        median_surv  = ('survival_days', 'median'),
    ).round(2)
    print(grp.to_string())

    print("\n── Shapiro-Wilk Normality Tests ─────────────────────────")
    for col in numeric_cols:
        stat, p = stats.shapiro(df[col].sample(min(500, len(df)), random_state=42))
        normal = "NORMAL" if p > 0.05 else "NON-NORMAL (→ use non-parametric)"
        print(f"  {col:<25} W={stat:.4f}  p={p:.4f}  [{normal}]")

    print("\n── Chi-square: Sex × Primary Dx ─────────────────────────")
    ct = pd.crosstab(df['sex'], df['primary_dx'])
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    print(f"  χ²={chi2:.2f}, df={dof}, p={p:.4f}")

    # Figure: Demographics
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle('Cohort Demographics & Baseline Characteristics', fontsize=14, color='#e8edf5', y=1.01)

    cohort_counts = df['primary_dx'].value_counts()
    axes[0,0].bar(cohort_counts.index, cohort_counts.values,
                  color=[COLORS[c] for c in cohort_counts.index])
    axes[0,0].set_title('Cohort Size')
    axes[0,0].set_ylabel('Patients')

    for dx, col in COLORS.items():
        if dx in df['primary_dx'].unique():
            axes[0,1].hist(df[df['primary_dx']==dx]['age_at_admission'],
                           alpha=0.6, bins=25, label=dx, color=col)
    axes[0,1].set_title('Age Distribution by Cohort')
    axes[0,1].legend()

    for dx, col in COLORS.items():
        if dx in df['primary_dx'].unique():
            axes[0,2].hist(df[df['primary_dx']==dx]['cci_score'],
                           alpha=0.6, bins=20, label=dx, color=col)
    axes[0,2].set_title('Charlson Comorbidity Index')
    axes[0,2].legend()

    mort = df.groupby('primary_dx')['event_occurred'].mean() * 100
    axes[1,0].bar(mort.index, mort.values,
                  color=[COLORS[c] for c in mort.index])
    axes[1,0].set_title('1-Year Mortality Rate (%)')
    axes[1,0].set_ylabel('Mortality %')

    readm = df.groupby('primary_dx')['readmit_30d'].mean() * 100
    axes[1,1].bar(readm.index, readm.values,
                  color=[COLORS[c] for c in readm.index])
    axes[1,1].set_title('30-Day Readmission Rate (%)')

    qual_mort = df.groupby('hospital_quality')['event_occurred'].mean() * 100
    axes[1,2].bar(qual_mort.index.map({1:'Low',2:'Mid',3:'High'}),
                  qual_mort.values, color=['#ff6b6b','#ffd166','#00d4aa'])
    axes[1,2].set_title('Mortality by Hospital Quality Tier')

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT / '01_descriptive_statistics.png', dpi=150,
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print("\n  📊  Saved → outputs/01_descriptive_statistics.png")


# ═════════════════════════════════════════════════════════════
#  2. KAPLAN-MEIER SURVIVAL ANALYSIS
# ═════════════════════════════════════════════════════════════
def kaplan_meier(df):
    print(f"\n{DIVIDER}")
    print("  STEP 2 — KAPLAN-MEIER SURVIVAL ANALYSIS")
    print(DIVIDER)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Kaplan-Meier Survival Analysis', fontsize=14, color='#e8edf5')

    # ── Plot 1: KM by diagnosis ───────────────────────────────
    ax = axes[0]
    kmf = KaplanMeierFitter()
    for dx in ['CHF', 'COPD', 'T2DM']:
        mask = df['primary_dx'] == dx
        kmf.fit(df.loc[mask,'survival_days'],
                df.loc[mask,'event_occurred'],
                label=f"{dx} (n={mask.sum():,})")
        kmf.plot_survival_function(ax=ax, ci_show=True,
                                   color=COLORS[dx], linewidth=2.5)

    ax.set_title('Survival by Primary Diagnosis')
    ax.set_xlabel('Follow-up Time (Days)')
    ax.set_ylabel('Survival Probability')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

    # Log-rank test
    results = multivariate_logrank_test(
        df['survival_days'], df['primary_dx'], df['event_occurred']
    )
    ax.text(0.05, 0.08,
            f"Log-rank χ²={results.test_statistic:.1f}\np={results.p_value:.2e}",
            transform=ax.transAxes, fontsize=10,
            color='#00d4aa', bbox=dict(boxstyle='round', facecolor='#0a0e1a', alpha=0.8))

    print(f"\n  Log-rank Test (global):  χ²={results.test_statistic:.2f},  p={results.p_value:.4e}")

    # ── Plot 2: KM by hospital quality ───────────────────────
    ax2 = axes[1]
    qual_colors = {1: '#ff6b6b', 2: '#ffd166', 3: '#00d4aa'}
    qual_labels  = {1: 'Low Quality', 2: 'Mid Quality', 3: 'High Quality'}
    for q in [1, 2, 3]:
        mask = df['hospital_quality'] == q
        kmf.fit(df.loc[mask,'survival_days'],
                df.loc[mask,'event_occurred'],
                label=f"{qual_labels[q]} (n={mask.sum():,})")
        kmf.plot_survival_function(ax=ax2, ci_show=True,
                                   color=qual_colors[q], linewidth=2.5)

    results2 = multivariate_logrank_test(
        df['survival_days'], df['hospital_quality'], df['event_occurred']
    )
    ax2.text(0.05, 0.08,
             f"Log-rank χ²={results2.test_statistic:.1f}\np={results2.p_value:.2e}",
             transform=ax2.transAxes, fontsize=10,
             color='#00d4aa', bbox=dict(boxstyle='round', facecolor='#0a0e1a', alpha=0.8))
    ax2.set_title('Survival by Hospital Quality Tier')
    ax2.set_xlabel('Follow-up Time (Days)')
    ax2.set_ylabel('Survival Probability')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1.05)

    print(f"  Log-rank Test (quality): χ²={results2.test_statistic:.2f},  p={results2.p_value:.4e}")

    plt.tight_layout()
    fig.savefig(OUT / '02_kaplan_meier.png', dpi=150,
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print("  📊  Saved → outputs/02_kaplan_meier.png")

    # Median survival times
    print("\n  Median Survival Times by Cohort:")
    for dx in ['CHF', 'COPD', 'T2DM']:
        mask = df['primary_dx'] == dx
        kmf.fit(df.loc[mask,'survival_days'], df.loc[mask,'event_occurred'])
        med = kmf.median_survival_time_
        print(f"    {dx}:  {med:.0f} days")


# ═════════════════════════════════════════════════════════════
#  3. COX PROPORTIONAL HAZARDS MODEL
# ═════════════════════════════════════════════════════════════
def cox_regression(df):
    print(f"\n{DIVIDER}")
    print("  STEP 3 — COX PROPORTIONAL HAZARDS REGRESSION")
    print(DIVIDER)

    cox_df = df.copy()
    cox_df['sex_male']    = (cox_df['sex'] == 'Male').astype(int)
    cox_df['dx_chf']      = (cox_df['primary_dx'] == 'CHF').astype(int)
    cox_df['dx_copd']     = (cox_df['primary_dx'] == 'COPD').astype(int)

    covariates = [
        'age_at_admission', 'sex_male', 'cci_score',
        'hospital_quality', 'dx_chf', 'dx_copd',
        'renal_failure', 'pulmonary_htn', 'peripheral_neuropathy',
        'atrial_fibrillation', 'rural_flag', 'prior_admits_12mo'
    ]

    model_df = cox_df[covariates + ['survival_days', 'event_occurred']].dropna()

    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(model_df, duration_col='survival_days', event_col='event_occurred',
            show_progress=False)

    print(f"\n  Harrell C-index (discrimination):  {cph.concordance_index_:.4f}")
    print(f"  Concordance ~ 0.5=random, 0.7=good, 0.8+=excellent\n")
    print("  ── Hazard Ratios (HR > 1 = higher risk) ───────────────")
    summary = cph.summary[['exp(coef)', 'exp(coef) lower 95%',
                             'exp(coef) upper 95%', 'p']].copy()
    summary.columns = ['HR', 'HR_lower', 'HR_upper', 'p_value']
    summary = summary.sort_values('HR', ascending=False)
    for var, row in summary.iterrows():
        sig = "***" if row['p_value'] < 0.001 else ("**" if row['p_value'] < 0.01
              else ("*" if row['p_value'] < 0.05 else "n.s."))
        print(f"  {var:<28} HR={row['HR']:.3f}  "
              f"[{row['HR_lower']:.3f}–{row['HR_upper']:.3f}]  "
              f"p={row['p_value']:.4f}  {sig}")

    # Figure: Forest plot
    fig, ax = plt.subplots(figsize=(11, 7))
    fig.patch.set_facecolor('#0a0e1a')
    ax.set_facecolor('#111828')

    summary_sorted = summary.sort_values('HR')
    y_pos = range(len(summary_sorted))
    colors_bar = ['#ff6b6b' if hr > 1 else '#00d4aa' for hr in summary_sorted['HR']]

    ax.barh(list(y_pos), summary_sorted['HR'] - 1, left=1,
            color=colors_bar, alpha=0.7, height=0.6)
    ax.errorbar(summary_sorted['HR'], list(y_pos),
                xerr=[summary_sorted['HR'] - summary_sorted['HR_lower'],
                      summary_sorted['HR_upper'] - summary_sorted['HR']],
                fmt='none', color='#e8edf5', capsize=4, linewidth=1.5)
    ax.scatter(summary_sorted['HR'], list(y_pos), color='#e8edf5', zorder=5, s=40)
    ax.axvline(x=1, color='#6b7a99', linestyle='--', linewidth=1.5)

    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(summary_sorted.index, fontsize=9)
    ax.set_xlabel('Hazard Ratio (HR)')
    ax.set_title(f'Cox PH — Forest Plot of Hazard Ratios\nC-index = {cph.concordance_index_:.3f}')
    ax.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    fig.savefig(OUT / '03_cox_forest_plot.png', dpi=150,
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print("\n  📊  Saved → outputs/03_cox_forest_plot.png")
    return cph


# ═════════════════════════════════════════════════════════════
#  4. POISSON REGRESSION — 30-day Readmission
# ═════════════════════════════════════════════════════════════
def poisson_regression(df):
    print(f"\n{DIVIDER}")
    print("  STEP 4 — POISSON REGRESSION (30-day Readmission)")
    print(DIVIDER)

    pois_df = df.copy()
    pois_df['sex_male']  = (pois_df['sex'] == 'Male').astype(int)
    pois_df['dx_chf']    = (pois_df['primary_dx'] == 'CHF').astype(int)
    pois_df['dx_copd']   = (pois_df['primary_dx'] == 'COPD').astype(int)

    X_cols = ['age_at_admission', 'sex_male', 'cci_score',
              'hospital_quality', 'dx_chf', 'dx_copd',
              'renal_failure', 'prior_admits_12mo', 'rural_flag']

    X = pois_df[X_cols].dropna()
    y = pois_df.loc[X.index, 'readmit_30d']
    X_const = sm.add_constant(X)

    model = sm.GLM(y, X_const, family=sm.families.Poisson())
    result = model.fit()

    print(f"\n  Model AIC:  {result.aic:.2f}")
    print(f"  Deviance:   {result.deviance:.2f}  (df={result.df_resid})")
    print(f"  Pearson χ²: {result.pearson_chi2:.2f}")
    print(f"\n  ── Incidence Rate Ratios (IRR) ─────────────────────────")

    irr    = np.exp(result.params)
    ci     = np.exp(result.conf_int())
    pvals  = result.pvalues

    for var in X_cols:
        if var in irr.index:
            sig = ("***" if pvals[var] < 0.001 else
                   ("**" if pvals[var] < 0.01 else
                    ("*" if pvals[var] < 0.05 else "n.s.")))
            print(f"  {var:<28} IRR={irr[var]:.3f}  "
                  f"[{ci.loc[var,0]:.3f}–{ci.loc[var,1]:.3f}]  "
                  f"p={pvals[var]:.4f}  {sig}")

    # Figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Poisson Regression — 30-Day Readmission', fontsize=13, color='#e8edf5')
    fig.patch.set_facecolor('#0a0e1a')

    rate_by_dx = df.groupby('primary_dx')['readmit_30d'].mean() * 100
    axes[0].bar(rate_by_dx.index, rate_by_dx.values,
                color=[COLORS[c] for c in rate_by_dx.index])
    axes[0].set_title('Readmission Rate by Diagnosis')
    axes[0].set_ylabel('30-day Readmission %')
    axes[0].grid(True, alpha=0.3)

    rate_by_qual = df.groupby('hospital_quality')['readmit_30d'].mean() * 100
    axes[1].bar(rate_by_qual.index.map({1:'Low',2:'Mid',3:'High'}),
                rate_by_qual.values, color=['#ff6b6b','#ffd166','#00d4aa'])
    axes[1].set_title('Readmission Rate by Hospital Quality')
    axes[1].set_ylabel('30-day Readmission %')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT / '04_poisson_readmission.png', dpi=150,
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print("\n  📊  Saved → outputs/04_poisson_readmission.png")


# ═════════════════════════════════════════════════════════════
#  5. PRINCIPAL COMPONENT ANALYSIS
# ═════════════════════════════════════════════════════════════
def pca_analysis(df):
    print(f"\n{DIVIDER}")
    print("  STEP 5 — PRINCIPAL COMPONENT ANALYSIS (Comorbidities)")
    print(DIVIDER)

    features = ['renal_failure', 'hypertension', 'atrial_fibrillation',
                'diabetes', 'peripheral_neuropathy', 'pulmonary_htn',
                'depression', 'obesity', 'cci_score',
                'age_at_admission', 'prior_admits_12mo']

    X = df[features].dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA()
    pca.fit(X_scaled)
    evr = pca.explained_variance_ratio_

    n_components = np.argmax(np.cumsum(evr) >= 0.80) + 1
    print(f"\n  Components to explain ≥80% variance:  {n_components}")
    print(f"  Variance explained per component:")
    for i, v in enumerate(evr[:6]):
        cum = np.cumsum(evr)[i]
        print(f"    PC{i+1}:  {v*100:.1f}%  (cumulative: {cum*100:.1f}%)")

    pca_final = PCA(n_components=2)
    X_pca = pca_final.fit_transform(X_scaled)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Principal Component Analysis — Comorbidity Structure',
                 fontsize=13, color='#e8edf5')
    fig.patch.set_facecolor('#0a0e1a')

    # Scree plot
    axes[0].plot(range(1, len(evr)+1), np.cumsum(evr)*100,
                 'o-', color='#00d4aa', linewidth=2, markersize=6)
    axes[0].axhline(y=80, color='#ffd166', linestyle='--', linewidth=1.5, label='80% threshold')
    axes[0].set_xlabel('Number of Components')
    axes[0].set_ylabel('Cumulative Variance Explained (%)')
    axes[0].set_title('Scree Plot — Cumulative Variance')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Biplot (PC1 vs PC2)
    for dx in ['CHF', 'COPD', 'T2DM']:
        mask = (df['primary_dx'] == dx).values[:len(X_pca)]
        axes[1].scatter(X_pca[mask, 0], X_pca[mask, 1],
                        alpha=0.35, s=15, color=COLORS[dx], label=dx)

    axes[1].set_xlabel(f"PC1 ({evr[0]*100:.1f}% variance)")
    axes[1].set_ylabel(f"PC2 ({evr[1]*100:.1f}% variance)")
    axes[1].set_title('PCA Biplot — Cohort Separation')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(0, color='#2e4060', linewidth=0.8)
    axes[1].axvline(0, color='#2e4060', linewidth=0.8)

    plt.tight_layout()
    fig.savefig(OUT / '05_pca_analysis.png', dpi=150,
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print("  📊  Saved → outputs/05_pca_analysis.png")

    # Loadings
    loadings = pd.DataFrame(pca_final.components_.T,
                            index=features, columns=['PC1','PC2'])
    print("\n  ── PCA Loadings (PC1 & PC2) ─────────────────────────")
    print(loadings.round(3).to_string())


# ═════════════════════════════════════════════════════════════
#  6. MULTIPLE COMPARISON CORRECTION
# ═════════════════════════════════════════════════════════════
def multiple_comparisons(df):
    print(f"\n{DIVIDER}")
    print("  STEP 6 — MULTIPLE COMPARISON CORRECTION")
    print(DIVIDER)

    comorbidities = ['renal_failure', 'hypertension', 'atrial_fibrillation',
                     'diabetes', 'peripheral_neuropathy', 'pulmonary_htn',
                     'depression', 'obesity']

    raw_pvals, labels = [], []
    for col in comorbidities:
        group_a = df[df['event_occurred']==1][col]
        group_b = df[df['event_occurred']==0][col]
        _, p = stats.mannwhitneyu(group_a, group_b, alternative='two-sided')
        raw_pvals.append(p)
        labels.append(col)

    raw_pvals = np.array(raw_pvals)
    _, bonf_p,  _, _ = multipletests(raw_pvals, method='bonferroni')
    _, bh_p,    _, _ = multipletests(raw_pvals, method='fdr_bh')

    print(f"\n  {'Feature':<26} {'Raw p':>10} {'Bonferroni':>12} {'BH-FDR':>10}  {'Sig?':>6}")
    print("  " + "-" * 68)
    for i, lbl in enumerate(labels):
        sig = "✓" if bonf_p[i] < 0.05 else "✗"
        print(f"  {lbl:<26} {raw_pvals[i]:>10.4f} {bonf_p[i]:>12.4f} "
              f"{bh_p[i]:>10.4f}  {sig:>6}")

    # Figure
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor('#0a0e1a')
    ax.set_facecolor('#111828')
    x = np.arange(len(labels))
    w = 0.28
    ax.bar(x - w, raw_pvals, w, label='Raw p-value',      color='#6b7a99', alpha=0.8)
    ax.bar(x,     bonf_p,    w, label='Bonferroni',        color='#ff6b6b', alpha=0.8)
    ax.bar(x + w, bh_p,      w, label='Benjamini-Hochberg',color='#00d4aa', alpha=0.8)
    ax.axhline(0.05, color='#ffd166', linestyle='--', linewidth=1.5, label='α=0.05')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('p-value')
    ax.set_title('Multiple Comparison Correction — Comorbidity Association with Mortality')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    fig.savefig(OUT / '06_multiple_comparisons.png', dpi=150,
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print("\n  📊  Saved → outputs/06_multiple_comparisons.png")


# ═════════════════════════════════════════════════════════════
#  MASTER DASHBOARD FIGURE
# ═════════════════════════════════════════════════════════════
def create_dashboard(df):
    print(f"\n{DIVIDER}")
    print("  CREATING MASTER DASHBOARD FIGURE")
    print(DIVIDER)

    fig = plt.figure(figsize=(18, 10))
    fig.patch.set_facecolor('#0a0e1a')
    fig.suptitle('MortalityMap — Chronic Disease Survival Analysis Dashboard\n'
                 'World Health Informatics Fair 2025',
                 fontsize=15, color='#e8edf5', y=1.01)

    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.35)

    # ── KM curves ─────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    kmf = KaplanMeierFitter()
    for dx in ['CHF', 'COPD', 'T2DM']:
        mask = df['primary_dx'] == dx
        kmf.fit(df.loc[mask,'survival_days'], df.loc[mask,'event_occurred'],
                label=dx)
        kmf.plot_survival_function(ax=ax1, ci_show=False,
                                   color=COLORS[dx], linewidth=2.5)
    ax1.set_title('Kaplan-Meier Survival Curves')
    ax1.set_xlabel('Follow-up (Days)')
    ax1.set_ylabel('Survival Probability')
    ax1.grid(True, alpha=0.3)

    # ── Mortality bars ────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    mort = df.groupby('primary_dx')['event_occurred'].mean() * 100
    ax2.bar(mort.index, mort.values,
            color=[COLORS[c] for c in mort.index])
    ax2.set_title('Mortality Rate %')
    ax2.set_ylabel('%')
    ax2.grid(True, alpha=0.3)

    # ── Hospital quality ──────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 3])
    qual_mort = df.groupby('hospital_quality')['event_occurred'].mean() * 100
    ax3.bar(['Low','Mid','High'], qual_mort.values,
            color=['#ff6b6b','#ffd166','#00d4aa'])
    ax3.set_title('Mortality by Hospital Tier')
    ax3.set_ylabel('%')
    ax3.grid(True, alpha=0.3)

    # ── CCI Distribution ──────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    for dx in ['CHF','COPD','T2DM']:
        ax4.hist(df[df['primary_dx']==dx]['cci_score'],
                 alpha=0.55, bins=20, label=dx, color=COLORS[dx])
    ax4.set_title('CCI Score Distribution')
    ax4.set_xlabel('CCI Score')
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)

    # ── Age by cohort ─────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    data_age = [df[df['primary_dx']==dx]['age_at_admission'].values
                for dx in ['CHF','COPD','T2DM']]
    bp = ax5.boxplot(data_age, labels=['CHF','COPD','T2DM'], patch_artist=True)
    for patch, color in zip(bp['boxes'], [COLORS['CHF'], COLORS['COPD'], COLORS['T2DM']]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax5.set_title('Age Distribution')
    ax5.set_ylabel('Age (years)')
    ax5.grid(True, alpha=0.3)

    # ── Readmission rates ─────────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    readm = df.groupby('primary_dx')['readmit_30d'].mean() * 100
    ax6.bar(readm.index, readm.values,
            color=[COLORS[c] for c in readm.index])
    ax6.set_title('30-day Readmission %')
    ax6.set_ylabel('%')
    ax6.grid(True, alpha=0.3)

    # ── Key stats table ───────────────────────────────────────
    ax7 = fig.add_subplot(gs[1, 3])
    ax7.axis('off')
    key_stats = [
        ['Metric', 'Value'],
        ['Total patients', f"{len(df):,}"],
        ['Total events', f"{df['event_occurred'].sum():,}"],
        ['Overall mortality', f"{df['event_occurred'].mean()*100:.1f}%"],
        ['Median survival', f"{df['survival_days'].median():.0f} days"],
        ['30-day readmit', f"{df['readmit_30d'].mean()*100:.1f}%"],
        ['Hospitals (tiers)', '3 quality tiers'],
    ]
    tbl = ax7.table(cellText=key_stats[1:], colLabels=key_stats[0],
                    loc='center', cellLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.6)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_facecolor('#0a1628' if r % 2 == 0 else '#111828')
        cell.set_edgecolor('#1e2d45')
        cell.set_text_props(color='#e8edf5')
    ax7.set_title('Summary Statistics', pad=10)

    fig.savefig(OUT / '00_master_dashboard.png', dpi=150,
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print("  📊  Saved → outputs/00_master_dashboard.png")


# ═════════════════════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print(f"\n{'#'*65}")
    print("  MORTALITYMAP — STATISTICAL ANALYSIS PIPELINE")
    print("  World Health Informatics Fair 2025")
    print(f"{'#'*65}")

    df = load_data()
    descriptive_statistics(df)
    kaplan_meier(df)
    cox_regression(df)
    poisson_regression(df)
    pca_analysis(df)
    multiple_comparisons(df)
    create_dashboard(df)

    print(f"\n{'#'*65}")
    print("  ✅  ALL ANALYSIS COMPLETE")
    print(f"  📁  All figures saved in:  outputs/")
    print(f"{'#'*65}\n")
    print("  Files generated:")
    for f in sorted(OUT.glob('*.png')):
        print(f"    → {f.name}")
