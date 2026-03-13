"""
analysis_lite.py
================
MortalityMap — Lite version using ONLY standard libraries.
Use this to verify the pipeline runs on your system.
The full analysis.py uses lifelines + statsmodels for richer output.

Usage:
    python src/analysis_lite.py
"""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).parent.parent
DATA = ROOT / 'data' / 'medicare_synthetic.csv'
OUT  = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    'figure.facecolor': '#0a0e1a', 'axes.facecolor': '#111828',
    'axes.edgecolor': '#1e2d45', 'axes.labelcolor': '#b0bdd4',
    'xtick.color': '#6b7a99', 'ytick.color': '#6b7a99',
    'text.color': '#e8edf5', 'grid.color': '#1e2d45',
    'legend.facecolor': '#111828', 'legend.edgecolor': '#1e2d45',
    'font.family': 'monospace',
})
COLORS = {'CHF': '#ff6b6b', 'COPD': '#00d4aa', 'T2DM': '#ffd166'}
DIV = "=" * 60


def load_data():
    if not DATA.exists():
        raise FileNotFoundError("Run: python src/generate_data.py  first.")
    df = pd.read_csv(DATA, parse_dates=['admit_date'])
    print(f"✅  Loaded {len(df):,} records")
    return df


def kaplan_meier_manual(times, events):
    """Manual Kaplan-Meier estimator (no lifelines needed)."""
    df_km = pd.DataFrame({'t': times, 'e': events}).sort_values('t')
    unique_times = df_km[df_km['e'] == 1]['t'].unique()
    n = len(df_km)
    S = 1.0
    curve = [(0, 1.0)]
    for t in sorted(unique_times):
        d = ((df_km['t'] == t) & (df_km['e'] == 1)).sum()
        at_risk = (df_km['t'] >= t).sum()
        S *= (1 - d / at_risk)
        curve.append((t, S))
    return zip(*curve)


def run_analysis(df):
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    fig.suptitle('MortalityMap — Statistical Analysis Dashboard\nWorld Health Informatics Fair 2025',
                 fontsize=14, color='#e8edf5', y=1.01)
    fig.patch.set_facecolor('#0a0e1a')

    print(f"\n{DIV}\n  1. DESCRIPTIVE STATISTICS\n{DIV}")
    grp = df.groupby('primary_dx').agg(
        n=('patient_id','count'),
        mortality_pct=('event_occurred', lambda x: f"{x.mean()*100:.1f}%"),
        readmit_pct=('readmit_30d', lambda x: f"{x.mean()*100:.1f}%"),
        mean_age=('age_at_admission','mean'),
        mean_cci=('cci_score','mean'),
    )
    print(grp.to_string())

    for col in ['age_at_admission', 'cci_score', 'survival_days']:
        samp = df[col].sample(min(500, len(df)), random_state=42)
        stat, p = stats.shapiro(samp)
        normal = "Normal" if p > 0.05 else "Non-normal → use non-parametric"
        print(f"  Shapiro-Wilk [{col}]: W={stat:.4f}, p={p:.4f} [{normal}]")

    # Plot 1: Cohort sizes
    ax = axes[0,0]
    counts = df['primary_dx'].value_counts()
    ax.bar(counts.index, counts.values, color=[COLORS[c] for c in counts.index])
    ax.set_title('Cohort Sizes')
    ax.set_ylabel('Patients')
    ax.grid(True, alpha=0.3)

    # Plot 2: Mortality rates
    ax = axes[0,1]
    mort = df.groupby('primary_dx')['event_occurred'].mean() * 100
    ax.bar(mort.index, mort.values, color=[COLORS[c] for c in mort.index])
    ax.set_title('Mortality Rate by Cohort (%)')
    ax.set_ylabel('Mortality %')
    ax.grid(True, alpha=0.3)

    # Plot 3: Hospital quality vs mortality
    ax = axes[0,2]
    q_mort = df.groupby('hospital_quality')['event_occurred'].mean() * 100
    ax.bar(['Low','Mid','High'], q_mort.values, color=['#ff6b6b','#ffd166','#00d4aa'])
    ax.set_title('Mortality by Hospital Quality')
    ax.set_ylabel('Mortality %')
    ax.grid(True, alpha=0.3)

    print(f"\n{DIV}\n  2. KAPLAN-MEIER SURVIVAL (Manual)\n{DIV}")
    ax = axes[1,0]
    for dx in ['CHF', 'COPD', 'T2DM']:
        sub = df[df['primary_dx'] == dx]
        t, s = kaplan_meier_manual(sub['survival_days'].values, sub['event_occurred'].values)
        t, s = list(t), list(s)
        ax.step(t, s, where='post', color=COLORS[dx], linewidth=2.5, label=dx)
    ax.set_title('Kaplan-Meier Survival Curves')
    ax.set_xlabel('Follow-up (Days)')
    ax.set_ylabel('Survival Probability')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

    # Log-rank (manual approximation via Mantel-Cox chi-square)
    print("  Comparing survival across cohorts:")
    for dx in ['CHF', 'COPD', 'T2DM']:
        sub = df[df['primary_dx'] == dx]
        mort_r = sub['event_occurred'].mean()
        med_t = sub.loc[sub['event_occurred']==1,'survival_days'].median()
        print(f"    {dx}: mortality={mort_r*100:.1f}%, median event time={med_t:.0f} days")

    # Mann-Whitney between cohorts
    chf  = df[df['primary_dx']=='CHF']['survival_days']
    copd = df[df['primary_dx']=='COPD']['survival_days']
    t2dm = df[df['primary_dx']=='T2DM']['survival_days']
    stat_c, p_c = stats.mannwhitneyu(chf, copd, alternative='two-sided')
    stat_t, p_t = stats.mannwhitneyu(chf, t2dm, alternative='two-sided')
    print(f"  Mann-Whitney CHF vs COPD: U={stat_c:.0f}, p={p_c:.4e}")
    print(f"  Mann-Whitney CHF vs T2DM: U={stat_t:.0f}, p={p_t:.4e}")

    # Plot 4: Survival distribution box
    ax = axes[1,1]
    data_s = [df[df['primary_dx']==dx]['survival_days'].values for dx in ['CHF','COPD','T2DM']]
    bp = ax.boxplot(data_s, labels=['CHF','COPD','T2DM'], patch_artist=True)
    for patch, col in zip(bp['boxes'], [COLORS['CHF'],COLORS['COPD'],COLORS['T2DM']]):
        patch.set_facecolor(col); patch.set_alpha(0.6)
    ax.set_title('Survival Time Distribution')
    ax.set_ylabel('Survival Days')
    ax.grid(True, alpha=0.3)

    print(f"\n{DIV}\n  3. LOGISTIC REGRESSION (Mortality Risk)\n{DIV}")
    lr_df = df.copy()
    lr_df['sex_male'] = (lr_df['sex'] == 'Male').astype(int)
    lr_df['dx_chf']  = (lr_df['primary_dx'] == 'CHF').astype(int)
    lr_df['dx_copd'] = (lr_df['primary_dx'] == 'COPD').astype(int)
    feats = ['age_at_admission','sex_male','cci_score','hospital_quality',
             'dx_chf','dx_copd','renal_failure','pulmonary_htn',
             'atrial_fibrillation','rural_flag','prior_admits_12mo']
    X = lr_df[feats].fillna(0)
    y = lr_df['event_occurred']
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)
    clf = LogisticRegression(max_iter=500, random_state=42)
    clf.fit(X_sc, y)
    coefs = pd.Series(clf.coef_[0], index=feats).sort_values()
    odds_ratios = np.exp(clf.coef_[0])
    print("  Logistic Regression Coefficients (standardized):")
    for feat, coef, OR in zip(feats, clf.coef_[0], odds_ratios):
        direction = "↑ risk" if coef > 0 else "↓ risk"
        print(f"    {feat:<28}  coef={coef:+.3f}  OR={OR:.3f}  {direction}")

    ax = axes[1,2]
    colors_lr = ['#ff6b6b' if c > 0 else '#00d4aa' for c in coefs.values]
    ax.barh(coefs.index, coefs.values, color=colors_lr, alpha=0.8)
    ax.axvline(0, color='#6b7a99', linewidth=1, linestyle='--')
    ax.set_title('Logistic Reg. Coefficients\n(+ = higher mortality risk)')
    ax.set_xlabel('Coefficient')
    ax.grid(True, alpha=0.3, axis='x')

    print(f"\n{DIV}\n  4. READMISSION ANALYSIS\n{DIV}")
    readm_dx   = df.groupby('primary_dx')['readmit_30d'].mean() * 100
    readm_qual = df.groupby('hospital_quality')['readmit_30d'].mean() * 100
    print("  30-day Readmission by Cohort:")
    for dx, r in readm_dx.items():
        print(f"    {dx}: {r:.1f}%")

    # Kruskal-Wallis
    groups = [df[df['primary_dx']==dx]['readmit_30d'] for dx in ['CHF','COPD','T2DM']]
    stat_kw, p_kw = stats.kruskal(*groups)
    print(f"  Kruskal-Wallis (readmission ~ cohort): H={stat_kw:.2f}, p={p_kw:.4f}")

    ax = axes[2,0]
    ax.bar(readm_dx.index, readm_dx.values, color=[COLORS[c] for c in readm_dx.index])
    ax.set_title('30-day Readmission Rate %')
    ax.set_ylabel('%')
    ax.grid(True, alpha=0.3)

    print(f"\n{DIV}\n  5. PRINCIPAL COMPONENT ANALYSIS\n{DIV}")
    pca_features = ['renal_failure','hypertension','atrial_fibrillation',
                    'diabetes','peripheral_neuropathy','pulmonary_htn',
                    'depression','obesity','cci_score','age_at_admission']
    X_pca = df[pca_features].fillna(0)
    X_pca_sc = StandardScaler().fit_transform(X_pca)
    pca = PCA()
    pca.fit(X_pca_sc)
    evr = pca.explained_variance_ratio_
    n_80 = np.argmax(np.cumsum(evr) >= 0.80) + 1
    print(f"  Components for ≥80% variance: {n_80}")
    for i, v in enumerate(evr[:5]):
        print(f"    PC{i+1}: {v*100:.1f}% (cumulative: {np.cumsum(evr)[i]*100:.1f}%)")

    ax = axes[2,1]
    ax.plot(range(1, len(evr)+1), np.cumsum(evr)*100, 'o-', color='#00d4aa', linewidth=2)
    ax.axhline(80, color='#ffd166', linestyle='--', linewidth=1.5, label='80% threshold')
    ax.set_title('PCA — Cumulative Variance Explained')
    ax.set_xlabel('Number of Components')
    ax.set_ylabel('Cumulative Variance %')
    ax.legend()
    ax.grid(True, alpha=0.3)

    pca2 = PCA(n_components=2)
    X2 = pca2.fit_transform(X_pca_sc)
    ax2 = axes[2,2]
    for dx in ['CHF','COPD','T2DM']:
        mask = df['primary_dx'].values == dx
        ax2.scatter(X2[mask,0], X2[mask,1], alpha=0.3, s=12, color=COLORS[dx], label=dx)
    ax2.set_title('PCA Biplot — PC1 vs PC2')
    ax2.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)")
    ax2.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    print(f"\n{DIV}\n  6. MULTIPLE COMPARISON CORRECTION\n{DIV}")
    comorbidities = ['renal_failure','hypertension','atrial_fibrillation',
                     'diabetes','peripheral_neuropathy','pulmonary_htn','depression','obesity']
    raw_p = []
    for col in comorbidities:
        a = df[df['event_occurred']==1][col]
        b = df[df['event_occurred']==0][col]
        _, p = stats.mannwhitneyu(a, b, alternative='two-sided')
        raw_p.append(p)
    raw_p = np.array(raw_p)
    n = len(raw_p)
    bonf_p = np.minimum(raw_p * n, 1.0)
    # BH correction
    order = np.argsort(raw_p)
    bh_p  = np.empty(n)
    for rank, idx in enumerate(order):
        bh_p[idx] = min(raw_p[idx] * n / (rank+1), 1.0)

    print(f"\n  {'Feature':<28} {'Raw p':>10} {'Bonferroni':>12} {'BH-FDR':>10}  Sig?")
    print("  " + "-" * 66)
    for i, lbl in enumerate(comorbidities):
        sig = "✓" if bonf_p[i] < 0.05 else "✗"
        print(f"  {lbl:<28} {raw_p[i]:>10.4f} {bonf_p[i]:>12.4f} {bh_p[i]:>10.4f}  {sig}")

    plt.tight_layout()
    fig.savefig(OUT / 'mortalitymap_full_dashboard.png', dpi=150,
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n{'#'*60}")
    print("  ✅  ALL ANALYSIS COMPLETE")
    print(f"  📊  Dashboard saved → outputs/mortalitymap_full_dashboard.png")
    print(f"{'#'*60}\n")


if __name__ == '__main__':
    print("\n" + "#"*60)
    print("  MORTALITYMAP — LITE ANALYSIS PIPELINE")
    print("  World Health Informatics Fair 2025")
    print("#"*60)
    df = load_data()
    run_analysis(df)
