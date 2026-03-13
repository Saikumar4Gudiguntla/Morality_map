"""
generate_data.py
================
Generates a realistic synthetic Medicare-style chronic disease dataset.
This mimics the structure of CMS Medicare claims data.
Run this FIRST before any analysis.

Usage:
    python src/generate_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

N = 5000  # patients — large enough to show real statistical patterns

def generate_dataset(n=N):
    print(f"[1/5] Generating {n} patient records...")

    # ── Demographics ──────────────────────────────────────────
    age = np.random.normal(72, 10, n).clip(50, 99).astype(int)
    sex = np.random.choice(['Male', 'Female'], n, p=[0.47, 0.53])
    race = np.random.choice(
        ['White', 'Black', 'Hispanic', 'Asian', 'Other'],
        n, p=[0.68, 0.14, 0.10, 0.05, 0.03]
    )
    rural_flag = np.random.choice([0, 1], n, p=[0.75, 0.25])

    # ── Primary Diagnosis (3 cohorts) ────────────────────────
    primary_dx = np.random.choice(
        ['CHF', 'COPD', 'T2DM'],
        n, p=[0.35, 0.28, 0.37]
    )

    # ── Comorbidities (driven by primary dx) ─────────────────
    renal_failure   = np.where(primary_dx == 'CHF',
                               np.random.binomial(1, 0.42, n),
                               np.random.binomial(1, 0.18, n))
    hypertension    = np.random.binomial(1, 0.78, n)
    atrial_fib      = np.where(primary_dx == 'CHF',
                                np.random.binomial(1, 0.45, n),
                                np.random.binomial(1, 0.15, n))
    diabetes        = np.where(primary_dx == 'T2DM', 1,
                                np.random.binomial(1, 0.30, n))
    peripheral_neuro = np.where(primary_dx == 'T2DM',
                                 np.random.binomial(1, 0.38, n),
                                 np.random.binomial(1, 0.08, n))
    pulm_htn        = np.where(primary_dx == 'COPD',
                                np.random.binomial(1, 0.35, n),
                                np.random.binomial(1, 0.06, n))
    depression      = np.random.binomial(1, 0.22, n)
    obesity         = np.random.binomial(1, 0.38, n)

    # ── Charlson Comorbidity Index ────────────────────────────
    cci = (renal_failure * 2 + atrial_fib * 1 + diabetes * 1 +
           hypertension * 1 + peripheral_neuro * 1 + pulm_htn * 2 +
           depression * 1 + obesity * 1 +
           np.random.poisson(0.8, n))

    # ── Hospital Quality (1=Low, 2=Mid, 3=High) ───────────────
    hospital_quality = np.random.choice([1, 2, 3], n, p=[0.25, 0.45, 0.30])

    # ── Prior admissions (last 12 months) ─────────────────────
    prior_admits = np.random.poisson(1.4, n)

    print("[2/5] Computing mortality risk and survival times...")

    # ── Mortality Risk (logistic model) ──────────────────────
    log_odds = (
        -3.2
        + 0.04 * (age - 65)
        + (primary_dx == 'CHF').astype(float) * 0.9
        + (primary_dx == 'COPD').astype(float) * 0.55
        + renal_failure * 1.1
        + pulm_htn * 0.85
        + atrial_fib * 0.4
        + peripheral_neuro * 0.5
        + cci * 0.12
        + rural_flag * 0.15
        + prior_admits * 0.18
        - hospital_quality * 0.28  # high quality = protective
        + (sex == 'Male').astype(float) * 0.12
        + np.random.normal(0, 0.3, n)
    )
    mortality_prob = 1 / (1 + np.exp(-log_odds))

    # ── Survival time simulation ──────────────────────────────
    # Weibull-distributed survival times
    scale = 365 * np.exp(-log_odds * 0.6)
    scale = np.clip(scale, 30, 3650)
    survival_days = np.random.weibull(1.4, n) * scale
    survival_days = survival_days.clip(1, 1825).astype(int)  # max 5 years

    # Censoring: 35% of patients censored (still alive at study end)
    event_occurred = np.random.binomial(1, mortality_prob * 0.85, n)

    # ── 30-day Readmission ────────────────────────────────────
    readmit_log_odds = (
        -1.8
        + (primary_dx == 'CHF').astype(float) * 0.7
        + cci * 0.08
        + prior_admits * 0.25
        - hospital_quality * 0.20
        + np.random.normal(0, 0.25, n)
    )
    readmit_30d = np.random.binomial(1, 1/(1+np.exp(-readmit_log_odds)), n)

    # ── Admission Date ────────────────────────────────────────
    base_date = pd.Timestamp('2015-01-01')
    admit_offset = np.random.randint(0, 365 * 8, n)
    admit_date = [base_date + pd.Timedelta(days=int(d)) for d in admit_offset]

    print("[3/5] Assembling DataFrame...")

    df = pd.DataFrame({
        'patient_id':         [f'P{str(i).zfill(6)}' for i in range(n)],
        'admit_date':         admit_date,
        'age_at_admission':   age,
        'sex':                sex,
        'race':               race,
        'rural_flag':         rural_flag,
        'primary_dx':         primary_dx,
        'renal_failure':      renal_failure,
        'hypertension':       hypertension,
        'atrial_fibrillation': atrial_fib,
        'diabetes':           diabetes,
        'peripheral_neuropathy': peripheral_neuro,
        'pulmonary_htn':      pulm_htn,
        'depression':         depression,
        'obesity':            obesity,
        'cci_score':          cci,
        'hospital_quality':   hospital_quality,
        'prior_admits_12mo':  prior_admits,
        'survival_days':      survival_days,
        'event_occurred':     event_occurred,
        'readmit_30d':        readmit_30d,
    })

    print("[4/5] Validating data integrity...")
    assert df['age_at_admission'].between(50, 99).all(), "Age out of range"
    assert df['survival_days'].gt(0).all(), "Non-positive survival times"
    assert df['cci_score'].ge(0).all(), "Negative CCI score"
    assert df['patient_id'].nunique() == n, "Duplicate patient IDs"
    print(f"        ✓ {n} records | {df['event_occurred'].sum()} events ({df['event_occurred'].mean()*100:.1f}% mortality)")
    print(f"        ✓ {df['readmit_30d'].sum()} readmissions ({df['readmit_30d'].mean()*100:.1f}% rate)")

    print("[5/5] Saving to data/medicare_synthetic.csv ...")
    out_path = Path(__file__).parent.parent / 'data' / 'medicare_synthetic.csv'
    out_path.parent.mkdir(exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"        ✓ Saved → {out_path}")
    return df


if __name__ == '__main__':
    df = generate_dataset()
    print("\n── Sample Records ──────────────────────────────────────")
    print(df.head(3).to_string())
    print(f"\n── Shape: {df.shape} ──────────────────────────────────")
    print("\n✅  Data generation complete. Now run: python src/analysis.py")
