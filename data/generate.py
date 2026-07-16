"""Synthetic maternity record generator.

Produces the demo "ground truth" that, in production, is replaced by 7+ years
of TRBC historical MySQL data plus NHS FHIR datasets (see pipeline/datasource.py
for the swappable DataSource interface this feeds into).

Every marginal distribution and the birth_outcome base rates are calibrated
to published UK maternity statistics (NHS England Digital Maternity Services
Monthly Statistics, ONS births/Census data, NICE NG133) rather than invented
— see RATIONALE.md for the source figure and value used for every parameter,
including where a figure is a genuine approximation rather than a direct
citation. The *relationships* between risk factors and outcome (prior
C-section, BMI+GDM, hypertension+high BP, parity) remain clinically-informed
plausibility heuristics for a demo, NOT fitted epidemiological effect sizes
— see RATIONALE.md for that disclaimer, which still applies to the logit
coefficients even though the base rates themselves are now real.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import skewnorm

ETHNICITY_CATEGORIES = ["White British", "South Asian", "Black", "Mixed", "Other"]
# Anchored to ONS births-by-ethnicity data (White British ~53% of England &
# Wales births, 2024) with the remainder apportioned from 2021 Census
# relative population shares, scaled up to match that 47% non-White-British
# total. See RATIONALE.md for the full derivation and citations.
ETHNICITY_PROPORTIONS = [0.53, 0.17, 0.07, 0.05, 0.18]

BIRTH_OUTCOMES = [
    "spontaneous_vaginal",
    "assisted_vaginal",
    "elective_csection",
    "emergency_csection",
]


def _generate_covariates(n: int, rng: np.random.Generator) -> pd.DataFrame:
    # maternal_age: right-skewed, mean ~30.9 (ONS 2023: average maternal age
    # 30.9 years), clipped to 16-45. See RATIONALE.md.
    maternal_age = np.clip(
        skewnorm.rvs(a=4, loc=26.3, scale=6, size=n, random_state=rng), 16, 45
    )
    maternal_age = np.round(maternal_age).astype(int)

    # bmi: mean ~26.5 at booking, ~24% obese (BMI>=30) — matches a regional
    # NHS booking-BMI audit. See RATIONALE.md.
    bmi = np.clip(rng.normal(loc=26.5, scale=5, size=n), 16, 45)

    # parity: ~40-45% nulliparous (first birth), approximated via Poisson,
    # consistent with England's total fertility rate (~1.4-1.5). See RATIONALE.md.
    parity = np.clip(rng.poisson(lam=0.87, size=n), 0, 6)

    # gestational_age_weeks: mean 39, ~7-9% preterm (<37wk) — between the
    # England average (7.9%) and the North West's regional rate (8.5%,
    # TRBC's own region). See RATIONALE.md.
    gestational_age_weeks = np.clip(
        np.round(rng.normal(loc=39, scale=1.7, size=n)), 32, 42
    ).astype(int)

    systolic_bp = np.clip(
        np.round(rng.normal(loc=118, scale=12, size=n)), 90, 170
    ).astype(int)
    diastolic_bp = np.clip(
        np.round(systolic_bp * 0.55 + rng.normal(0, 6, size=n)), 55, 110
    ).astype(int)

    prior_csection_p = np.clip(0.05 + 0.05 * parity, 0, 0.6)
    prior_csection = rng.random(n) < prior_csection_p

    # gestational_diabetes: baseline calibrated so the population average
    # (given the bmi/age distributions above) lands ~5-6%. See RATIONALE.md
    # for the cited range (4-5% conservative estimates up to 10-20% under
    # broader/universal screening) and why 5-6% was chosen.
    gdm_p = np.clip(0.032 + 0.008 * (bmi - 25) + 0.004 * (maternal_age - 29), 0.01, 0.5)
    gestational_diabetes = rng.random(n) < gdm_p

    # hypertension: baseline calibrated so the population average lands
    # ~8-10%, per NICE NG133's cited prevalence for hypertensive disorders
    # of pregnancy overall. See RATIONALE.md.
    htn_p = np.clip(0.075 + 0.01 * (bmi - 25) + 0.003 * (systolic_bp - 118), 0.01, 0.6)
    hypertension = rng.random(n) < htn_p

    ethnicity = rng.choice(ETHNICITY_CATEGORIES, size=n, p=ETHNICITY_PROPORTIONS)

    deprivation_decile = rng.integers(1, 11, size=n)

    booking_delay_weeks = np.clip(rng.exponential(scale=3.0, size=n), 0, 20)

    return pd.DataFrame(
        {
            "maternal_age": maternal_age,
            "bmi": bmi,
            "parity": parity,
            "gestational_age_weeks": gestational_age_weeks,
            "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp,
            "prior_csection": prior_csection,
            "gestational_diabetes": gestational_diabetes,
            "hypertension": hypertension,
            "ethnicity": ethnicity,
            "deprivation_decile": deprivation_decile,
            "booking_delay_weeks": booking_delay_weeks,
        }
    )


def _sample_birth_outcome(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Multinomial-logit outcome sampler.

    Baseline logits are calibrated (by simulation) so the resulting base
    rates land within NHS England Digital's Maternity Services Monthly
    Statistics ranges: spontaneous vaginal ~44-52%, assisted/instrumental
    vaginal ~10-11%, elective C-section ~18.7-20%, emergency C-section
    ~23.7-25% (combined C-section ~42-43%). Risk factors then shift logits
    per the clinically-defensible rules documented in RATIONALE.md. Gaussian
    noise on the logits keeps relationships learnable but non-deterministic.
    See RATIONALE.md for the full citations and calibration method.
    """
    n = len(df)
    noise_scale = 0.6

    logit_spont = np.full(n, 0.48)
    logit_assist = np.full(n, -0.95)
    logit_elective = np.full(n, -0.55)
    logit_emergency = np.full(n, -0.05)

    prior_cs = df["prior_csection"].to_numpy(dtype=float)
    logit_spont -= 2.0 * prior_cs
    logit_elective += 2.5 * prior_cs
    logit_emergency += 1.0 * prior_cs

    high_bmi_gdm = (df["bmi"].to_numpy() > 30).astype(float) * df[
        "gestational_diabetes"
    ].to_numpy(dtype=float)
    logit_elective += 0.8 * high_bmi_gdm
    logit_emergency += 0.6 * high_bmi_gdm
    logit_spont -= 0.5 * high_bmi_gdm

    htn_high_bp = df["hypertension"].to_numpy(dtype=float) * (
        df["systolic_bp"].to_numpy() > 140
    ).astype(float)
    logit_emergency += 1.5 * htn_high_bp
    logit_spont -= 0.8 * htn_high_bp

    parity_capped = np.clip(df["parity"].to_numpy(dtype=float), 0, 4)
    logit_spont += 0.35 * parity_capped
    logit_elective -= 0.15 * parity_capped
    logit_emergency -= 0.10 * parity_capped

    logit_spont += rng.normal(0, noise_scale, n)
    logit_assist += rng.normal(0, noise_scale, n)
    logit_elective += rng.normal(0, noise_scale, n)
    logit_emergency += rng.normal(0, noise_scale, n)

    logits = np.stack([logit_spont, logit_assist, logit_elective, logit_emergency], axis=1)
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp / exp.sum(axis=1, keepdims=True)

    cum_probs = np.cumsum(probs, axis=1)
    draws = rng.random((n, 1))
    outcome_idx = (draws < cum_probs).argmax(axis=1)
    return np.array(BIRTH_OUTCOMES)[outcome_idx]


def _apply_missingness(
    df: pd.DataFrame, rate: float, rng: np.random.Generator
) -> pd.DataFrame:
    df = df.copy()
    for col in ("bmi", "booking_delay_weeks"):
        mask = rng.random(len(df)) < rate
        df.loc[mask, col] = np.nan
    return df


def generate_synthetic_records(
    n_records: int, random_seed: int, missingness_rate: float
) -> pd.DataFrame:
    """Generate `n_records` synthetic maternity records.

    Outcome is generated from complete covariates first, then missingness is
    injected into bmi / booking_delay_weeks — missingness represents a data
    collection gap, not the absence of the underlying clinical event.
    """
    rng = np.random.default_rng(random_seed)

    df = _generate_covariates(n_records, rng)
    df["birth_outcome"] = _sample_birth_outcome(df, rng)
    df.insert(0, "patient_ref", [f"SYN-{i:06d}" for i in range(n_records)])

    df = _apply_missingness(df, missingness_rate, rng)

    return df.reset_index(drop=True)
