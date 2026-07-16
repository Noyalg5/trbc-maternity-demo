# Synthetic Data Rationale

## Disclaimer

Every marginal distribution and outcome base rate below is now **calibrated
to published UK maternity statistics** — where a real national figure
exists, the generator's parameter is set to match it; where no precise
figure was found, that is stated explicitly rather than presented as exact.
This is a material change from an earlier version of this generator, which
used invented base rates.

What remains a **clinically-informed plausibility heuristic for a demo, not
epidemiological ground truth** is the *risk-factor logic* — the direction
and effect size of each term in the `birth_outcome` logit model (prior
C-section, BMI+GDM, hypertension+high BP, parity). Those effect sizes were
chosen by hand to make the outcome learnable and explainable for this proof
of concept; they are not fitted to real patient data, not clinically
validated, and must never be used for actual clinical inference. In short:
**the base rates are now real, the relationships are still illustrative.**

Production replaces this generator entirely with real historical data via
the `MySQLSource` / `NHSFHIRSource` backends (`pipeline/datasource.py`); the
model must be retrained and revalidated against that real data before any
clinical or operational use. See "Illustrative national aggregates, not
TRBC's real data" at the end of this document.

## Covariate distributions

| Field | Range | Shape used | Source figure | Value used |
|---|---|---|---|---|
| `maternal_age` | 16–45 | `skewnorm(a=4, loc=26.3, scale=6)`, clipped | Average age of mother at childbirth, England & Wales, 2023: **30.9 years** (ONS, *Births in England and Wales: 2023*) | Location tuned so the sampled mean lands at ~30.9; skew retained so the shape still reflects more first-time mothers in their late 20s (ONS: mean age at first birth ~29.2–29.4) with a longer tail toward older, later-parity mothers (~31.5–33 for 2nd/3rd births). |
| `bmi` | 16–45 | `Normal(26.5, 5)`, clipped | Mean booking BMI ~26.5 kg/m², ~24.3% obese (BMI≥30), ~28.8% overweight — a regional NHS maternity booking-BMI audit (specific single national headline figure not found; RCOG/NHS guidance corroborates ~15-30% overweight, >15% obese at booking as the general UK picture) | Mean set to 26.5; std=5 chosen so the simulated obese rate lands at ~24%, matching the cited figure closely. |
| `parity` | 0–6 | `Poisson(λ=0.87)`, clipped | Exact "% first births" nationally was not found in available sources. Approximated so ~40–45% of records are nulliparous (parity 0), consistent with England's total fertility rate of ~1.4–1.5 children per woman and ONS birth-order age data (first births average 29.2–29.4y vs 31.5+ for later births) implying a large first-birth share. **Approximation — flagged as such.** | λ=0.87 gives P(parity=0)≈42%, P(parity=1)≈37%, P(parity≥2)≈21%. |
| `gestational_age_weeks` | 32–42 | `Normal(39, 1.7)`, rounded, clipped | Preterm (<37 weeks) birth rate: **7.9%** England & Wales overall (ONS, *Birth characteristics in England and Wales: 2022*); **8.5%** in the North West — the highest of any English region, and TRBC's own region. | Mean 39 (term), std=1.7 tuned so the simulated preterm rate lands at ~7-8%, between the national and North West figures. |
| `systolic_bp` / `diastolic_bp` | 90–170 / 55–110 | `Normal(118, 12)`; diastolic ≈ 0.55×systolic + noise | Not population-distribution literature — anchored to the standard clinical reference range for normal pregnancy BP (~110–120/70–80) and the NICE NG133 hypertension threshold (≥140/90), which the risk logic below keys off. | Unchanged from the general clinical reference range; no national BP-in-pregnancy distribution survey was sourced. |
| `prior_csection` | bool | p = 0.05 + 0.05×parity, clipped | No single national "prior C-section prevalence" figure sourced. Reasoned from the fact that only multiparous women can have a prior C-section, and historical (i.e. these mothers' *earlier* pregnancies') C-section rates were lower than today's ~42% combined rate. **Approximation.** | Rises with parity so higher-parity mothers (more prior pregnancies) have a higher chance of one having been a C-section. |
| `gestational_diabetes` | bool | p = 0.032 + 0.008×(bmi−25) + 0.004×(age−29), clipped | GDM prevalence is genuinely contested in the literature: ~4–4.3% under older/narrower diagnostic criteria (~30,000 of ~700,000 annual births) up to 10–20% under recent NHS England guidance reflecting broader/near-universal screening. | Baseline chosen so the population average (given the bmi/age distributions above) lands at ~5-6% — the conservative end of the cited range, stated explicitly as a choice among contested figures rather than a single settled number. |
| `hypertension` | bool | p = 0.075 + 0.01×(bmi−25) + 0.003×(systolic−118), clipped | Hypertensive disorders of pregnancy (chronic + gestational + pre-eclampsia, combined): **~8–10%** of pregnancies (NICE NG133, *Hypertension in pregnancy: diagnosis and management*, Context section). Pre-eclampsia alone is cited separately at ~4%. | Baseline chosen so the population average lands at ~9%, within the cited 8-10% range for the broader hypertensive-disorder category this field represents. |
| `ethnicity` | 5 categories | categorical, p = [0.53, 0.17, 0.07, 0.05, 0.18] for [White British, South Asian, Black, Mixed, Other] | White British: **53%** of England & Wales births, 2024 (ONS) — down from 66% in 2010. Remainder (47%) apportioned from 2021 Census *relative* population shares (Asian 9.3%, Black 4.0%, Mixed 2.9%, Other 2.1%, White Other ~7.3% of England & Wales population; ONS, *Ethnic group, England and Wales: Census 2021*), scaled up proportionally (×1.836) to sum to 47% instead of the population's 25.6% non-White-British share — births skew more diverse than the general population's age structure. **The White British headline figure is a solid citation; the internal split of the remaining 47% across South Asian/Black/Mixed/Other is this document's approximation**, since no single source gave a births-level breakdown at that granularity, and this 5-category taxonomy has no separate "White Other" bucket (folded into `Other`, along with Chinese/other-Asian and genuine "other ethnic group"). | South Asian 17%, Black 7%, Mixed 5%, Other 18% (absorbing White Other + residual Asian + genuine Other). |
| `deprivation_decile` | 1–10 | uniform | Uniform by construction, not by citation: England's Index of Multiple Deprivation (IMD) deciles are defined to each contain exactly 10% of Lower-layer Super Output Areas nationally (MHCLG/ONS IMD methodology). A uniform draw is therefore the *correct* national baseline, not an approximation — a real hospital's catchment-area deprivation mix would differ from national and should be measured directly once `MySQLSource` is live. | No change from a plain uniform draw. |
| `booking_delay_weeks` | 0–20 | `Exponential(scale=3)` | NHS Digital: **61.4%** of women had their first antenatal assessment between 8–11 weeks' gestation (2023-24; NICE recommends booking by ~10 weeks). This field models *delay* rather than absolute booking week, so the mapping is approximate: under this parameterization, ~61% of records have a delay ≤3 weeks, which we treat as corresponding to "booked in the recommended early window." **The correspondence between "delay" and "gestational week of booking" is a modeling simplification**, not a direct citation. | Unchanged (scale=3) — the existing parameter already lands close to the cited proportion once mapped this way. |

## `birth_outcome` base rates

Outcome is sampled from a 4-class multinomial-logit model. Baseline logits
(before any risk-factor adjustment) are calibrated **by simulation** —
tuning the four intercepts and checking the resulting empirical proportions
over the full generator (covariates + risk logic + noise), not by solving
for them in closed form — so that the realized base rates land inside the
cited ranges below.

| Outcome | Source figure | Realized rate (this generator) |
|---|---|---|
| `spontaneous_vaginal` | 44–52% of deliveries, England, varying by reporting period (NHS England Digital, *Maternity Services Monthly Statistics*) | ~46% |
| `assisted_vaginal` (instrumental) | ~10–11% (NHS England Digital, *Maternity Services Monthly Statistics*) | ~11% |
| `elective_csection` | ~18.7% (2023/24) to ~20% (Dec 2024) (NHS England Digital) | ~19% |
| `emergency_csection` | ~23.7% (2023/24) to ~25% (Dec 2024) (NHS England Digital) | ~25% |
| Combined C-section | ~42–43% (NHS England Digital; sum of elective + emergency above) | ~43% |

These are national England-wide figures for a *given reporting period*, not
a single fixed constant — NHS Maternity Statistics show the C-section rate
has risen steadily over recent years (e.g. total caesarean rate ~35% in
2020-21 vs ~42% in 2023/24), so "the" real rate is a moving target, not a
one-off number. The values above are recent (2023/24–Dec 2024) figures,
representative of the current rate rather than any single historical year.

## `birth_outcome` risk-factor logic

Risk factors shift the calibrated baseline logits above. **This part remains
a clinically-informed plausibility heuristic, not a fitted or cited
epidemiological effect size** — see the Disclaimer.

- **`prior_csection`** — the strongest single driver. Sharply reduces
  `spontaneous_vaginal` (-2.0) and raises `elective_csection` (+2.5) and
  `emergency_csection` (+1.0), reflecting planned repeat C-section as the
  common clinical pathway after a prior C-section.
- **High BMI (>30) combined with `gestational_diabetes`** — raises both
  C-section logits (elective +0.8, emergency +0.6) and reduces spontaneous
  vaginal delivery (-0.5). Modeled as an interaction (both conditions
  present), not either factor alone.
- **`hypertension` combined with high `systolic_bp` (>140)** — raises
  `emergency_csection` strongly (+1.5), reflecting escalation to emergency
  delivery for hypertensive complications (e.g. pre-eclampsia-adjacent
  presentations). Also reduces spontaneous vaginal delivery (-0.8).
- **Higher `parity`** (capped at 4 for effect purposes) — increases
  `spontaneous_vaginal` (+0.35 per prior birth) and reduces both C-section
  logits, reflecting that multiparous women more often have straightforward
  vaginal deliveries.

After these shifts, **independent Gaussian noise (σ=0.6)** is added to each
class's logit before the softmax. This keeps the relationships statistically
learnable (a model can recover the above risk factors from the data) without
making the outcome deterministic — no combination of covariates fully
determines the outcome, matching real clinical unpredictability. This noise
level, and every coefficient in this section, is unchanged by the base-rate
calibration work above and remains a hand-chosen demo heuristic.

## Missingness

`bmi` and `booking_delay_weeks` are set to missing completely at random
(MCAR) at `data.missingness_rate` (default 4%) **after** outcome generation —
missingness represents a data-collection gap (e.g. a booking BMI never
recorded, a booking date not logged), not the absence of the underlying
clinical event. This gives the `clean()` pipeline stage genuine imputation
work without confounding the outcome-generating process. The 4% rate itself
is an illustrative demo choice, not a cited real missingness rate.

## Illustrative national aggregates, not TRBC's real data

Every figure above is a **national (England, occasionally North West
regional) aggregate for illustration**, not TRBC's actual patient
population. Production does not "tune this generator further" — it
**replaces the generator entirely** with TRBC's own 7+ years of historical
MySQL data plus NHS FHIR feeds, via the `MySQLSource` / `NHSFHIRSource`
backends already stubbed in `pipeline/datasource.py`. TRBC's real cohort
will have its own base rates, its own demographic mix, and its own
deprivation/ethnicity distribution shaped by its actual catchment area —
which may differ from these national figures in either direction, and must
be measured from real data rather than assumed. That swap is exactly the
kind of config/connector change described in `docs/SCALING.md`: this
generator being *more* realistic doesn't change the shape of that swap, it
just makes today's rehearsal numbers a more credible stand-in for it.
