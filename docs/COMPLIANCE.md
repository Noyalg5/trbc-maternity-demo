# AI as a Medical Device — Evidence Outline

Maps what an MHRA/NHS submission for an AI-driven clinical decision
support tool expects against what this repo currently demonstrates. This
is **not** a regulatory submission and the system is **not** currently a
medical device — it is a KTP proof of concept on synthetic data. Each
section is marked **Demonstrated** (exists here, on synthetic data) or
**Required for production** (needed before any real patient use).

## 1. Intended use & clinical claim

**Demonstrated:** informational birth-outcome risk estimation (4-class) to
support clinician-patient conversation, not to direct care. Enforced at
runtime: `chatbot/guardrails.py` redirects any request for a personal
medical decision instead of answering.
**Required:** intended-use statement and clinical claim signed off by TRBC
clinical leadership; UK MDR 2002 / MHRA SaMD classification; a clinical
safety case under **DCB0129** (manufacturer) / **DCB0160** (deployer).

## 2. Data provenance & representativeness

**Demonstrated:** synthetic provenance is explicitly disclosed
(`data/RATIONALE.md`: "plausibility heuristics for a demo, not
epidemiological ground truth"). Cohort representativeness — ethnicity,
deprivation decile, outcome base rates by group — is a first-class report
(`data/reports/summary.json`, dashboard Cohort tab), not assumed.
**Required:** real data via `MySQLSource`/`NHSFHIRSource`
(`pipeline/datasource.py`); DPIA; NHS DSPT compliance; UK GDPR/DPA 2018
lawful basis; representativeness sign-off against TRBC's real population
(current proportions are illustrative, not measured).

## 3. Model development & validation

**Demonstrated:** documented architecture/training (`model/net.py`,
`model/train.py`; weighted cross-entropy; early stopping on val macro-F1);
test-set metrics beating a majority-class baseline by a clear margin
(macro-F1 0.297 vs. 0.157, current run); temperature-scaled calibration
(`TemperatureScaler`) with pre/post reliability curves
(`model/reports/evaluation.md`); every version's full record — including
stated **limitations** — in `model/runs/<version>/model_card.md`.
**Required:** validation on real/held-out data; external clinical
validation; a revalidation cadence; sign-off against a pre-agreed
acceptance threshold, not just "beats baseline."

## 4. Explainability

**Demonstrated:** design invariant (d) — no prediction ships without an
explanation. Every `/predict` call and chatbot answer carries the top-3
SHAP drivers in human-readable names (`model/explain.py`,
`model/features.py::human_feature_name`), computed on raw logits to avoid
the cross-class attribution distortion SHAP-on-softmax produces. A global
importance view (`model/reports/summary_plot.png`) supports model-level
review. This is what lets a clinician see *why*, not just the number.
**Required:** clinician usability testing of the explanations themselves;
a process to flag an explanation as unhelpful or misleading.

## 5. Risk management & bias mitigation

**Demonstrated:** fairness auditing is first-class (design invariant (e))
— every evaluation reports metrics sliced by ethnicity and deprivation
quartile plus demographic-parity/equalized-odds gaps, auto-flagging any
slice >10% below that attribute's own mean macro-F1
(`model/evaluate.py::fairness_audit`, `fairness.md`, red in the dashboard).
On the current run the "Mixed" and "Other" ethnicity groups and the Q3
deprivation quartile are flagged — visible here, not hidden. Which slices
get flagged is not fixed: it shifted when the underlying synthetic data was
recalibrated to real base rates (see `data/RATIONALE.md`), which is itself
evidence the audit is measuring the current model against current data,
not repeating a canned result.
**Required:** a risk management file per **ISO 14971**; a defined response
when a slice is flagged (currently reported, not yet blocking or
triggering mitigation); bias mitigation beyond detection if gaps persist
on real data.

## 6. Human-in-the-loop oversight

**Demonstrated:** no automated decision path — a clinician (dashboard) or
conversation (chatbot) always sits between a prediction and any action.
The chatbot won't answer personal medical questions, redirecting to the
user's midwife/care team instead (`chatbot/guardrails.py`,
`i18n.py::REDIRECT_MESSAGE`), and every response carries a mandatory
disclaimer.
**Required:** a documented clinical workflow — where in TRBC's care
pathway this is consulted, by whom, and what training clinicians receive
on its limitations (per **DCB0160**).

## 7. Post-market monitoring & audit trail

**Demonstrated:** every prediction logged with an input hash (not raw
clinical data), output, model version, and latency
(`service/logging_utils.py`); every chatbot turn logged with the full
grounding payload that informed it, to
`/chatbot/logs/<timestamp>_<uuid>.json` (`chatbot/logging_utils.py`) — any
answer traces back to its model version and explanation.
**Required:** a retention/access-control policy for these logs; real
post-market surveillance (drift detection, scheduled fairness re-audits
against the live population); a QMS per **ISO 13485** and a software
lifecycle process per **IEC 62304**.
