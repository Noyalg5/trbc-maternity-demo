# TRBC Maternity Demo — KTP Proof of Concept

## Context

This repo is a miniature, end-to-end demonstrator built for a Knowledge Transfer
Partnership (KTP) between Manchester Metropolitan University and The Real Birth
Company (TRBC), a digital maternity health platform.

**The real KTP goal**: develop data-driven capabilities that generate
hyper-personalised birth-outcome predictions from multi-clinical data using deep
learning with explainable AI (for NHS regulatory compliance and user trust),
delivered through a multilingual LLM chatbot, and bridge modern Python AI
microservices to TRBC's existing PHP/MySQL infrastructure. Real production would
aggregate 7+ years of historical MySQL data plus NHS maternity datasets serving
diverse UK demographics.

**What this repo is**: a small, working version of that architecture — same
shape, smaller dials. Data volume and model size differ from production; the
architecture does not. This is presented to the KTP team as a live proof of
concept, not a slide deck.

**The guiding principle**: every scale-up boundary must be a swappable
interface or a config value, never a rewrite. When someone asks "how do we get
from this to production?", the answer is always "change this connector / bump
this config number" — never "we'd need to redesign X."

## Design invariants

These are non-negotiable across all future work in this repo. Any change that
violates one of these should be treated as a bug, not a feature.

**(a) Swappable `DataSource` interface.**
All data ingestion goes through a single abstract interface with interchangeable
backends: `synthetic | mysql | nhs_fhir` (selected via `data.source` in
`config.yaml`). Pipeline, model, and service code must never talk to a concrete
backend directly — only to the interface. Scaling to production NHS FHIR data
or 7+ years of MySQL history is a config change plus a new backend
implementation, not a rewrite of anything downstream.

**(b) Swappable `LLMProvider` interface.**
The chatbot talks to a single abstract LLM provider interface, never to a
specific vendor SDK directly. Provider (and model) is selected via
`chatbot.llm_provider` in `config.yaml`. Swapping providers, adding
multilingual routing, or moving to a different hosting arrangement must never
require touching chatbot business logic.

**(c) All tunables live in `config.yaml`.**
Every knob that could plausibly change between "toy demo" and "production" —
record counts, model architecture, training hyperparameters, service host/port,
supported languages, DB credentials — lives in the root `config.yaml`. No
tunable values are hardcoded in source. Scaling up is bumping a number in one
file, not hunting through the codebase.

**(d) Explainability is mandatory on every prediction.**
No prediction is ever returned without an accompanying SHAP-based explanation.
This is a hard requirement for NHS regulatory compliance and clinician/user
trust, not an optional add-on or a "phase 2" feature. If a code path can return
a prediction without an explanation attached, that path is wrong.

**(e) Fairness/equity metrics are first-class, not optional.**
Given TRBC serves diverse UK demographics, fairness and equity metrics
(performance parity across demographic groups) are computed and reported
alongside standard model metrics as a matter of course — not a bolt-on audit
run occasionally. Any model evaluation step that reports accuracy/AUC/etc.
without also reporting subgroup fairness metrics is incomplete.

## Stack

Python 3.11, FastAPI, PyTorch, SHAP, pandera, MySQL 8 (via Docker), Streamlit,
plus a thin PHP client. Dependency management via `uv` / `pyproject.toml` with
pinned versions.

## Repo layout

- `/data` — data generation/access (synthetic generator, MySQL/NHS FHIR connectors)
- `/pipeline` — data validation (pandera) and feature engineering
- `/model` — PyTorch model, training, SHAP explainability, fairness metrics
- `/service` — FastAPI service exposing predictions + explanations
- `/legacy-php` — thin PHP client demonstrating the PHP/MySQL bridge
- `/chatbot` — multilingual LLM chatbot consuming the service
- `/dashboard` — Streamlit dashboard consuming the service
- `/infra` — Docker Compose, MySQL schema/seed
- `/tests` — test suite
- `/docs` — `SCALING.md`, `COMPLIANCE.md`

## Current status

Scaffold only. No business logic implemented yet in pipeline/model/service —
directory structure, config, Docker Compose (MySQL), Makefile, and docs stubs
are in place first, per KTP team request, so the architecture can be reviewed
before logic is written.

## Working conventions

- Do not add Co-Authored-By trailers or "Generated with" notices to commit
  messages in this repo. Subject and body only.
