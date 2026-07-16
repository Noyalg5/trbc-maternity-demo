# TRBC Maternity Demo

Miniature, end-to-end proof of concept built for the Knowledge Transfer
Partnership (KTP) between Manchester Metropolitan University and The Real
Birth Company (TRBC). It mirrors the intended production architecture for
hyper-personalised, explainable birth-outcome predictions — only the data
volume and model size are scaled down. See `PROJECT.md` for full context and
design invariants.

## Architecture

```
                                   ┌────────────────────┐
                                   │     config.yaml     │
                                   │  (every tunable)     │
                                   └──────────┬───────────┘
                                              │
   ┌───────────────┐   DataSource    ┌────────▼────────┐   pandera    ┌─────────────┐
   │  /data         │ ─── interface ─▶│   /pipeline      │ ── validate ▶│   /model     │
   │  synthetic |   │   (swappable)   │  feature eng.    │              │  PyTorch     │
   │  mysql |       │                 └──────────────────┘              │  + SHAP      │
   │  nhs_fhir      │                                                    │  + fairness  │
   └───────┬────────┘                                                    └──────┬───────┘
           │                                                                    │
           │ reads/writes                                                      │ prediction
           ▼                                                                    │ + explanation
   ┌───────────────┐                                                            ▼
   │   MySQL 8      │◀──────────────────────────────────────────────┐   ┌───────────────┐
   │  (Docker)      │                                                 │  /service      │
   │  deliveries    │◀───────────────┐                                │  FastAPI       │
   │  schema        │                │                                │  predict + xai │
   └───────┬────────┘                │                                └───┬───────┬─────┘
           │                         │                                    │       │
           │ SQL                    │ SQL                                 │       │
           ▼                        │                                    │       │
   ┌───────────────┐                │                          ┌─────────▼──┐ ┌──▼──────────┐
   │  /legacy-php   │────────────────┘                          │  /chatbot   │ │  /dashboard  │
   │  thin client   │  bridges existing PHP/MySQL infra         │  multilingual│ │  Streamlit   │
   │                │  to the new Python service                │  LLM        │ │  clinician    │
   └───────────────┘                                             │  (swappable │ │  view         │
                                                                  │  LLMProvider)│ │              │
                                                                  └─────────────┘ └──────────────┘
```

Both the chatbot and the dashboard are pure consumers of `/service` — they
never touch the database or model directly, and neither does `/legacy-php`.

## Scale-up boundaries

Every arrow in the diagram above that crosses from "demo" to "production" is a
swap, not a rewrite:

| Boundary | Demo | Production | How to scale |
|---|---|---|---|
| Data volume | `data.n_records: 2000` (synthetic) | 7+ years of MySQL history + NHS FHIR feeds | bump `data.n_records`, set `data.source: mysql` or `nhs_fhir` |
| Model size | 2 hidden layers, 32 units | deeper/wider network | bump `model.hidden_layers` / `model.hidden_units` |
| LLM provider | single default provider | production provider/model of choice | change `chatbot.llm_provider`, implement `LLMProvider` backend |
| DB | single local MySQL 8 container | TRBC production MySQL cluster | change `db.*` in `config.yaml` / `.env` |

See `docs/SCALING.md` for the detailed scale-up plan, `docs/COMPLIANCE.md`
for NHS regulatory/explainability/fairness compliance notes, and
`docs/DEMO.md` for a 5-minute live walkthrough script.

## Repo layout

```
/data          data generation & DataSource backends (synthetic | mysql | nhs_fhir)
/pipeline      pandera validation + feature engineering
/model         PyTorch model, training, SHAP explainability, fairness metrics
/service       FastAPI prediction service (predict + explain, always together)
/legacy-php    thin PHP client demonstrating the PHP/MySQL bridge
/chatbot       multilingual LLM chatbot consuming /service
/dashboard     Streamlit dashboard consuming /service
/infra         Docker Compose, MySQL schema/seed
/tests         test suite
/docs          SCALING.md, COMPLIANCE.md, DEMO.md
```

## Quickstart

```
cp .env.example .env
make up      # start MySQL 8, wait for healthy
make data    # generate demo dataset
make train   # train the demo model
make serve     # run the FastAPI service
make chatbot   # run the multilingual chatbot (needs `make serve` running)
make dashboard # run the clinician/KTP-panel dashboard (needs `make serve` running)
make test      # run the test suite
```

Status: all of `/data`, `/pipeline`, `/model`, `/service`, `/legacy-php`,
`/chatbot`, and `/dashboard` are implemented (synthetic generator;
validate/clean/feature_engineer/split; MaternityMLP with calibration,
evaluation, fairness audit, and SHAP explainability; FastAPI prediction +
patient API; a PHP client proving the Python<->PHP bridge; a grounded,
safety-constrained multilingual Streamlit chatbot; a cohort/model-
performance/fairness/live-inference Streamlit dashboard). See `PROJECT.md` for design
invariants.
