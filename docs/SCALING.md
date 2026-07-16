# Scaling to production

Every row below is a config change plus, at most, implementing one already-
stubbed interface. Nothing requires redesigning the pipeline, model,
service, chatbot, or dashboard around it — that's the point of the design
invariants in `PROJECT.md`.

| Component | Demo (now) | Production target | The single thing that changes |
|---|---|---|---|
| **Data source** | `SyntheticSource` generates ~2,000 in-process records (`data/generate.py`) | TRBC's 7+ years of MySQL `deliveries` history + NHS FHIR feeds | Set `data.source: mysql` (or `nhs_fhir`) in `config.yaml` and implement `.load()` on `MySQLSource` / `NHSFHIRSource` in `pipeline/datasource.py` — both already exist as stubs with the exact column contract documented in their docstrings (`pipeline/schema.py::RawDeliverySchema`). Nothing downstream (`pipeline/clean.py`, `feature_engineer.py`, `split.py`, `/model`, `/service`) touches a concrete backend, only `DataSource.load()`. |
| **Model architecture** | Compact 2-layer MLP, 32 hidden units (`model/net.py::MaternityMLP`), no temporal modeling | Deeper MLP + an RNN branch over longitudinal antenatal-visit time-series | Bump `model.hidden_layers` / `model.hidden_units` in `config.yaml`, and add an RNN encoder branch to `model/net.py` feeding the same classifier head. `train.py`, `evaluate.py`, and `explain.py` — the harness — don't change; they already read every hyperparameter from config and treat the model as a black box with a `forward()`. |
| **LLM provider** | `MockProvider` — deterministic, offline, no API key (`chatbot/provider.py`) | Hosted multilingual LLM (Anthropic today; `OpenAIProvider` stubbed for the same swap) | Set `chatbot.llm_provider: anthropic` and put a real key in `.env`. `AnthropicProvider` is already implemented; `chatbot/orchestrator.py`, the safety guardrail, and the disclaimer/redirect logic never touch a concrete provider, only `LLMProvider.complete()`. |
| **Data volume & training** | `data.n_records: 2000`; `model/train.py` loads the full train/val/test split into memory in one `torch.tensor(...)` call | Millions of historical deliveries | Bump `data.n_records` (synthetic) or rely on `MySQLSource`'s real volume; add chunked reads to `MySQLSource.load()` and batch-from-disk loading in `train.py` in place of the current in-memory tensors. This is the one row where "the single thing" is two things — called out here rather than glossed over. |
| **MySQL infrastructure** | Single Docker container (`infra/docker-compose.yml`), local volume | TRBC's production MySQL (replicated, backed up, managed) | Point `db.host` / `db.port` / credentials in `config.yaml` + `.env` at the production instance. `pipeline/db.py::get_engine()` and `service/db.py` already take `db_config` as a plain dict — no connection code assumes localhost or a container. |
| **Fairness scope & thresholds** | `model/evaluate.py`'s fairness audit covers `ethnicity` and `deprivation_quartile`, with a hand-picked 10% macro-F1-drop flag threshold | Full `fairness.protected_attributes` list (config.yaml already declares `age_band` — **not yet wired into `fairness_audit()`**, flagged here rather than hidden) audited against thresholds signed off by NHS clinical/data governance | Extend `model/evaluate.py::fairness_audit()` to slice by `age_band` too, and move `FAIRNESS_F1_DROP_THRESHOLD` into `config.yaml` once governance sets a real number. |
| **Chatbot language coverage** | 4 languages (`en`/`ur`/`pl`/`ar`, `config.chatbot.languages`), demo-quality disclaimer/redirect translations (`chatbot/i18n.py`, `chatbot/guardrails.py`) authored by the model, not a native speaker | Broader UK-representative language list, translations reviewed and signed off by native speakers / clinical safety | Extend `chatbot.languages`, add reviewed entries to `chatbot/i18n.py`'s `DISCLAIMER` / `REDIRECT_MESSAGE` dicts and `chatbot/guardrails.py`'s per-language pattern lists. `chatbot/language.py`'s detection heuristic and `orchestrator.py`'s pipeline are unchanged. |

## Why this is a scale-up, not a rebuild

Every row above resolves to a config edit plus implementing a single
already-defined interface method — never a change to pipeline, model,
service, chatbot, or dashboard logic itself. That's a direct consequence of
the five design invariants in `PROJECT.md`:

- **(a)** the swappable `DataSource` interface means production data enters
  through the exact same `.load()` contract the synthetic generator uses;
- **(b)** the swappable `LLMProvider` interface means a hosted model enters
  through the exact same `.complete()` contract `MockProvider` uses;
- **(c)** every tunable already lives in `config.yaml`, so "bigger" is a
  number, not a code change;
- **(d)** explainability is wired into `/predict` and the chatbot
  unconditionally, so there's no "add SHAP later" step at scale;
- **(e)** fairness auditing already runs on every evaluation, so scaling
  the protected-attribute list is an extension of existing code, not new
  code.

If a future change to reach production requires touching pipeline/model/
service/chatbot business logic rather than a config value or one of the
stubbed backends above, that should be treated as a violation of these
invariants and raised, not quietly implemented.
