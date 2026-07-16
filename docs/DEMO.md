# 5-Minute Live Demo Script

Audience: the KTP panel + TRBC stakeholders. Goal: prove the architecture
is real and runs end to end, not a slide deck — then land on the fact that
scaling it up is a config change, not a rewrite (`docs/SCALING.md`).

Run this from the repo root, in order. Roughly 40–45 seconds per step.

## Running the live demo

`make demo` automates steps 2–4 below — start MySQL, regenerate data,
train + evaluate the model, start `/service` in the background, hit it
with the PHP client — into one command from a clean state, always using
the fixed `config.data.random_seed`. Same commands, same metrics, same
fairness slices every time, so you can rehearse and know exactly what the
audience will see:

```bash
make demo
```

Typical runtime: under a minute once the `mysql:8.0` Docker image is
already cached locally (~25s end to end, timed on this machine). Allow a
few extra minutes the very first time a machine runs it, while Docker
pulls that image.

`/service` is left running in the background afterwards so the chatbot
and dashboard (steps 5–6 below) can talk to it immediately — `make demo`
prints those two follow-up commands rather than starting them itself,
since they're interactive and block the terminal.

**If something breaks mid-presentation, don't debug live — recover
instantly instead:**

```bash
make demo-clean && make demo
```

`demo-clean` stops the background `/service` (by PID, falling back to
`pkill` for anything started outside `make demo`), stops the MySQL
container, and removes `data/processed`, `data/reports`, and `model/runs`
— so the following `make demo` genuinely starts from nothing. Because
every step uses the same fixed seed, the numbers the audience sees after a
recovery are identical to before; nothing looks different or worse.

If `/service` never becomes healthy (e.g. a stale port), `make demo` fails
loudly within about a minute with a clear error and the log path, rather
than hanging — it also stops any background service it started before
exiting, so a failed run never leaves an orphaned process behind.

## 1. Architecture + design invariants (~30s)

No command — open `PROJECT.md` and `README.md`'s repo layout.

**Say:** "Same shape as production, smaller dials — five design invariants
mean scaling this up is swapping a config value or a connector, never a
rewrite: swappable data source, swappable LLM provider, every tunable in
one config file, explainability on every prediction, and fairness as a
first-class metric, not an afterthought."

## 2. Data + the equity story (~45s)

```bash
make up && make data
```

Then open `data/reports/demographic_balance.md` (or `data_quality.html`
for the fuller picture).

**Say:** "That's the synthetic ground truth generated, validated,
imputed, split, and written to MySQL — and here's the outcome mix broken
down by ethnicity and deprivation decile, the same equity lens the real
project needs for TRBC's diverse population, computed automatically on
every data run, not as a special audit."

## 3. Training, fairness, and calibration (~45s)

```bash
make train
```

Then open `model/reports/fairness.md` and `model/reports/calibration_curve.png`.

**Say:** "The model beats a majority-class baseline by a clear margin,
its probabilities are temperature-calibrated because they're shown
directly to clinicians and the chatbot, and — critically — the fairness
audit runs automatically on every training run and flags any demographic
slice that underperforms, right here in red, not buried in a spreadsheet
nobody opens."

## 4. The Python↔PHP bridge (~45s)

```bash
make serve
```

In a second terminal:

```bash
php legacy-php/predict_client.php
```

**Say:** "That PHP script is standing in for TRBC's existing platform —
one HTTP call out to the new Python service, one JSON response back,
rendered as an HTML fragment. In production this line of PHP drops into
TRBC's existing app exactly as it is; nothing else about their platform
has to change."

## 5. The chatbot, in English then Urdu (~45s)

```bash
make chatbot
```

In the UI: fill in the clinical form, let it explain the result, then ask
a follow-up in English, then the same question in Urdu (e.g. "کیا آپ میرے
نتیجے کی وضاحت کر سکتے ہیں؟").

**Say:** "Same grounded answer, same top SHAP driver, disclaimer on every
single response in the user's own language — and if I ask it something
outside the grounded data, like whether I should have a C-section, watch
it redirect to my midwife instead of guessing. It never invents medical
advice, in any language."

## 6. Dashboard: live inference with SHAP (~30s)

```bash
make dashboard
```

Go to the **Live inference** tab, fill in the form, run a prediction.

**Say:** "Same `/predict` call the chatbot and the PHP client use — here
it's the clinician-facing view: probability bars, confidence, and a SHAP
waterfall of the top drivers, next to the Cohort and Fairness tabs so the
same clinician can see whether this patient's result sits against a
representative, audited population."

## 7. Close on scaling (~20s)

Open `docs/SCALING.md`.

**Say:** "Every row in this table is a config edit plus implementing one
already-stubbed interface method — real MySQL data, a bigger model with an
RNN branch, a hosted LLM, millions of records. That's the pitch: this
isn't a prototype we throw away, it's the production architecture, running
today at a smaller scale."
