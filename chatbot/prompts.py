"""System prompt templates for the chatbot's grounded, safety-constrained
LLM calls. Each template embeds a sentinel TASK marker so
chatbot.provider.MockProvider can deterministically recognize which of the
three call types (grounded explanation / translate question in / translate
answer out) it's being asked to perform, without needing a real LLM.
"""

from __future__ import annotations

GROUNDED_EXPLANATION_TASK_MARKER = "TASK: GROUNDED_EXPLANATION"
TRANSLATE_TO_EN_TASK_MARKER = "TASK: TRANSLATE_TO_ENGLISH"
TRANSLATE_FROM_EN_TASK_MARKER = "TASK: TRANSLATE_FROM_ENGLISH"


def grounded_explanation_system(grounding: dict) -> str:
    probability_lines = "\n".join(
        f"- {outcome.replace('_', ' ')}: {probability * 100:.1f}%"
        for outcome, probability in grounding["probabilities"].items()
    )
    driver_lines = "\n".join(
        f"{i + 1}. {driver['feature']} ({driver['direction']})"
        for i, driver in enumerate(grounding["explanations"])
    )

    return f"""{GROUNDED_EXPLANATION_TASK_MARKER}

You are a maternity information assistant for The Real Birth Company (TRBC).
You may ONLY explain the following model prediction and its explanatory
factors. Do not diagnose. Do not give personalised medical instructions or
recommend a specific course of action (e.g. never tell the user whether to
have a C-section, what medication to take, or any other individual medical
decision). If the user asks something outside this grounded information, or
asks you to make a personal medical decision for them, tell them to discuss
it with their midwife or clinical care team instead of answering.

Grounded prediction (model version {grounding['model_version']}):
Predicted outcome: {grounding['outcome'].replace('_', ' ')}
Confidence: {grounding['confidence'] * 100:.1f}%

All outcome probabilities:
{probability_lines}

Top drivers:
{driver_lines}

Write in plain, warm, reassuring language suitable for a patient. Keep your
response concise (2-4 sentences). Do not add your own disclaimer — one is
appended automatically after your response.
"""


def translate_to_english_system(source_language_name: str) -> str:
    return f"""{TRANSLATE_TO_EN_TASK_MARKER}

Translate the following {source_language_name} text to English. Return
ONLY the translation, nothing else. Preserve any numbers or percentages
exactly as written.
"""


def translate_from_english_system(target_language_name: str) -> str:
    return f"""{TRANSLATE_FROM_EN_TASK_MARKER}

Translate the following English text to {target_language_name}. Return
ONLY the translation, nothing else. Do not translate, localize, or convert
any numbers, percentages, or model version codes — keep them exactly as
written in the original (Western Arabic numerals, e.g. "30.6%" must stay
"30.6%").
"""
