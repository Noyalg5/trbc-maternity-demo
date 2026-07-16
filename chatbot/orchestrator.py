"""Chatbot turn orchestration: detect language -> safety guardrail ->
(translate question in -> grounded LLM explanation -> translate answer
out) -> mandatory disclaimer, with every turn logged for audit (PROJECT.md's
chatbot safety requirements; docs/COMPLIANCE.md).

This is where design invariant (b) (swappable LLMProvider) and the
grounding/safety requirements are enforced, independent of which concrete
LLMProvider is plugged in: the guardrail check and the disclaimer/redirect
text are never produced by the LLM itself, so they hold regardless of
provider behavior.
"""

from __future__ import annotations

from pathlib import Path

from chatbot.guardrails import is_out_of_scope
from chatbot.i18n import disclaimer_for, redirect_message_for
from chatbot.language import LANGUAGE_NAMES, detect_language
from chatbot.logging_utils import log_turn
from chatbot.prompts import (
    grounded_explanation_system,
    translate_from_english_system,
    translate_to_english_system,
)
from chatbot.provider import LLMProvider


def process_turn(
    *,
    provider: LLMProvider,
    grounding: dict,
    conversation_history_en: list[dict[str, str]],
    user_message: str,
    supported_languages: list[str],
    log_dir: Path,
) -> dict:
    """Processes one chat turn and logs it. Returns:
      answer          -- final response text (target language + disclaimer)
      language        -- detected language code
      out_of_scope    -- whether the guardrail redirected this turn
      question_en     -- the user's question, in English (for history)
      answer_en       -- the grounded answer, in English (for history)

    Updating conversation_history_en with question_en/answer_en is the
    caller's responsibility, keeping this function pure/testable.
    """
    detected_language = detect_language(user_message, supported_languages)
    out_of_scope = is_out_of_scope(user_message, detected_language)

    if out_of_scope:
        answer_body = redirect_message_for(detected_language)
        question_en = user_message
        answer_en = redirect_message_for("en")
    else:
        if detected_language != "en":
            question_en = provider.complete(
                translate_to_english_system(LANGUAGE_NAMES[detected_language]),
                [{"role": "user", "content": user_message}],
            )
        else:
            question_en = user_message

        answer_en = provider.complete(
            grounded_explanation_system(grounding),
            conversation_history_en + [{"role": "user", "content": question_en}],
        )

        if detected_language != "en":
            answer_body = provider.complete(
                translate_from_english_system(LANGUAGE_NAMES[detected_language]),
                [{"role": "user", "content": answer_en}],
            )
        else:
            answer_body = answer_en

    final_answer = f"{answer_body.strip()}\n\n{disclaimer_for(detected_language)}"

    log_turn(
        log_dir,
        {
            "user_message": user_message,
            "detected_language": detected_language,
            "out_of_scope": out_of_scope,
            "question_en": question_en,
            "answer_en": answer_en,
            "final_answer": final_answer,
            "grounding": grounding,
        },
    )

    return {
        "answer": final_answer,
        "language": detected_language,
        "out_of_scope": out_of_scope,
        "question_en": question_en,
        "answer_en": answer_en,
    }
