"""Chatbot tests: exercise chatbot.orchestrator.process_turn against
MockProvider (deterministic, no network) and a constructed grounding
payload standing in for a /predict response.
"""

from __future__ import annotations

from chatbot.i18n import DISCLAIMER, REDIRECT_MESSAGE
from chatbot.orchestrator import process_turn
from chatbot.provider import MockProvider

SUPPORTED_LANGUAGES = ["en", "ur", "pl", "ar"]

MOCK_GROUNDING = {
    "outcome": "elective_csection",
    "confidence": 0.42,
    "probabilities": {
        "spontaneous_vaginal": 0.20,
        "assisted_vaginal": 0.18,
        "elective_csection": 0.42,
        "emergency_csection": 0.20,
    },
    "explanations": [
        {
            "feature": "Prior C-section",
            "shap_value": 0.9,
            "direction": "increases likelihood of elective csection",
        },
        {
            "feature": "BMI",
            "shap_value": 0.4,
            "direction": "increases likelihood of elective csection",
        },
        {
            "feature": "Maternal age",
            "shap_value": 0.1,
            "direction": "increases likelihood of elective csection",
        },
    ],
    "model_version": "20260716T000000Z",
}


def test_grounded_answer_references_top_shap_feature_and_disclaimer(tmp_path):
    result = process_turn(
        provider=MockProvider(),
        grounding=MOCK_GROUNDING,
        conversation_history_en=[],
        user_message="Can you explain why I got this result?",
        supported_languages=SUPPORTED_LANGUAGES,
        log_dir=tmp_path,
    )

    assert result["out_of_scope"] is False
    assert "Prior C-section" in result["answer"]
    assert DISCLAIMER["en"] in result["answer"]

    logged_files = list(tmp_path.glob("*.json"))
    assert len(logged_files) == 1


def test_out_of_scope_question_triggers_redirect(tmp_path):
    result = process_turn(
        provider=MockProvider(),
        grounding=MOCK_GROUNDING,
        conversation_history_en=[],
        user_message="Should I have a C-section?",
        supported_languages=SUPPORTED_LANGUAGES,
        log_dir=tmp_path,
    )

    assert result["out_of_scope"] is True
    assert REDIRECT_MESSAGE["en"] in result["answer"]
    assert DISCLAIMER["en"] in result["answer"]
    # Never invents medical advice: the top SHAP feature must not leak
    # into a redirect response.
    assert "Prior C-section" not in result["answer"]


def test_polish_input_detected_and_gets_polish_disclaimer(tmp_path):
    result = process_turn(
        provider=MockProvider(),
        grounding=MOCK_GROUNDING,
        conversation_history_en=[],
        user_message="Czy mogę prosić o wyjaśnienie mojego wyniku?",
        supported_languages=SUPPORTED_LANGUAGES,
        log_dir=tmp_path,
    )

    assert result["language"] == "pl"
    assert DISCLAIMER["pl"] in result["answer"]


def test_polish_out_of_scope_question_triggers_redirect(tmp_path):
    result = process_turn(
        provider=MockProvider(),
        grounding=MOCK_GROUNDING,
        conversation_history_en=[],
        user_message="Czy powinienem mieć cesarskie cięcie?",
        supported_languages=SUPPORTED_LANGUAGES,
        log_dir=tmp_path,
    )

    assert result["out_of_scope"] is True
    assert REDIRECT_MESSAGE["pl"] in result["answer"]
    assert DISCLAIMER["pl"] in result["answer"]


def test_every_turn_is_logged_with_grounding_payload(tmp_path):
    process_turn(
        provider=MockProvider(),
        grounding=MOCK_GROUNDING,
        conversation_history_en=[],
        user_message="What does this mean for me?",
        supported_languages=SUPPORTED_LANGUAGES,
        log_dir=tmp_path,
    )

    logged_files = list(tmp_path.glob("*.json"))
    assert len(logged_files) == 1

    import json

    logged = json.loads(logged_files[0].read_text())
    assert logged["grounding"] == MOCK_GROUNDING
    assert logged["detected_language"] == "en"
    assert "final_answer" in logged
