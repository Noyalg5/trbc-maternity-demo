"""Lightweight, dependency-free language detection for the chatbot's
supported languages (config.chatbot.languages). Distinguishes by script/
character heuristics rather than a general-purpose statistical language-ID
library — appropriate for this small, fixed, config-driven language set,
and fully deterministic (important for tests, and for keeping the safety
guardrail check — which runs on the raw user message — reliable).
"""

from __future__ import annotations

import re

# Urdu-specific characters not used in standard Arabic (the two scripts
# otherwise heavily overlap in Unicode range).
_URDU_MARKERS = "ےٹڑںگچ"
_ARABIC_SCRIPT_RANGE = re.compile("[\u0600-\u06ff]")
_POLISH_MARKERS = "ąćęłńóśźżĄĆĘŁŃÓŚŹŻ"

LANGUAGE_NAMES = {
    "en": "English",
    "ur": "Urdu",
    "pl": "Polish",
    "ar": "Arabic",
}


def detect_language(text: str, supported_languages: list[str]) -> str:
    """Returns one of `supported_languages`, defaulting to "en" (or the
    first supported language if English isn't configured) when nothing
    more specific matches.
    """
    default = "en" if "en" in supported_languages else supported_languages[0]

    if "ur" in supported_languages and any(ch in text for ch in _URDU_MARKERS):
        return "ur"
    if "ar" in supported_languages and _ARABIC_SCRIPT_RANGE.search(text):
        return "ar"
    if "pl" in supported_languages and any(ch in text for ch in _POLISH_MARKERS):
        return "pl"
    return default
