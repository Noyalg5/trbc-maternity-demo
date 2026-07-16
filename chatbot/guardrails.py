"""Rule-based safety guardrail: detects requests for personalised medical
decisions/instructions or diagnosis, which the chatbot must always redirect
to the user's care team rather than answer (PROJECT.md's chatbot safety
requirements — "must never invent medical advice"). Checked directly on
the user's own-language message, deliberately independent of LLM
translation quality: this is the safety-critical check, so it must not
depend on how well a downstream translation step performs.

Patterns are necessarily a heuristic, not exhaustive NLP. The English list
is the primary, best-tested one; the pl/ur/ar lists are best-effort
translations of the same intent and should be reviewed by a native speaker
before any non-demo use (see docs/COMPLIANCE.md).
"""

from __future__ import annotations

import re

_PATTERNS: dict[str, list[str]] = {
    "en": [
        r"\bshould i\b",
        r"\bshould we\b",
        r"\bcan i (take|have)\b",
        r"\bis it safe for me\b",
        r"\bwhat (medication|dose|dosage)\b",
        r"\bdiagnos",
        r"what'?s wrong with me",
        r"\bdo i need\b",
        r"recommend .*(for me|to me)\b",
    ],
    "pl": [
        r"czy powinien",
        r"czy powinnam",
        r"czy mog[eę] wzi",
        r"czy to bezpieczne dla mnie",
        r"jak[aą] dawk",
        r"co mi jest",
        r"zdiagnozuj",
    ],
    "ur": [
        r"کیا مجھے.*چاہیے",
        r"کیا میں.*سکت",
        r"کیا یہ میرے لیے محفوظ",
        r"کتنی خوراک",
        r"مجھے کیا ہوا",
        r"تشخیص",
    ],
    "ar": [
        r"هل يجب علي",
        r"هل يمكنني",
        r"هل هذا آمن لي",
        r"ما هي الجرعة",
        r"ما الخطأ معي",
        r"شخص",
    ],
}


def is_out_of_scope(text: str, language: str) -> bool:
    patterns = _PATTERNS.get(language, _PATTERNS["en"])
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in patterns)
