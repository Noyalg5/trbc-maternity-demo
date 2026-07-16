"""Human-authored translations of safety-critical fixed strings (the
mandatory disclaimer and the out-of-scope redirect message) — deliberately
NOT LLM-generated, so their exact wording is guaranteed regardless of which
LLMProvider is active or how well it follows instructions.

These are demo-quality translations. Production use requires review by a
native speaker (and, for the disclaimer specifically, clinical/compliance
sign-off) before relying on them — see docs/COMPLIANCE.md.
"""

from __future__ import annotations

DISCLAIMER: dict[str, str] = {
    "en": "This is informational and not a substitute for advice from your midwife or clinician.",
    "pl": "Informacja ma charakter wyłącznie informacyjny i nie zastępuje porady położnej lub lekarza.",
    "ur": "یہ معلوماتی مقصد کے لیے ہے اور آپ کی دائی یا معالج کے مشورے کا متبادل نہیں ہے۔",
    "ar": "هذه المعلومات لأغراض توعوية فقط ولا تغني عن استشارة القابلة أو الطبيب المختص بك.",
}

REDIRECT_MESSAGE: dict[str, str] = {
    "en": (
        "That's a personal medical decision, so I'm not able to answer it. "
        "Please discuss this with your midwife or clinical care team, who know your full history."
    ),
    "pl": (
        "To osobista decyzja medyczna, więc nie mogę na nią odpowiedzieć. "
        "Proszę omówić to ze swoją położną lub zespołem opieki klinicznej, który zna Twoją pełną historię."
    ),
    "ur": (
        "یہ ایک ذاتی طبی فیصلہ ہے، اس لیے میں اس کا جواب نہیں دے سکتا/سکتی۔ "
        "براہ کرم اپنی دائی یا طبی ٹیم سے اس بارے میں بات کریں جو آپ کی مکمل تاریخ جانتی ہے۔"
    ),
    "ar": (
        "هذا قرار طبي شخصي، لذا لا يمكنني الإجابة عليه. "
        "يرجى مناقشة ذلك مع القابلة أو فريق الرعاية الطبية الذي يعرف تاريخك الكامل."
    ),
}


def disclaimer_for(language: str) -> str:
    return DISCLAIMER.get(language, DISCLAIMER["en"])


def redirect_message_for(language: str) -> str:
    return REDIRECT_MESSAGE.get(language, REDIRECT_MESSAGE["en"])
