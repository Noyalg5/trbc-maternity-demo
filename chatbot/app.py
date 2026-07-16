"""Streamlit chatbot — the KTP's "delivery mechanism" (PROJECT.md): a
multilingual chat UI in front of /service's /predict, grounded and safety-
constrained by chatbot/orchestrator.py.

Flow: fill in clinical inputs -> /predict -> the LLM explains the result
conversationally -> the user can ask grounded follow-up questions (or
general birth-preparation questions) in English, Urdu, Polish, or Arabic.
"""

from __future__ import annotations

from typing import Literal, get_args, get_origin

import httpx
import streamlit as st

from chatbot.orchestrator import process_turn
from chatbot.provider import get_llm_provider
from pipeline.config import REPO_ROOT, load_config
from service.schemas import ClinicalFeatures

st.set_page_config(page_title="TRBC Maternity Assistant", page_icon="👶")

config = load_config()
chatbot_cfg = config["chatbot"]
provider = get_llm_provider(config)
log_dir = REPO_ROOT / chatbot_cfg["log_dir"]

st.title("TRBC Maternity Assistant (demo)")
st.caption(
    "Proof of concept for the MMU/TRBC KTP — informational only, not for "
    "clinical use. See model/runs/<version>/model_card.md and docs/COMPLIANCE.md."
)

if "grounding" not in st.session_state:
    st.session_state.grounding = None
if "messages" not in st.session_state:
    st.session_state.messages = []  # display history: [{"role", "content"}]
if "history_en" not in st.session_state:
    st.session_state.history_en = []  # English-only, sent to the LLM as context


def _render_clinical_form() -> dict | None:
    with st.form("clinical_form"):
        values: dict = {}
        for name, field in ClinicalFeatures.model_fields.items():
            label = name.replace("_", " ").capitalize()
            ge = next((c.ge for c in field.metadata if hasattr(c, "ge")), None)
            le = next((c.le for c in field.metadata if hasattr(c, "le")), None)
            annotation = field.annotation

            if annotation is bool:
                values[name] = st.checkbox(label)
            elif get_origin(annotation) is Literal:
                values[name] = st.selectbox(label, get_args(annotation))
            elif annotation is int:
                values[name] = st.number_input(
                    label, min_value=ge, max_value=le, value=(ge + le) // 2, step=1
                )
            elif annotation is float:
                values[name] = st.number_input(
                    label, min_value=float(ge), max_value=float(le), value=(ge + le) / 2, step=0.5
                )
        submitted = st.form_submit_button("Get my result")
    return values if submitted else None


st.header("1. Your clinical information")
form_values = _render_clinical_form()
if form_values is not None:
    try:
        response = httpx.post(
            f"{chatbot_cfg['service_base_url']}/predict", json=form_values, timeout=30
        )
        response.raise_for_status()
        st.session_state.grounding = response.json()
        st.session_state.messages = []
        st.session_state.history_en = []
    except httpx.HTTPStatusError as e:
        st.error(f"Prediction service rejected the input: {e.response.text}")
    except httpx.HTTPError as e:
        st.error(f"Could not reach the prediction service at {chatbot_cfg['service_base_url']}: {e}")

if st.session_state.grounding:
    grounding = st.session_state.grounding

    st.header("2. Your result")
    st.metric(
        "Predicted outcome",
        grounding["outcome"].replace("_", " ").title(),
        f"{grounding['confidence'] * 100:.1f}% confidence",
    )
    # Plain st.progress bars rather than st.bar_chart: bar_chart routes
    # through Altair -> pyarrow's pandas conversion, which segfaults in
    # this environment (a scipy/pyarrow native BLAS symbol conflict,
    # reproduced independently of this app's own logic). progress() is a
    # native Streamlit widget with no Arrow/Altair involved.
    for outcome_label, probability in grounding["probabilities"].items():
        st.write(f"{outcome_label.replace('_', ' ').title()}: {probability * 100:.1f}%")
        st.progress(probability)
    st.caption(f"Model version: {grounding['model_version']}")

    st.header("3. Ask about your result")
    st.caption("You can ask in English, Urdu (اردو), or Polish (polski).")

    if not st.session_state.messages:
        initial = process_turn(
            provider=provider,
            grounding=grounding,
            conversation_history_en=st.session_state.history_en,
            user_message="Please explain my result in simple terms.",
            supported_languages=chatbot_cfg["languages"],
            log_dir=log_dir,
        )
        st.session_state.messages.append({"role": "assistant", "content": initial["answer"]})
        st.session_state.history_en.append({"role": "user", "content": initial["question_en"]})
        st.session_state.history_en.append({"role": "assistant", "content": initial["answer_en"]})

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    user_input = st.chat_input("Ask a question about your result or general birth preparation...")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        turn = process_turn(
            provider=provider,
            grounding=grounding,
            conversation_history_en=st.session_state.history_en,
            user_message=user_input,
            supported_languages=chatbot_cfg["languages"],
            log_dir=log_dir,
        )
        st.session_state.messages.append({"role": "assistant", "content": turn["answer"]})
        if not turn["out_of_scope"]:
            st.session_state.history_en.append({"role": "user", "content": turn["question_en"]})
            st.session_state.history_en.append({"role": "assistant", "content": turn["answer_en"]})
        st.rerun()
else:
    st.info("Fill in the clinical information above and submit to see your result.")
