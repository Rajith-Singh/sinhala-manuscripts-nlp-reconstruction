# streamlit_app.py
"""
Simple Streamlit frontend for the Sinhala NLP FastAPI service.
It provides tabs for each pipeline component and displays the JSON responses.
"""

import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Sinhala NLP Explorer", layout="centered")

st.title("Sinhala NLP Explorer")

text = st.text_area("Enter Sinhala text", height=150)

# Tabs for different functionalities
tab_analyze, tab_segment, tab_mlm, tab_keywords, tab_pos, tab_realtime = st.tabs([
    "Full Pipeline",
    "Segmentation",
    "Masked LM",
    "Keyword Extraction",
    "POS & Morphology",
    "Real-Time Typing",
])

with tab_analyze:
    use_llm_refine = st.checkbox(
        "Enable LLM refinement (requires SINHALA_LLM_PROVIDER configured on the API server)",
        value=False,
    )
    if st.button("Run Full Pipeline"):
        if not text:
            st.info("Please enter some Sinhala text above to analyze.")
        else:
            resp = requests.post(
                f"{API_URL}/analyze",
                json={"text": text, "use_llm_refine": use_llm_refine},
            )
            if resp.ok:
                st.json(resp.json())
            else:
                st.error(f"Error: {resp.status_code} - {resp.text}")

with tab_segment:
    if st.button("Segment"):
        if not text:
            st.info("Please enter some Sinhala text above to analyze.")
        else:
            resp = requests.post(f"{API_URL}/segment", json={"text": text})
            if resp.ok:
                st.json(resp.json())
            else:
                st.error(f"Error: {resp.status_code} - {resp.text}")

with tab_mlm:
    mask_text = st.text_input("Text with <mask> token (use <mask> placeholder)", value="")
    top_k = st.slider("Top K predictions", 1, 10, 5)
    if st.button("Predict Mask"):
        if "<mask>" not in mask_text:
            st.warning("Please include '<mask>' in the text.")
        else:
            resp = requests.post(f"{API_URL}/mlm", json={"text_with_mask": mask_text, "top_k": top_k})
            if resp.ok:
                st.json(resp.json())
            else:
                st.error(f"Error: {resp.status_code} - {resp.text}")

with tab_keywords:
    if st.button("Extract Keywords"):
        if not text:
            st.info("Please enter some Sinhala text above to analyze.")
        else:
            resp = requests.post(f"{API_URL}/keywords", json={"text": text})
            if resp.ok:
                st.json(resp.json())
            else:
                st.error(f"Error: {resp.status_code} - {resp.text}")

with tab_pos:
    if st.button("POS Tagging"):
        if not text:
            st.info("Please enter some Sinhala text above to analyze.")
        else:
            resp = requests.post(f"{API_URL}/pos", json={"text": text})
            if resp.ok:
                st.json(resp.json())
            else:
                st.error(f"Error: {resp.status_code} - {resp.text}")

with tab_realtime:
    st.caption(
        "Type continuous Sinhala text. The editor segments it as you type and offers "
        "whole-word completions first, followed by context-related next words."
    )

    if "realtime_text" not in st.session_state:
        st.session_state["realtime_text"] = ""

    realtime_text = st.text_input(
        "Type unspaced Sinhala text here",
        key="realtime_text",
    )

    if realtime_text.strip():
        try:
            resp = requests.post(
                f"{API_URL}/realtime",
                json={"text": realtime_text, "top_k_words": 5},
                timeout=10,
            )
        except requests.RequestException as e:
            resp = None
            st.error(f"Could not reach API: {e}")

        if resp is not None:
            if resp.ok:
                data = resp.json()
                tokens = data.get("segmented_tokens", [])
                st.markdown(
                    "**Live segmentation:** " + (" | ".join(tokens) if tokens else "_(no tokens yet)_")
                )

                next_words = data.get("next_word_predictions", [])
                if next_words:
                    st.markdown("**Word suggestions**")
                    cols = st.columns(min(len(next_words), 5))
                    for i, pred in enumerate(next_words[:5]):
                        word = pred.get("token_str", "")
                        source = pred.get("source", "context_related")
                        with cols[i % len(cols)]:
                            if st.button(word, key=f"accept_word_{i}", use_container_width=True):
                                active_prefix = data.get("active_prefix", "")
                                if source.endswith("completion") and active_prefix:
                                    completed_text = realtime_text[: -len(active_prefix)] + word
                                else:
                                    completed_text = realtime_text.strip() + " " + word
                                st.session_state["realtime_text"] = completed_text + " "
                                st.rerun()
                            st.caption(source.replace("_", " "))
                else:
                    st.info("No next-word predictions available yet.")

                if st.button("Run Full Analysis for Current Text", key="analyze_realtime_text"):
                    try:
                        analysis_response = requests.post(
                            f"{API_URL}/analyze",
                            json={"text": realtime_text},
                            timeout=30,
                        )
                    except requests.RequestException as e:
                        st.error(f"Could not reach API: {e}")
                    else:
                        if analysis_response.ok:
                            st.session_state["realtime_analysis"] = analysis_response.json()
                        else:
                            st.error(f"Error: {analysis_response.status_code} - {analysis_response.text}")

                if "realtime_analysis" in st.session_state:
                    with st.expander("Full analysis result", expanded=True):
                        st.json(st.session_state["realtime_analysis"])

                with st.expander("Full raw response"):
                    st.json(data)
            else:
                st.error(f"Error: {resp.status_code} - {resp.text}")
    else:
        st.info("Start typing above to see live segmentation and predictions.")
