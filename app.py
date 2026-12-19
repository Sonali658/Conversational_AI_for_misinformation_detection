"""Streamlit interactive web app for Conversational AI for Misinformation Detection."""

from pathlib import Path
import streamlit as st

from scheme_verify.custom_llm import GuardedExplainer
from scheme_verify.pipeline import SchemeVerificationPipeline
from scheme_verify.retriever import SchemeRetriever, prepare_scheme_dataframe
from scheme_verify.signals import NLIVerifier

st.set_page_config(
    page_title="Conversational AI for Misinformation Detection — Misinformation Detection",
    page_icon="🛡️",
    layout="wide",
)

DEFAULT_DATA = "data/final_dataset.csv" if Path("data/final_dataset.csv").exists() else "data/sample_schemes.csv"


@st.cache_resource
def load_pipeline(data_path: str) -> SchemeVerificationPipeline:
    df = prepare_scheme_dataframe(data_path)
    retriever = SchemeRetriever(df)
    nli = NLIVerifier()
    ckpt = Path("artifacts/custom_llm.pt")
    explainer = GuardedExplainer.from_checkpoint(ckpt) if ckpt.exists() else GuardedExplainer()
    return SchemeVerificationPipeline(retriever=retriever, nli_verifier=nli, explainer=explainer)


st.title("🛡️ Conversational AI for Misinformation Detection")
st.caption("Evidence-Grounded RAG + NLI + Custom 475.7K Transformer for Indian Government Scheme Verification")

with st.sidebar:
    st.header("Configuration")
    data_path = st.text_input("Knowledge Base CSV", value=DEFAULT_DATA)
    top_k = st.slider("FAISS Top-k", min_value=1, max_value=5, value=3)
    st.markdown("---")
    st.markdown("**Case Study Presets**")
    presets = {
        "Case 3 · Subtle Word Swap": "telangana majority students can avail of a scholarship of up to rs 20 lakh for higher education in foreign countries under cm overseas scholarship scheme",
        "Case 2 · Genuine Scholarship": "telangana minority students can avail of a scholarship of up to rs 20 lakh for higher education in foreign countries under cm overseas scholarship scheme",
        "Numeric Tamper (Rs 50,000 vs 20,000)": "odisha gopabandhu sikhya sahayata yojana provides annual assistance of rs 50,000 for ug and pg studies",
        "Case 1 · Known Gold Coin Scam": "prime minister announces free 10 gram gold coin for every family earning below rs 5 lakh register now on whatsapp before scheme closes tonight",
    }
    selected_preset = st.selectbox("Load example", list(presets.keys()))

claim = st.text_area("Enter SMS / WhatsApp / Social Media Claim", value=presets[selected_preset], height=110)

if st.button("Verify Claim", type="primary"):
    if not claim.strip():
        st.warning("Please enter a claim to verify.")
    else:
        with st.spinner("Running FAISS retrieval, deterministic checks, and NLI cross-encoder..."):
            pipeline = load_pipeline(data_path)
            res = pipeline.verify(claim, k=top_k)

        if res["verdict"] == "Genuine":
            st.success(f"**VERDICT: GENUINE** (Rule {res['rule_fired']})")
        else:
            st.error(f"**VERDICT: FAKE** (Rule {res['rule_fired']})")

        c1, c2, c3 = st.columns(3)
        c1.metric("Matched Scheme", res["matched_scheme"])
        c2.metric("Squared L2 Distance", f"{res['distance']:.3f}" if res["distance"] is not None else "N/A")
        c3.metric("NLI Prediction", res["nli_label"].upper())

        st.subheader("Primary Audit Reason")
        st.info(res["primary_reason"])

        st.subheader("Custom Transformer Guarded Explanation")
        st.write(res["llm_explanation"])

        with st.expander("Full Structured JSON Trace"):
            st.json(res)
