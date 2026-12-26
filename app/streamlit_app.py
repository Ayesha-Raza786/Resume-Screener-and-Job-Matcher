import json
import sys
from pathlib import Path

import joblib
import streamlit as st
from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import METRICS_PATH, MODEL_PATH
from src.matcher import match

st.set_page_config(page_title="Resume Screener and Job Matcher")
st.title("Resume Screener and Job Matcher")

info = json.loads(METRICS_PATH.read_text())
st.caption(f"Live model trained {info['trained_at'][:10]} on {info['rows']} resumes. "
           f"Test macro F1: {info['macro_f1']:.2f}")

with st.form("match_form"):
    upload = st.file_uploader("Resume (PDF or TXT)", type=["pdf", "txt"])
    job = st.text_area("Job description", height=180)
    submitted = st.form_submit_button("Check match")

if submitted:
    if upload is None:
        st.warning("The resume has not finished uploading. Choose it again, wait "
                   "until its name appears, then tap Check match.")
        st.stop()
    if not job.strip():
        st.warning("The job description is empty. Type or paste it, then tap Check match.")
        st.stop()
    if upload.name.lower().endswith(".pdf"):
        resume = " ".join(p.extract_text() or "" for p in PdfReader(upload).pages)
    else:
        resume = upload.read().decode("utf-8", errors="ignore")
    if not resume.strip():
        st.error("No text found. Scanned PDFs are not supported.")
        st.stop()

    result = match(joblib.load(MODEL_PATH), resume, job)
    st.metric("Match score", f"{result['match_score']}%")
    st.write("**Predicted category:**", result["category"])
    st.write("**Matched skills:**", ", ".join(result["matched_skills"]) or "none found")
    st.write("**Missing skills:**", ", ".join(result["missing_skills"]) or "none found")