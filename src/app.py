import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer

from matcher import clean_whitespace, extract_skills, read_pdf, score_resume

MAX_FILES = 20

st.set_page_config(page_title="Resume Matcher", layout="wide")


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


model = load_model()

st.title("Resume-to-Job Matching Engine")
st.caption(
    "Paste a job description, upload resumes, and get a ranked list with matched "
    "and missing skills. Files are processed in memory and not stored."
)

jd = st.text_area("Job description", height=220,
                  placeholder="Paste the full job description here...")
files = st.file_uploader("Upload resumes (PDF or TXT)", type=["pdf", "txt"],
                         accept_multiple_files=True)
run = st.button("Rank resumes", type="primary")

if run:
    if len(jd.split()) < 20:
        st.warning("Please paste a longer job description (at least about 20 words).")
        st.stop()
    if not files:
        st.warning("Please upload at least one resume.")
        st.stop()
    if len(files) > MAX_FILES:
        st.info(f"Only the first {MAX_FILES} files are used.")
        files = files[:MAX_FILES]
    if len(jd.split()) > 180:
        st.info("The model reads about the first 180 words of the job description. "
                "Put the most important requirements first.")

    jd_vec = model.encode([jd], normalize_embeddings=True)[0]
    need = extract_skills(jd)

    results, skipped = [], []
    bar = st.progress(0.0)
    for k, f in enumerate(files):
        try:
            if f.name.lower().endswith(".pdf"):
                text = read_pdf(f)
            else:
                text = clean_whitespace(f.getvalue().decode("utf-8", errors="ignore"))
        except Exception as e:
            skipped.append((f.name, f"could not be read ({type(e).__name__})"))
            bar.progress((k + 1) / len(files))
            continue

        if len(text.split()) < 30:
            skipped.append((f.name, "no readable text (scanned PDF?)"))
            bar.progress((k + 1) / len(files))
            continue

        score, passage = score_resume(model, jd_vec, text)
        have = extract_skills(text)
        matched = sorted(need & have)
        missing = sorted(need - have)
        coverage = len(matched) / len(need) if need else None
        results.append(dict(name=f.name, score=score, matched=matched,
                            missing=missing, coverage=coverage, passage=passage))
        bar.progress((k + 1) / len(files))
    bar.empty()

    for name, why in skipped:
        st.warning(f"Skipped {name}: {why}")

    if not results:
        st.stop()

    results.sort(key=lambda r: r["score"], reverse=True)

    table = pd.DataFrame({
        "Rank": range(1, len(results) + 1),
        "Resume": [r["name"] for r in results],
        "Semantic score": [round(r["score"], 3) for r in results],
        "Skill coverage": [
            f"{r['coverage']:.0%}" if r["coverage"] is not None else "n/a"
            for r in results
        ],
    })
    st.subheader("Ranking")
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption(
        "Semantic score is cosine similarity between the job description and the "
        "best-matching section of the resume. It is a ranking signal, not a "
        "percentage or a probability: compare resumes against each other, not "
        "against a fixed cutoff."
    )
    if not need:
        st.info("No known skills were found in this job description, so skill "
                "coverage is not available. Add skills to skills.py to extend the list.")

    st.subheader("Details")
    for i, r in enumerate(results, start=1):
        with st.expander(f"#{i}  {r['name']}  (score {r['score']:.3f})", expanded=(i == 1)):
            c1, c2 = st.columns(2)
            c1.markdown("**Matched skills**")
            c1.write(", ".join(r["matched"]) if r["matched"] else "none found")
            c2.markdown("**Missing skills**")
            c2.write(", ".join(r["missing"]) if r["missing"] else "none")
            st.markdown("**Best-matching section of the resume**")
            st.write(r["passage"])

    st.divider()
    st.caption(
        "Decision support only. Scores reflect text similarity and can overlook strong "
        "candidates whose resumes use different wording, or reflect bias in how "
        "resumes are written. Do not use this as the sole basis for hiring decisions."
    )