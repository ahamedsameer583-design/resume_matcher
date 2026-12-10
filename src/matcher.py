"""Pure functions for the resume matcher.

No Streamlit in here, so everything can be tested on its own.
Needs skills.py (the SKILLS dictionary) in the same folder.
"""
import re

import numpy as np

from skills import SKILLS


def _term_pattern(term):
    # (?<![a-z0-9+#]) / (?![a-z0-9+#]) = word boundaries that keep "java" out of
    # "javascript" and let "c++" and "c#" match as whole skills.
    return r"(?<![a-z0-9+#])" + re.escape(term) + r"(?![a-z0-9+#])"


SKILL_RX = {
    canon: re.compile("|".join(_term_pattern(a) for a in aliases))
    for canon, aliases in SKILLS.items()
}


def extract_skills(text):
    """Return the set of canonical skills found in the text."""
    t = text.lower()
    return {canon for canon, rx in SKILL_RX.items() if rx.search(t)}


def clean_whitespace(text):
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text, size=150):
    """Split text into pieces of `size` words (fits the 256-token model limit)."""
    words = text.split()
    return [" ".join(words[s:s + size]) for s in range(0, len(words), size)]


def score_resume(model, jd_vec, text, size=150):
    """Semantic score = cosine similarity of the best-matching chunk.

    Same method as the 'SBERT (chunked, best chunk)' row evaluated in the notebook.
    Returns (score, best_chunk_text).
    """
    chunks = chunk_text(text, size)
    if not chunks:
        return 0.0, ""
    emb = model.encode(chunks, batch_size=32, normalize_embeddings=True)
    sims = emb @ jd_vec
    best = int(np.argmax(sims))
    return float(sims[best]), chunks[best]


def read_pdf(file, max_pages=10):
    """Extract text from a PDF (file path or file-like object).

    Returns "" for scanned PDFs that contain only images.
    """
    from pypdf import PdfReader

    reader = PdfReader(file)
    if reader.is_encrypted:
        reader.decrypt("")
    parts = [(page.extract_text() or "") for page in reader.pages[:max_pages]]
    return clean_whitespace(" ".join(parts))