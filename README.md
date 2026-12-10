# Resume-to-Job Matching Engine

Ranks resumes against a job description using semantic embeddings, and shows
matched and missing skills for each. [Live demo](<link, if deployed>)

![Ranking screenshot](images/app_ranking.png)

## Problem
Screening many resumes against one job description is slow. This tool ranks
resumes by relevance and explains the ranking.

## Approach
- Data: Kaggle Resume Dataset (2,484 resumes, 24 job categories) - <link>
- Baseline: TF-IDF (1-2 grams) + cosine similarity
- Semantic: Sentence-BERT (all-MiniLM-L6-v2). Resumes are split into 150-word
  chunks (the model reads about 256 tokens), and a resume is scored by its
  best-matching chunk
- Explanation: curated skill dictionary with word-boundary matching; shows
  matched and missing skills and the best-matching passage

## Evaluation
No ground-truth "fit" labels exist, so the dataset's job category was used as
a proxy: for 8 job descriptions (one per category, written before evaluating
and not edited afterwards), Precision@10 = share of the top 10 resumes that
belong to that category. Random ranking scores about 0.04.

| Method | Mean P@10 |
|---|---|
| TF-IDF | <yours> |
| SBERT (first 256 tokens) | <yours> |
| SBERT (chunked, best chunk) | <yours> |

<2-3 sentences in your own words: which won, where each failed, and why.>

## Limitations
- Category is an imperfect proxy: resumes can fit jobs outside their category.
- Only 8 queries, so small differences are noise.
- The skill list is hand-built and misses niche skills.
- Scores are similarity rankings, not hiring decisions, and can reflect bias
  in how resumes are written.

## Run locally
    pip install -r requirements.txt
    streamlit run src/app.py

## Tech stack
Python, sentence-transformers, scikit-learn, pandas, pypdf, Streamlit