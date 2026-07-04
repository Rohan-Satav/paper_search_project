# -*- coding: utf-8 -*-
"""
search_engine.py
--------------------------------------------------------
Loads the pre-built dataframe, FAISS index and models, and exposes
a single SearchEngine class with:
    - search(query, k)              -> semantic search over abstracts
    - summarize(text)               -> abstractive summary (BART)
    - extract_keywords(text)        -> keyphrases (KeyBERT)

Streamlit's @st.cache_resource is used in app.py to make sure these
(fairly heavy) models are loaded only once per session.
--------------------------------------------------------
"""

import os
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from keybert import KeyBERT

CSV_PATH = "papers.csv"
EMBED_PATH = "paper_embeddings.npy"
INDEX_PATH = "paper_faiss.index"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SUMMARIZER_MODEL_NAME = "facebook/bart-large-cnn"


class SearchEngine:
    def __init__(self):
        missing = [p for p in (CSV_PATH, EMBED_PATH, INDEX_PATH) if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(
                "Missing required file(s): "
                + ", ".join(missing)
                + ". Run `python data_prep.py` first to generate them."
            )

        self.df = pd.read_csv(CSV_PATH)
        self.index = faiss.read_index(INDEX_PATH)

        self.embed_model = SentenceTransformer(EMBED_MODEL_NAME)
        self.summarizer = pipeline("summarization", model=SUMMARIZER_MODEL_NAME)
        self.kw_model = KeyBERT(self.embed_model)

    def search(self, query: str, k: int = 5) -> pd.DataFrame:
        """Return top-k most similar papers to the query as a dataframe."""
        query_embedding = self.embed_model.encode([query]).astype("float32")
        faiss.normalize_L2(query_embedding)
        scores, idxs = self.index.search(query_embedding, k)

        results = self.df.iloc[idxs[0]].copy()
        results["similarity_score"] = scores[0]
        results = results.reset_index(drop=True)
        return results

    def summarize(self, text: str, max_length: int = 120, min_length: int = 40) -> str:
        """Return an abstractive summary of the given text."""
        if not text or len(text.split()) < min_length:
            return text  # too short to usefully summarize
        summary = self.summarizer(
            text, max_length=max_length, min_length=min_length, do_sample=False
        )
        return summary[0]["summary_text"]

    def extract_keywords(self, text: str, top_n: int = 8):
        """Return a list of (keyword, score) tuples."""
        keywords = self.kw_model.extract_keywords(
            text, keyphrase_ngram_range=(1, 3), stop_words="english", top_n=top_n
        )
        return keywords
