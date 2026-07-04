# -*- coding: utf-8 -*-
"""
data_prep.py
--------------------------------------------------------
Builds everything the app needs to run:
  1. papers.csv          -> title + abstract for 15,000 papers
  2. paper_embeddings.npy-> sentence-transformer embeddings (384-dim)
  3. paper_faiss.index   -> FAISS cosine-similarity search index

Run this ONCE before starting the Streamlit app:
    python data_prep.py

If paper_embeddings.npy already exists in this folder (e.g. you copied
the one you already generated in Colab), this script will REUSE it
instead of re-encoding 15,000 abstracts, which saves a lot of time.
--------------------------------------------------------
"""

import os
import numpy as np
import pandas as pd
import faiss
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

N_PAPERS = 15000
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CSV_PATH = "papers.csv"
EMBED_PATH = "paper_embeddings.npy"
INDEX_PATH = "paper_faiss.index"


def build_dataframe() -> pd.DataFrame:
    """Download the ML-ArXiv-Papers dataset and build the working dataframe."""
    if os.path.exists(CSV_PATH):
        print(f"Found existing {CSV_PATH}, loading it instead of re-downloading.")
        return pd.read_csv(CSV_PATH)

    print("Downloading dataset (CShorten/ML-ArXiv-Papers) ...")
    dataset = load_dataset("CShorten/ML-ArXiv-Papers", split="train")
    df = pd.DataFrame(dataset)
    df = df[["title", "abstract"]].head(N_PAPERS).reset_index(drop=True)

    # Same cleanup as the original notebook
    df["paper_text"] = df["title"] + " " + df["abstract"]
    df["paper_text"] = df["paper_text"].str.replace("\n", " ", regex=False).str.strip()

    df.to_csv(CSV_PATH, index=False)
    print(f"Saved {len(df)} rows to {CSV_PATH}")
    return df


def build_embeddings(df: pd.DataFrame, model: SentenceTransformer) -> np.ndarray:
    """Encode paper_text into embeddings, or load them if already saved."""
    if os.path.exists(EMBED_PATH):
        print(f"Loading existing embeddings from {EMBED_PATH}")
        embeddings = np.load(EMBED_PATH)
        if embeddings.shape[0] != len(df):
            raise ValueError(
                f"Embeddings rows ({embeddings.shape[0]}) do not match "
                f"papers.csv rows ({len(df)}). Delete {EMBED_PATH} and rerun "
                f"to regenerate, or make sure both files came from the same run."
            )
        return embeddings

    print("Generating embeddings for all papers (this can take a few minutes)...")
    embeddings = model.encode(
        df["paper_text"].tolist(),
        batch_size=32,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings, dtype="float32")
    np.save(EMBED_PATH, embeddings)
    print(f"Saved embeddings to {EMBED_PATH}")
    return embeddings


def build_index(embeddings: np.ndarray) -> faiss.Index:
    """Build (or load) a FAISS cosine-similarity index."""
    if os.path.exists(INDEX_PATH):
        print(f"Loading existing FAISS index from {INDEX_PATH}")
        return faiss.read_index(INDEX_PATH)

    print("Building FAISS index...")
    embeddings = embeddings.copy()
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, INDEX_PATH)
    print(f"Saved FAISS index to {INDEX_PATH}")
    return index


def main():
    model = SentenceTransformer(EMBED_MODEL_NAME)
    df = build_dataframe()
    embeddings = build_embeddings(df, model)
    index = build_index(embeddings)
    print("\nAll set!")
    print(f"  papers.csv           -> {len(df)} rows")
    print(f"  paper_embeddings.npy -> shape {embeddings.shape}")
    print(f"  paper_faiss.index    -> {index.ntotal} vectors")
    print("\nYou can now run:  streamlit run app.py")


if __name__ == "__main__":
    main()
