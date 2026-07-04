# -*- coding: utf-8 -*-
"""
app.py
--------------------------------------------------------
Streamlit UI for the ArXiv ML Paper Search Engine.

Run with:
    streamlit run app.py

Make sure you ran `python data_prep.py` first so that papers.csv,
paper_embeddings.npy and paper_faiss.index exist in this folder.
--------------------------------------------------------
"""

import streamlit as st
from search_engine import SearchEngine

st.set_page_config(
    page_title="ArXiv ML Paper Search",
    page_icon="📄",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading models and index (first run only)...")
def load_engine():
    return SearchEngine()


def main():
    st.title("📄 ArXiv ML Paper Search Engine")
    st.caption(
        "Semantic search over 15,000 ML arXiv papers — with AI summaries and keyword extraction."
    )

    try:
        engine = load_engine()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    with st.sidebar:
        st.header("Search settings")
        k = st.slider("Number of results", min_value=1, max_value=15, value=5)
        show_summary = st.checkbox("Generate AI summary", value=True)
        show_keywords = st.checkbox("Extract keywords", value=True)
        st.divider()
        st.write(f"📚 Papers indexed: **{len(engine.df):,}**")

    query = st.text_input(
        "Search query",
        placeholder="e.g. deep learning for medical image analysis",
    )
    search_clicked = st.button("🔍 Search", type="primary")

    if search_clicked and query.strip():
        with st.spinner("Searching..."):
            results = engine.search(query, k=k)

        st.subheader(f"Top {len(results)} results for “{query}”")

        for i, row in results.iterrows():
            with st.container(border=True):
                col1, col2 = st.columns([5, 1])
                with col1:
                    st.markdown(f"### {i + 1}. {row['title']}")
                with col2:
                    st.metric("Similarity", f"{row['similarity_score']:.3f}")

                with st.expander("Abstract", expanded=False):
                    st.write(row["abstract"])

                if show_summary:
                    with st.spinner("Summarizing..."):
                        summary = engine.summarize(row["abstract"])
                    st.markdown("**🧠 Summary**")
                    st.info(summary)

                if show_keywords:
                    with st.spinner("Extracting keywords..."):
                        keywords = engine.extract_keywords(row["abstract"])
                    st.markdown("**🏷️ Keywords**")
                    st.write(
                        " ".join(
                            f"`{kw}` ({score:.2f})" for kw, score in keywords
                        )
                    )

    elif search_clicked:
        st.warning("Please enter a search query.")


if __name__ == "__main__":
    main()
