# 📄 ArXiv ML Paper Search Engine

A semantic search engine over 15,000 ML papers from arXiv, built from your
original Colab notebook, with a Streamlit UI on top. It supports:

- 🔍 **Semantic search** (Sentence-Transformers `all-MiniLM-L6-v2` + FAISS)
- 🧠 **AI summaries** of matched abstracts (`facebook/bart-large-cnn`)
- 🏷️ **Keyword extraction** (KeyBERT)

## Project files

```
paper_search_project/
├── data_prep.py          # Step 1: builds papers.csv + embeddings + FAISS index
├── search_engine.py       # SearchEngine class: search / summarize / keywords
├── app.py                  # Streamlit UI (Step 2: run this)
├── requirements.txt
├── paper_embeddings.npy   # your embeddings, already included — saves you re-encoding
└── README.md
```

Note: `paper_embeddings.npy` (your file, 15000×384) is already included, so
`data_prep.py` will **reuse it** instead of re-running the model on 15,000
abstracts. It still needs to download the dataset once to build
`papers.csv` (titles/abstracts) and the FAISS index, both of which are
lightweight and fast.

---

## Step-by-step setup in VS Code

### 1. Install prerequisites
- Install **Python 3.10 or 3.11** (from python.org) if you don't have it.
- Install **VS Code** and the **Python extension** (search "Python" by
  Microsoft in the Extensions tab).

### 2. Get the project onto your machine
Create a folder, e.g. `paper_search_project`, and put all the files from
this project inside it (including `paper_embeddings.npy`).

### 3. Open the folder in VS Code
`File → Open Folder...` → select `paper_search_project`.

### 4. Open a terminal in VS Code
`Terminal → New Terminal` (it opens already inside your project folder).

### 5. Create a virtual environment
```bash
python -m venv venv
```
Activate it:
- **Windows:** `venv\Scripts\activate`
- **macOS/Linux:** `source venv/bin/activate`

VS Code may prompt "Select interpreter" — pick the one inside `venv`.

### 6. Install dependencies
```bash
pip install -r requirements.txt
```
This installs Streamlit, sentence-transformers, faiss-cpu, transformers,
torch, keybert, datasets, pandas, numpy. It can take several minutes the
first time (torch and transformers are large).

### 7. Build the dataset, embeddings and index (one-time step)
```bash
python data_prep.py
```
This will:
- Download the `CShorten/ML-ArXiv-Papers` dataset and save `papers.csv`
  (first 15,000 papers, same as your notebook)
- Load your existing `paper_embeddings.npy` (skips re-encoding)
- Build and save `paper_faiss.index`

You should see output ending with `You can now run: streamlit run app.py`.

### 8. Launch the app
```bash
streamlit run app.py
```
This opens `http://localhost:8501` in your browser automatically. If not,
click the link shown in the terminal.

### 9. Use it
- Type a query, e.g. `deep learning for medical image analysis`
- Adjust "Number of results" in the sidebar
- Toggle AI summaries / keyword extraction on or off (summaries and
  keyword extraction are the slowest part — turn them off for faster,
  pure similarity search)

---

## How it maps to your original notebook

| Notebook step | Project file |
|---|---|
| Load dataset, build `df`, `paper_text` | `data_prep.py` → `build_dataframe()` |
| `SentenceTransformer` encode → `paper_embeddings.npy` | `data_prep.py` → `build_embeddings()` (reuses your `.npy`) |
| FAISS `IndexFlatIP`, normalize, `paper_faiss.index` | `data_prep.py` → `build_index()` |
| `search_paper()` | `search_engine.py` → `SearchEngine.search()` |
| `summarizer` (BART) | `search_engine.py` → `SearchEngine.summarize()` |
| `KeyBERT` keyword extraction | `search_engine.py` → `SearchEngine.extract_keywords()` |
| Print results in notebook cells | `app.py` (Streamlit UI, cards with expanders/metrics) |

## Troubleshooting

- **"Missing required file(s)" error in the app** → you skipped Step 7;
  run `python data_prep.py` first.
- **Slow first search** → the summarizer and KeyBERT models download from
  Hugging Face the first time they're used (a few hundred MB); this is a
  one-time download, cached afterward.
- **Torch install issues on Windows** → if `pip install -r requirements.txt`
  fails on torch, install it separately first following the command from
  https://pytorch.org/get-started/locally/ (choose CPU build), then re-run
  `pip install -r requirements.txt`.
- **Port already in use** → run `streamlit run app.py --server.port 8502`.

## Optional next steps
- Swap `facebook/bart-large-cnn` for a smaller/faster summarizer (e.g.
  `sshleifer/distilbart-cnn-12-6`) if summaries feel slow.
- Persist search history or favorite papers using `st.session_state`.
- Deploy for free on [Streamlit Community Cloud](https://streamlit.io/cloud)
  once it works locally (push this folder to a GitHub repo, minus `venv/`).
