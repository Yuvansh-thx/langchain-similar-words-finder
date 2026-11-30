# Similar Words Finder (Embeddings + FAISS + Streamlit)

An interactive semantic similarity app that embeds words from `myData.csv` into a **FAISS** vector index and finds the closest conceptual matches to any query (e.g., `"Mango"` -> `"Apple"`, `"Orange"`, `"Banana"`).

Defaults to **FastEmbed** (`BAAI/bge-small-en-v1.5`), so it runs **100% locally and on Streamlit Community Cloud with zero API keys**.

## Core Concepts
- **Text Embeddings:** Converts words into numeric vectors where similar meanings sit closer together in vector space.
- **FAISS Vector Store:** Indexes those vectors for fast nearest-neighbor similarity search.

## Run Locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
