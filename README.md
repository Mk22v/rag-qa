# RAG Document Q&A

A lightweight Retrieval-Augmented Generation (RAG) pipeline that answers questions about your own text documents — the same core architecture behind modern AI knowledge-base tools, built from scratch without needing a GPU, paid vector database, or heavy framework.

## How it works

1. **Load & chunk** — Text files in `documents/` are split into overlapping chunks
2. **Index** — Chunks are vectorized using TF-IDF (`scikit-learn`)
3. **Retrieve** — For a given question, the most relevant chunks are found using cosine similarity
4. **Generate (optional)** — Two free ways to get synthesized answers instead of raw passages:
   - **Gemini API** (online, no download) — Google's free API, no credit card needed
   - **Ollama** (offline, local) — runs an open-source LLM on your own machine
   
   If neither is set up, the system runs in **extractive mode** and returns the raw matching passages instead — still fully functional.

This mirrors the retrieval → augmentation → generation flow used in production RAG systems — no paid API required anywhere in the pipeline.

## Tech Stack

- Python 3
- scikit-learn (TF-IDF vectorization, cosine similarity)
- Gemini API or Ollama (optional, free, for answer generation)

## Getting Started

```bash
git clone https://github.com/Mk22v/rag-qa.git
cd rag-qa
pip install -r requirements.txt
python3 rag_qa.py
```

Two sample documents (Python basics, ML basics) are included so it works out of the box, even with zero setup. Ask it things like:

- "What is RAG?"
- "Who created Python?"
- "What's the difference between supervised and unsupervised learning?"

### Option A: Free online generation (Gemini API — recommended, no download)

1. Go to [aistudio.google.com](https://aistudio.google.com), sign in with a Google account, click "Get API Key" — instant, free, no credit card
2. Set it as an environment variable and run:

```bash
export GEMINI_API_KEY="your-key-here"
python3 rag_qa.py
```

### Option B: Free local generation (Ollama — offline, no API key, but a multi-GB download)

1. Install [Ollama](https://ollama.com/download)
2. Pull a small model: `ollama pull llama3.2`
3. Run the script as normal — it auto-detects Ollama and switches to generative mode

If `GEMINI_API_KEY` is set, it's used first. Otherwise the script checks for Ollama. If neither is available, it falls back to extractive mode automatically — no crash either way.

### Using your own documents

Drop any `.txt` files into the `documents/` folder and rerun the script — no code changes needed.

## Possible Improvements

- Swap TF-IDF for dense embeddings (e.g. `sentence-transformers`, also free/local) for better semantic matching
- Add support for PDF/DOCX ingestion
- Store the index with FAISS for faster retrieval on larger document sets
- Wrap it in a simple web UI (Streamlit) for a live demo link
