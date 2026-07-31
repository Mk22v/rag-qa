"""
RAG Document Q&A
------------------
A lightweight Retrieval-Augmented Generation (RAG) pipeline.

How it works:
1. Loads .txt documents from the `documents/` folder
2. Splits them into overlapping chunks
3. Vectorizes chunks with TF-IDF and retrieves the most relevant ones
   for a given question using cosine similarity
4. Generates a natural-language answer from the retrieved chunks using
   a FREE local LLM via Ollama (https://ollama.com) — no API key, no
   cost, runs entirely on your machine. If Ollama isn't running, it
   falls back to extractive mode: showing the raw retrieved chunks
   directly (still a fully functional, complete RAG demo either way).

This mirrors the architecture used in production RAG systems, just
swapped to lightweight, free local tools so it runs anywhere without
a GPU, paid API, or vector DB service.
"""

import os
import glob
import json
import urllib.request
import urllib.error

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS_DIR = "documents"
CHUNK_SIZE = 500       # characters per chunk
CHUNK_OVERLAP = 100    # overlap between consecutive chunks
TOP_K = 3              # number of chunks to retrieve per query


def load_documents(docs_dir):
    """Load all .txt files from the documents directory.

    Skips unreadable files (bad encoding, permission errors, etc.)
    with a warning instead of crashing the whole program.
    """
    chunks = []
    sources = []

    filepaths = glob.glob(os.path.join(docs_dir, "*.txt"))

    for filepath in filepaths:
        if not os.path.isfile(filepath):
            continue
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()
        except UnicodeDecodeError:
            print(f"  Skipping '{os.path.basename(filepath)}': not a valid UTF-8 text file.")
            continue
        except (OSError, IOError) as e:
            print(f"  Skipping '{os.path.basename(filepath)}': {e}")
            continue
        except Exception as e:
            print(f"  Skipping '{os.path.basename(filepath)}': unexpected error ({e}).")
            continue

        for chunk, source in chunk_text(text, os.path.basename(filepath)):
            chunks.append(chunk)
            sources.append(source)

    return chunks, sources


def chunk_text(text, source_name):
    """Split text into overlapping chunks, tagged with their source file.

    Breaks at sentence boundaries near the target chunk size instead of
    cutting mid-sentence, so extractive-mode passages read cleanly.
    """
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + CHUNK_SIZE

        if end < text_len:
            # Look for the last sentence-ending punctuation within a
            # reasonable window before `end`, so we don't cut mid-sentence.
            search_start = max(start, end - 150)
            boundary = -1
            for punct in (". ", "! ", "? ", "\n\n"):
                pos = text.rfind(punct, search_start, end)
                if pos > boundary:
                    boundary = pos + len(punct.rstrip())
            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append((chunk, source_name))

        next_start = end - CHUNK_OVERLAP
        if next_start <= start:
            next_start = end
        elif next_start < text_len and not text[next_start - 1].isspace():
            # Avoid starting mid-word: advance to the next space, within a small window.
            space_pos = text.find(" ", next_start, next_start + 30)
            if space_pos != -1:
                next_start = space_pos + 1
        start = next_start

    return chunks


def build_index(chunks):
    """Build a TF-IDF index over the document chunks."""
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(chunks)
    return vectorizer, matrix


def retrieve(query, vectorizer, matrix, chunks, sources, top_k=TOP_K):
    """Retrieve the top_k most relevant chunks for a query."""
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, matrix).flatten()
    top_indices = scores.argsort()[::-1][:top_k]

    results = []
    for idx in top_indices:
        if scores[idx] > 0:
            results.append({
                "chunk": chunks[idx],
                "source": sources[idx],
                "score": round(float(scores[idx]), 3),
            })
    return results


GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")


def ollama_available():
    """Check whether a local Ollama server is running."""
    try:
        urllib.request.urlopen("http://localhost:11434", timeout=1)
        return True
    except Exception:
        return False


def build_prompt(query, retrieved_chunks):
    context = "\n\n".join(
        f"[Source: {r['source']}]\n{r['chunk']}" for r in retrieved_chunks
    )
    return (
        f"Answer the question using ONLY the context below. "
        f"If the answer isn't in the context, say so.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}"
    )


def generate_answer_gemini(query, retrieved_chunks, api_key):
    """Call Google's free Gemini API to synthesize an answer.

    Free, no credit card required -- get a key at aistudio.google.com.
    """
    payload = json.dumps({
        "contents": [{"parts": [{"text": build_prompt(query, retrieved_chunks)}]}]
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{GEMINI_URL}?key={api_key}",
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    with urllib.request.urlopen(req, timeout=30) as response:
        data = json.loads(response.read())
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def generate_answer_ollama(query, retrieved_chunks):
    """Call a local Ollama model to synthesize an answer from retrieved context.

    This is completely free -- Ollama runs the model on your own machine,
    no API key or internet connection required after the model is pulled.
    """
    payload = json.dumps({
        "model": OLLAMA_MODEL,
        "prompt": build_prompt(query, retrieved_chunks),
        "stream": False,
    }).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    with urllib.request.urlopen(req, timeout=60) as response:
        data = json.loads(response.read())
        return data["response"].strip()


def main():
    if not os.path.isdir(DOCS_DIR):
        try:
            os.makedirs(DOCS_DIR, exist_ok=True)
        except OSError as e:
            print(f"Couldn't create '{DOCS_DIR}/' folder ({e}). "
                  f"Please create it manually next to rag_qa.py and add .txt files.")
            return
        print(f"Created missing '{DOCS_DIR}/' folder — add some .txt files there and rerun.")
        return

    print("Loading documents...")
    chunks, sources = load_documents(DOCS_DIR)

    if not chunks:
        print(f"No readable .txt files found in '{DOCS_DIR}/'. Add some and try again.")
        return

    print(f"Indexed {len(chunks)} chunks from {len(set(sources))} document(s).\n")

    try:
        vectorizer, matrix = build_index(chunks)
    except ValueError:
        print("Couldn't build a search index from these documents — they may be "
              "empty, too short, or contain no meaningful words. Try adding more content.")
        return

    gemini_key = os.environ.get("GEMINI_API_KEY")
    use_ollama = ollama_available()

    if gemini_key:
        mode = "generative (Gemini API)"
    elif use_ollama:
        mode = f"generative (local Ollama, model={OLLAMA_MODEL})"
    else:
        mode = "extractive (no generation backend set up)"
    print(f"Mode: {mode}\n")

    if not gemini_key and not use_ollama:
        print(
            "Tip: you're in extractive mode -- you'll get raw matching text\n"
            "instead of a generated answer. To enable real answers, pick one:\n\n"
            "  Option A (free, online, no download):\n"
            "    1. Get a free key at https://aistudio.google.com (\"Get API Key\")\n"
            "    2. Run: export GEMINI_API_KEY=\"your-key-here\"\n"
            "    3. Restart this script\n\n"
            "  Option B (free, local, ~2-5 GB download):\n"
            "    1. Install Ollama: https://ollama.com/download\n"
            "    2. Run: ollama pull llama3.2\n"
            "    3. Restart this script (make sure Ollama is running)\n\n"
            "See README.md for full step-by-step instructions.\n"
        )

    while True:
        try:
            query = input("Ask a question (or 'quit'): ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if query.lower() in ("quit", "exit"):
            break
        if not query:
            continue

        results = retrieve(query, vectorizer, matrix, chunks, sources)

        if not results:
            print("No relevant content found in the documents.\n")
            continue

        answer = None
        if gemini_key:
            try:
                answer = generate_answer_gemini(query, results, gemini_key)
            except Exception as e:
                print(f"Gemini call failed ({e}).")
                print("Double check your GEMINI_API_KEY is correct and active at https://aistudio.google.com")
                print("Showing retrieved chunks instead:\n")
        elif use_ollama:
            try:
                answer = generate_answer_ollama(query, results)
            except Exception as e:
                print(f"Ollama call failed ({e}), showing retrieved chunks instead:\n")

        if answer:
            print(f"\nAnswer: {answer}\n")
        else:
            print("\nTop matching passages:\n" if not (gemini_key or use_ollama) else "")
            for r in results:
                print(f"[{r['source']} | score={r['score']}]\n{r['chunk']}\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExiting.")
    except Exception as e:
        print(f"\nSomething went wrong and the program had to stop: {e}")
        print("This isn't expected — please check your documents/ folder and try again.")
