"""Streamlit companion to the CLI. User uploads stay in this session."""

import streamlit as st

from rag.documents import load_documents, read_file
from rag.qa import BACKENDS, ask, location
from rag.retrieval import Index

st.set_page_config(page_title="Document Q&A", page_icon="📚", layout="wide")
state = st.session_state
METHODS = {
    "tfidf": "TF-IDF · word",
    "char": "Character n-grams",
    "lsa": "Latent semantic analysis",
    "hybrid": "Hybrid",
}
LABELS = {"extractive": "Search only", "ollama": "Ollama", "gemini": "Google Gemini"}


def clear_answer():
    state.pop("result", None)


def reindex():
    clear_answer()
    state.pop("index", None)


def reset():
    generation = state.get("generation", 0) + 1
    state.clear()
    state.update(generation=generation, question="", backend="extractive", method="tfidf", top_k=3)


def set_query(value):
    clear_answer()
    state.question = value


def show_answer(result):
    if result["message"]:
        if result["status"] == "insufficient_evidence":
            st.info(result["message"])
        else:
            st.warning(result["message"])
    if result["evidence"]:
        st.subheader("Answer with sources")
        for item in result["evidence"]:
            st.text(item["claim"])
            st.caption(location(item))
            st.code(item["quote"], language=None, wrap_lines=True)
        st.caption(
            "Each quote is verified against the retrieved text. Read it to check whether it supports the claim."
        )
    if result["unmatched_terms"]:
        st.text("Terms missing from the documents · " + ", ".join(result["unmatched_terms"]))
    if result["passages"]:
        st.subheader("Related passages")
        st.caption(
            "Similarity measures text overlap or proximity. It is not an answer probability."
        )
        for hit in result["passages"]:
            with st.container(border=True):
                col, score = st.columns([5, 1])
                col.text(location(hit))
                score.caption(f"Similarity  {hit['score']:.3f}")
                st.text(hit["text"])


with st.sidebar:
    st.header("Search settings")
    method = st.selectbox(
        "Retrieval method", list(METHODS), format_func=METHODS.get, key="method", on_change=reindex
    )
    k = st.slider("Passages", 1, 10, 3, key="top_k", on_change=clear_answer)
    backend = st.radio(
        "Answer mode", BACKENDS, format_func=LABELS.get, key="backend", on_change=clear_answer
    )
    if backend == "gemini":
        st.warning(
            "Submitting sends the question and up to the selected number of passages to Google Gemini using the server key."
        )
    elif backend == "ollama":
        st.info("The app sends the question and retrieved text to Ollama on the app server.")
    else:
        st.success("Local search · No model requests")
    st.caption(
        "A hosted app receives your files. Run locally for private documents. Uploads replace the sample corpus."
    )
    st.button("Clear session", on_click=reset, width="stretch")

st.title("Document Q&A")
st.caption("Search your files, inspect the supporting text and optionally generate cited answers.")
uploads = st.file_uploader(
    "Add documents or use the two examples",
    type=["txt", "pdf", "docx"],
    accept_multiple_files=True,
    max_upload_size=10,
    key=f"files{state.get('generation', 0)}",
    on_change=reindex,
)
if "index" not in state:
    docs, notes = [], []
    if uploads:
        if len(uploads) > 10 or sum(f.size for f in uploads) > 20_000_000:
            st.error("Choose at most ten files totaling 20 MB.")
            st.stop()
        if len({f.name for f in uploads}) != len(uploads):
            st.error("Give each uploaded file a different name so citations are unambiguous.")
            st.stop()
        for f in sorted(uploads, key=lambda file: file.name):
            sources, warnings = read_file(f.name, f.getvalue())
            docs.extend(sources)
            notes.extend(warnings)
    else:
        docs, notes = load_documents()
    state.notes = notes
    try:
        state.index = Index(docs, method)
    except ValueError as error:
        for note in notes:
            st.text(note)
        st.error(str(error))
        st.stop()
for note in state.notes:
    st.text(note)
index = state.index
st.caption(
    f"{len({p.source.name for p in index.chunks})} documents · {len(index.chunks)} passages · {METHODS[method]}"
)
if not uploads:
    with st.container(horizontal=True):
        for sample in (
            "Who created Python?",
            "What is RAG?",
            "How do I install Python on Windows?",
        ):
            st.button(sample, on_click=set_query, args=(sample,))
q = st.text_input(
    "Question",
    placeholder="Ask about a detail in the documents",
    key="question",
    on_change=clear_answer,
    max_chars=2000,
)
button = {"gemini": "Send to Google Gemini", "ollama": "Ask Ollama", "extractive": "Search"}
if st.button(button[backend], type="primary", disabled=not q.strip()):
    with st.spinner("Checking the documents…"):
        state.result = ask(index, q, backend, k)
if "result" in state:
    show_answer(state.result)
