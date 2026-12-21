# RAG Document Q&A

Search TXT, PDF and DOCX files with a local index, inspect the original passages and optionally request an answer with verified quotes from Ollama or Gemini. The command line and Streamlit app use the same retrieval and citation code. No key or model is required to search.

![Local document search showing the source for Python's creator](docs/demo.png)

## Run the demo

Use Python 3.12 and a fresh environment. The examples are included.

```sh
git clone https://github.com/Mk22v/rag-qa.git
cd rag-qa
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### macOS or Linux

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Choose **Who created Python?** and click **Search**. Try **How do I install Python on Windows?** next. Both queries share a topic. Only the first has an answer in these documents. Uploading files replaces the examples for that session. Use **Clear session** to reset.

### Command line

From the same environment, use `python rag_qa.py` for interactive search. Enter `quit` or `exit` to finish.

```sh
python rag_qa.py --question "Who created Python?" --top-k 1
python rag_qa.py -q "How do I install Python on Windows?" --json
python rag_qa.py -q "What is RAG?" --retriever hybrid
python evaluate.py
```

**Example evidence** for the creator question comes from [python_basics.txt, line 1](documents/python_basics.txt#L1). The passage identifies Guido van Rossum and gives the year 1991. Search returns the passage and offsets. An illustrative generated answer using that text would be “Guido van Rossum created Python. [P1]” with the supporting quote “It was created by Guido van Rossum and first released in 1991.”

The Windows question returns `insufficient_evidence` with related passages. The bundled text has no installation instructions. A score alone cannot establish that a passage answers the question.

## Use your own files

For CLI work, point `--docs` at a directory. The default is `documents/` beside the script, even when starting elsewhere. Use the ignored `private-docs/` folder for local content. Only top-level regular files are indexed.

```sh
python rag_qa.py --docs private-docs --question "What is our return policy?" --top-k 4 --json
```

- Text must be UTF-8. PDF extraction reads individual pages, without OCR. DOCX extraction reads paragraphs and table cells in body order. Review multi-column layouts, images and headers manually. Documents are limited to 10 MB each, 100 PDF pages or 50 MB after DOCX expansion. The UI accepts up to ten files totaling 20 MB.
- Each passage targets 500 characters with up to 100 characters of overlap. Boundaries favor paragraphs, sentences and words. Offsets are zero-based, end-exclusive Unicode character positions in the extracted text with LF newlines for TXT. Lines and PDF pages start at 1. PDF offsets are page-relative. A passage ID such as `P1` applies to one result. The source name, page and offsets identify the original span in an unchanged corpus.
- Choose `--retriever tfidf` (default), `char`, `lsa` or `hybrid`. The index is built in memory. Large collections and non-English text need further evaluation. See [measured results and limitations](eval/README.md).

## Optional generation

Search mode never probes a provider, even with an API key set. To generate, choose an answer mode in the app or pass `--backend`. A model receives the question, passage IDs and retrieved text. Keep private documents on a machine you trust.

| Mode | Setup | Data flow |
|---|---|---|
| `extractive` | None | Search stays in the Python process. No generated claims. |
| `ollama` | Start Ollama and run `ollama pull llama3.2`. Override `OLLAMA_MODEL` as needed. | Uses Ollama on the app host at `127.0.0.1:11434`. Checks that the model is installed first. |
| `gemini` | Set `GEMINI_API_KEY` on the host. Override `GEMINI_MODEL` to change the default `gemini-3.5-flash-lite`. | Sends selected content to Google. Check [model availability](https://aistudio.google.com/docs/deprecations), terms and charges first. |

```sh
python rag_qa.py -q "Who created Python?" --backend ollama
python rag_qa.py -q "What is RAG?" --backend gemini --json
```

Models must return a JSON list of claims inside a `claims` object field. Each needs a retrieved ID and a verbatim supporting excerpt. Unrecognized IDs, missing quotes or invalid JSON suppress the whole answer. The app checks the origin of a quote. Read it to judge whether the claim follows. A weak lexical match can stop generation early, with false positives and misses documented in the evaluation.

### Automation

`--json` requires `--question`. A result includes `mode`, `retriever`, `status`, `answer`, `evidence`, `passages`, `unmatched_terms`, `question` and `message`. Diagnostics go to stderr. `--top-k` accepts 1–20. The single-question CLI exits 0 for `passages`, `answered` or `insufficient_evidence`, 1 for `provider_error` or `invalid_evidence` with fallback passages, and 2 for bad arguments or unusable input.

## Hosting

For Streamlit Community Cloud, select this repository, the branch containing the app and `app.py` with Python 3.12. Keep only public examples in `documents/`. Start without secrets, then test upload, clearing and the two example questions. The hosting server receives uploads, including in search mode. Restrict access before adding credentials or handling private data. An Ollama process on your laptop is not available to a remote host.

## Development

Run from the repository root with the virtual environment active.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
ruff check .
ruff format --check .
```

The GitHub Actions workflow runs these offline checks on Python 3.12 after installation. Run `python scripts/demo.py` with Chrome installed for a separate browser smoke test that refreshes the screenshot using a temporary profile. No browser is needed by pytest.

To update the pinned dependencies, edit the `.in` files and regenerate both lists with [uv](https://docs.astral.sh/uv/).

```sh
uv pip compile requirements.in --python-version 3.12 --universal --no-annotate --no-header -o requirements.txt
uv pip compile requirements-dev.in --python-version 3.12 --universal --no-annotate --no-header -o requirements-dev.txt
```
