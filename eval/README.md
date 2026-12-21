# Retrieval evaluation

Run `python evaluate.py` for a local comparison or `python evaluate.py --json` for machine-readable output. No model runs by default. The evaluation uses an explicit file list. Extra files in the search folder are excluded.

The [27 cases](questions.jsonl) label exact answer spans in the source. A hit requires every expected span to appear in the union of the first one or three passages from the named source. Unsupported cases are counted separately. The diagnostic set reuses 12 answerable and 6 unsupported questions from the initial review. The held-out set adds two similar documents, 6 new answerable questions and 3 unsupported ones.

## One reference run

Windows AMD64, Python 3.12.16, scikit-learn 1.10.0. Chunks target 500 characters with 100 overlap. Times are milliseconds on one machine, with retrieval timed separately from provider calls. These small samples do not establish a general speed or accuracy ranking.

| Set | Method | All spans at 1 | All spans at 3 | Unsupported with passages | Build ms | Median search ms |
|---|---|---:|---:|---:|---:|---:|
| Diagnostic | Word TF-IDF | 9/12 | 10/12 | 4/6 | 84.15 | 2.68 |
| Diagnostic | Character | 9/12 | 12/12 | 6/6 | 23.23 | 2.63 |
| Diagnostic | LSA | 5/12 | 10/12 | 4/6 | 45.30 | 4.01 |
| Diagnostic | Hybrid | 8/12 | 11/12 | 6/6 | 38.68 | 6.24 |
| Held-out | Word TF-IDF | 5/6 | 5/6 | 3/3 | 7.64 | 1.82 |
| Held-out | Character | 5/6 | 5/6 | 3/3 | 19.75 | 1.88 |
| Held-out | LSA | 5/6 | 5/6 | 3/3 | 9.07 | 2.72 |
| Held-out | Hybrid | 5/6 | 5/6 | 3/3 | 26.58 | 3.28 |

Corpus fingerprints were `ed2f18f7c8db` and `ebe34089c06d`. The default uses English stop words, sublinear term frequency and normalized TF-IDF. Character mode uses within-word n-grams of length 3–5. Latent semantic analysis (LSA) projects the local term matrix with truncated SVD. On a single passage it uses the lexical score. Hybrid combines 55% word, 30% character and 15% LSA similarity. There is no external embedding download.

Character retrieval found Q11 and Q12 in the first three passages. Hybrid recovered Q12. All methods missed Q23. The diagnostic gain did not carry over to the separate set, so word TF-IDF remains the default.

## Evidence versus answers

A query with no hits, or at least two missing content words and at most one word in the vocabulary, triggers the insufficient-evidence message. This catches the Windows installation question. It flagged five of six unsupported diagnostic cases but also declined Q11 and Q12 despite the character retriever finding relevant passages. It flagged none of three unsupported held-out questions. A related passage is still shown when available. This heuristic cannot establish answerability.

The [three hand-labeled examples](citation_examples.json) deliberately include a wrong date paired with a real quote. All three quotes are present. Only two support their claims. This fixture tests the limit of citation checks and is independent of any live model.

For a separate end-to-end run use `python evaluate.py --backend ollama --json`, or explicitly select Gemini to send the example queries and passages to Google. Up to 108 generation calls may be made. Review provider costs first. The report lists unsupported questions answered, failures and per-question claim/quote pairs. Inspect the pairs for factual support independently. The offline result leaves the generated-answer count null. No live model accuracy is inferred.
