# Insurance Policy Assistant

A local retrieval-augmented generation (RAG) system for health insurance policy PDFs. Ask a question such as
*"Is maternity covered?"* and get a verdict, the exact clause it comes from, and the page number. Everything
runs on your own computer: a local language model through Ollama, local embeddings, and no cloud calls.

Verdicts: **Covered**, **Not covered**, **Conditional**, **Information** (a factual answer), and
**Not addressed** (the policy text does not answer the question).

> This is a study project, not insurance or legal advice. A local language model can be wrong. Read the
> quoted clause yourself and confirm with your insurer.

## How it works

```
PDF -> ingest -> chunking -> tagging -> indexing (FAISS + BM25) -> retrieval -> answer + checks -> app
```

| Step | File | What it does |
|---|---|---|
| Parse | `src/ingest.py` | Layout-aware parsing with `unstructured` (hi-res + OCR): headings, paragraphs, list items and tables (with their HTML). Drops headers, footers, page numbers and images. |
| Chunk | `src/chunking.py` | Removes text that repeats across pages, keeps only real section headings (shallow numbering such as `4.2.`), groups text under its heading, keeps tables as their own chunks and merges tiny ones. Records which page each part of a chunk came from, so a citation is right even when a chunk runs across a page break. |
| Tag | `src/tagging.py` | The language model labels each chunk by what it is for (coverage, exclusion, waiting period, definition, claim process, premium, optional add-on, general terms, reference list, other), whatever the insurer calls the section. |
| Index | `src/indexing.py` | `bge-small-en-v1.5` embeddings in FAISS, plus BM25 keyword search. BM25 indexes each word and its stem (`BM25_MODE=dual`), so *alcohol* matches *alcoholism*. Flags optional covers. |
| Retrieve | `src/retrieval.py` | Top 20 from each retriever, merged by reciprocal rank fusion. A small boost goes to chunks whose tag fits the question type (coverage questions also look at exclusions). Chunks that continue mid-sentence pull in their neighbour. |
| Answer | `src/qa.py` | The model reads the retrieved clauses and returns JSON: analysis, verdict, explanation and a quote. Code then checks the answer (see below) and retries once if a check fails. |
| App | `src/app.py` | Streamlit chat interface. Uses the bundled sample policy or a PDF you upload. |

### Checks on every answer

- The quote must match the retrieved policy text (at least 90% of its words). The text shown to you is the
  verbatim source text, not the model's version, and the page comes from where the quote was found.
- Every number in the explanation must appear in the retrieved text.
- Coverage verdicts (Covered, Not covered, Conditional) are only allowed on coverage questions.

"Grounded" means the quote is real policy text. It does **not** mean the verdict is right. In the evaluation
below, 5 of 24 answers were grounded but wrong.

## Setup

System tools (pip cannot install these). On macOS:

```bash
brew install tesseract poppler
# install Ollama from https://ollama.com, then:
ollama pull llama3
ollama pull qwen2.5:7b      # optional, used for the model comparison
```

Python (developed and tested on 3.14):

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the embedding model and PDF layout models from Hugging Face.

## Run the app

```bash
streamlit run src/app.py
```

- If `data/index/` exists, it appears as **Sample: Niva Bupa ReAssure 3.0** and works immediately.
- **Add your own policy PDF** processes it on your computer: PDF analysis, then labelling every clause with the
  language model. This is slow for a long policy (expect minutes to tens of minutes). The result is saved in
  `data/policies/<file hash>/` as extracted text and an index, not a copy of the PDF, so opening the same
  file again is instant.
- Pick the answer model in the sidebar. Only `llama3` and `qwen2.5:7b` were evaluated.

## Rebuild the sample index from scratch

Run from `src/`:

```bash
python ingest.py        # data/sample_policy.pdf  -> data/sample_policy_records.json
python chunking.py      # -> data/sample_policy_chunks.json
python tagging.py       # -> data/sample_policy_tagged.json  (resumable; add --retag to redo)
python indexing.py      # -> data/index/
python qa.py "Is dental treatment covered?"     # add --debug to see the retrieved chunks
```

`migrate_pages.py` is a one-off that added page spans to tags created before chunks tracked their pages. A
fresh build does not need it.

## Evaluation

`eval/gold.json` holds 32 questions about the sample policy. Each has a gold verdict, the gold page(s) and a
short evidence phrase, checked against the PDF text.

- **dev** (8 questions): used while building the answer step. Treat as tuned on.
- **test** (24 questions): not used to tune the answer step.

Run from `eval/`:

```bash
python run_eval.py --retrieval-only --split all --tag dual     # retrieval only, no model, seconds
python run_eval.py --split test --tag dual                     # default model (llama3)
python run_eval.py --split test --model qwen2.5:7b --tag dual
python rank_debug.py t13                                       # where do the right clauses rank?
```

Test split, 24 questions (a full run takes about 8 seconds per question on a MacBook Air):

| | Llama3 | Qwen2.5 7B |
|---|---|---|
| Verdict accuracy (exact) | 19/24 (79%) | 18/24 (75%) |
| Strict (right verdict, grounded, quote from the right page) | 18/24 (75%) | 17/24 (71%) |
| Grounded | 23/24 | 23/24 |
| Grounded but wrong verdict | 5/24 | 5/24 |

By gold verdict:

| Gold verdict | Llama3 | Qwen2.5 7B |
|---|---|---|
| Covered | 3/4 | 3/4 |
| Not covered | 7/7 | 7/7 |
| Conditional | 3/5 | 1/5 |
| Information | 4/5 | 4/5 |
| Not addressed | 2/3 | 3/3 |

Retrieval: the right clause was in the model's context for 20/21 test questions and 27/28 overall (the 4
questions whose answer is not in the policy are excluded). Llama3 on the dev split: 7/8 verdicts correct, 6/8
strict.

How to read these numbers:

- With 24 questions, a 95% interval around 79% is roughly 60-90%, and the two models differ by one
  question. They are not meaningfully different.
- The retrieval mode (`BM25_MODE`) was chosen after seeing the test results, so test retrieval numbers are
  somewhat optimistic. Comparison on the 28 answerable questions (clause in the model's context):
  original 27, stemming only 25, plain 27, dual 27. `dual` was kept because it handles word variants.
- Some labels are debatable (for example home-care treatment and the Pune hospital question). Results use the
  original labels.

## Known limitations

- **Tables.** A table is flattened into one jumbled chunk with a weak embedding. "Does the policy cover robotic
  surgery?" fails because the right table chunk is never retrieved, and Llama3 then confidently answers
  "Not covered".
- **Conditional verdicts are weak.** An exclusion with an exception, or a waiting period, often collapses to
  "Not covered" or "Covered", especially with Qwen.
- **Grounded is not correct.** Always read the quoted clause.
- **Parsing.** Side callouts such as "Simplified for you" get mixed into sentences (for example the free-look
  clause on p.35), so a quote can look garbled even though it is the real extracted text.
- **One policy.** Evaluation used a single policy. Other insurers' layouts are untested.
- **Slow uploads.** A new policy is parsed and labelled clause by clause with a local model.

## Ideas for future work

- Fresh test questions and policies from other insurers.
- Table-aware retrieval (index table rows separately, or add a short generated description of each table).
- Keep each retriever's top hit in the final results, so a strong match in only one retriever is not lost.
- Few-shot examples for Conditional verdicts, and larger models.
- Clean up side callouts during parsing.

## Project structure

```
insurance-rag/
├── data/
│   ├── sample_policy.pdf
│   ├── sample_policy_records.json, _chunks.json, _tagged.json
│   ├── index/                  # pre-built sample index (embeddings.npy, chunks.json)
│   └── policies/               # created by the app for uploaded PDFs
├── src/
│   ├── ingest.py  chunking.py  tagging.py  indexing.py  retrieval.py  qa.py
│   ├── app.py                  # Streamlit app
│   └── migrate_pages.py        # one-off migration
├── eval/
│   ├── gold.json  run_eval.py  rank_debug.py
│   └── results_*.json          # saved evaluation runs
├── requirements-lock.txt
└── README.md
```