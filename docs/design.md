# OrbitDocs: design notes

Status: approved 30 November 2026, before the build, and updated afterwards to match what was
built. It was built in thirteen checkpoints (section 11). To run it, see the README.

## 1. What this is, and why

OrbitDocs answers questions about eight English NASA CubeSat documents. The question can be in
English or in another language, and the answer comes back in the language of the question. Every
answer carries document and page citations, and a click on a citation shows the PDF page with the
cited passage highlighted. If the documents do not contain
the answer, it says so instead of guessing.

The point of the project is to **show how a RAG system is built**: each stage
is small enough to read in one sitting, and the README explains why the stage exists. It is
not a benchmark, a comparison of models, or a product.

An earlier version of the project grew to about 8,300 lines of source, an evaluation harness, three
embedders, a translate-back step and a paid-API budget system. That is more than one person can
explain line by line, and the free-stack constraint removed the reason for much of it. This version
starts over with an aim of roughly 2,000 lines of source. The result is about 3,100 lines, above
the aim: it guided what to leave out, and was never a limit.

## 2. Goals, non-goals, anti-goals

Goals
- Multilingual by design: ask in English or in another language and get a cited answer in the
  language of the question. No language list exists anywhere in the code, and no single language
  (Arabic included) is a focus. Which languages work well depends on the two retrieval models and
  the local model, and the README says that. The test languages are English, French, Spanish and German; every
  other language is untested.
- Retrieval from a real vector database, with a reranking stage.
- Cited passages open in a PDF page preview with the passage highlighted; any of the eight
  documents can also be opened and paged through.
- Abstain when the evidence is weak.
- Runs on an ordinary computer with no paid service and no account.
- One command builds the index, one command starts the app.

Non-goals
- No benchmarks, no model or embedder comparisons, no ablations, no golden question set.
- No figure indexing or image descriptions (they need a vision model).
- No uploading of documents; the corpus is a list in `config/corpus.toml`.
- No tested support for documents written in other languages. The eight documents are English, so
  "multilingual" here means questions and answers in many languages over English sources. The
  manifest has a `language` field per document so the design does not rule it out.
- No conversation memory: each question stands alone.
- No translation step, no claim-checking model call, no cost or budget tracking.
- No hosted deployment, no login. The server listens on `127.0.0.1` only.

Anti-goals (a failure even if the code runs)
- A README or landing page that claims quality nobody measured.
- A codebase its author cannot walk someone through.
- Silent failure: a failed check never hides an answer, it shows a visible warning.

## 3. Constraints

- Free stack. Embedding, reranking and answer writing all run locally.
- Python 3.11 or newer; developed on Windows.
- The model that writes answers runs in Ollama. The plan left the default model open until the
  hardware was known; it is `gemma3:4b` (3.3 GB, runs on a CPU), chosen on 2 December.
- The PDFs (about 30 MB) are not committed: most are NASA publications whose manifest entries
  say "verify reuse terms before redistributing". The manifest lists each source URL instead.
- The embedding and reranking models download from Hugging Face on first run (a few GB; check the
  model cards).

## 4. Approaches considered

**Answer language.**
(a) Write an English answer, check it, translate it back. This was the earlier version. Its checks
compared English answer words to English passages, so it needed the translate step. Rejected:
one more model call, and the checks were tied to the old code.
(b) Write the answer straight in the question's language in one call, checked by tests that do
not depend on language. **Chosen.** Its risk: a small local model writes some languages less well than others. That is
unmeasured and the README says so.

**Retrieval across languages.**
(a) Translate the question to English, then search with keywords. Rejected: translation loses
acronyms and numbers, and keyword search cannot match a question in another language to an English
passage.
(b) One multilingual embedding model puts all languages in one vector space, so no translation
is needed. **Chosen.** BGE-M3's authors describe it as covering more than 100 languages
(their claim, from the model card; unverified on this corpus).

**Where the model runs.** Hosted free tiers (Mistral, Gemini, Groq) have quotas that change and
can train on prompts. A local model has none of that and makes no network call. **Local chosen.**
Hosted or OpenAI use stays a three-line configuration change (section 6.7).

**PDF preview.**
(a) PDF.js in the browser: needs a JavaScript viewer, and matching the passage to its text layer
still has to be solved.
(b) The server renders a page image and the passage's coordinates; the browser overlays
rectangles. **Chosen.** PyMuPDF already gives page images and word coordinates, so
the browser stays plain JavaScript.

## 5. Architecture

<p align="center">
  <img src="media/architecture.svg" alt="OrbitDocs architecture. Once, orbitdocs build extracts text, tables and page numbers from the 8 PDFs, chunks them, embeds the chunks with BGE-M3 and stores them in a local Qdrant index. For each question in any language, the question is embedded with BGE-M3, the index returns the top 20 passages, and bge-reranker-v2-m3 reranks them and keeps 5. If the best score is not above the evidence floor, the program abstains in the language of the question. Otherwise a local model writes an answer with C1 style markers, the markers and numbers are checked, the answer is shown with page citations, and the page preview opens with the passage highlighted." width="900">
</p>

Language is handled at the edges only: the knowledge base is English, the multilingual embedder
maps a question in any language it supports into the same space, and the model is told to answer
in the language of the question. There is no language detector and no language list.

## 6. The parts

### 6.1 Corpus manifest
`config/corpus.toml`: one table per document with `id`, `title`, `short_title`, `file`,
`language` (default `en`), `source_url` (where known), `license` note, and `skip_pages` (covers,
contents, drawings). Nothing
else document-specific. All eight documents have a source URL (for the 2026 State-of-the-Art
report, the page to download the PDF from).

### 6.2 Ingestion (`ingest/`)
- PyMuPDF extracts text blocks with font sizes and page numbers; `find_tables()` extracts tables.
- Running headers and footers: a line that repeats in the top or bottom band of more than half of a
  document's pages is dropped. Dot-leader lines (contents pages) are dropped. No per-document
  regular expressions.
- Headings: text noticeably larger or bolder than the document's body text starts a section;
  the heading path (for example "CDS > 2.3 Electrical Specifications") is kept with each chunk.
- **A chunk never crosses a page.** A paragraph that continues on the next page becomes two
  chunks. This keeps one page per citation and one page per highlight.
- Chunk size: 300 to 1,500 characters. Paragraphs are packed up to the maximum; a long
  paragraph splits at sentence boundaries with 150 characters of overlap; a short section merges
  into the next one. The 1,500 cap keeps question plus passage within the reranker's input size
 .
- Tables become row groups; each group repeats the caption and header row.
- Chunk fields: `id` (stable hash of document, page and position), `doc_id`, `page`
  (PDF page, 1-based), `heading`, `kind` (text or table), `language` (from the manifest), `text`.
- The heading path is added to the text that is **embedded**, not to the text that is shown.
- Validation and observability: a document that fails to open is reported and skipped, the
  rest continue. A non-skipped page with almost no text is flagged as possibly scanned.
  Exact-duplicate chunk text is dropped and counted. `orbitdocs build` prints, per document,
  pages read, pages skipped, chunks, tables, duplicates dropped and chunk length (min, median, max),
  and writes the same to `data/processed/ingest_report.json`.
- Known limitation from the earlier version, not re-checked: check-mark matrix tables lose their columns.
- Printed page numbers (the number on the page, which can differ from the PDF page) are not
  used. Citations show the PDF page, which is what the preview shows.

### 6.3 Embedding and storage (`embed.py`, `store.py`)
- Embedder: `BAAI/bge-m3`, dense vectors only, 1,024 dimensions, run locally through
  sentence-transformers. Documents and questions use the same model.
- Store: Qdrant in local folder mode (`data/index/`), one collection, cosine distance, the chunk
  as payload. Point ids derive from chunk ids, so rebuilding is idempotent.
- The store records the embedder name and a fingerprint of the chunks. It refuses to search an
  index built from a different model or different chunks, because the neighbours would be
  meaningless.
- Local folder mode allows one process at a time. The README says so; the CLI gives a clear
  message if the server holds the index.

### 6.4 Retrieval (`retrieve.py`)
- Embed the question, search the top 20 by cosine similarity. An optional `doc_ids` filter
  limits the search to chosen documents (the Ask page has a document selector).
- Rerank the 20 with `BAAI/bge-reranker-v2-m3`, a cross-encoder that reads the question and
  passage together; keep the best 5. Depths (20 and 5) are settings.
- The reranker is here for two reasons: it orders candidates more carefully than comparing
  stored vectors, and its top score drives the abstain decision. No measurement here shows
  how much it improves results, and the README says so.
- `orbitdocs search "question"` runs retrieval only and prints ranks and scores. When an answer
  is bad, this shows whether retrieval or generation failed, and needs no model.

### 6.5 Abstention: two layers
1. **Evidence floor, before the model.** If the best reranker score is below a floor (a setting),
   the system abstains and returns the closest passages. The one-line message is written in the
   question's language by a very short model call (the question plus an instruction, no passages),
   with a fixed English message as the fallback when the model is not reachable. The floor (default 0.10) is an **uncalibrated placeholder**: it was not measured against
   real in-scope and out-of-scope questions, and the README says so.
2. **The model's own refusal.** The reply schema has `abstain: true` for cases where passages look
   related but do not contain the answer.

### 6.6 Generation and checks (`generate/`)
- One call per question. The prompt sends the 5 passages numbered `[C1]` to `[C5]` with document
  and page, and the instruction to reply in the language of the question. Fixed instructions: use only the
  passages; cite after every sentence; copy numbers and units exactly; when passages disagree,
  report both with citations; answer only the part the passages cover.
- The reply must be JSON `{abstain: bool, answer: str}`. If it does not parse, the gateway retries
  once, telling the model what was wrong; if that fails too, the user gets a search-only
  result (the closest passages, no answer) with a banner.
- Checks that do not depend on language, run on every answer:
  1. every `[Cn]` marker refers to a passage that was sent;
  2. every sentence has a marker, except lead-ins ending in a colon, list numbering and "not in the
     sources" statements;
  3. every number in the answer appears in a cited passage or in the document title shown with it
     (for example "Rev 14.1"), after normalising digits (any Unicode decimal digit, for example Arabic-Indic or
     Devanagari, plus decimal commas, Arabic decimal separators and thousands separators). Citation markers and list numbering are not
     counted as numbers.
- A failed check never hides the answer; it adds a visible "check against the sources" warning.
- Page labels in the output come from stored chunk metadata, never from the model.

### 6.7 Model provider (`generate/llm.py`)
One client using the OpenAI Python SDK, which Ollama's local server also speaks. Three
settings choose the provider: `ORBITDOCS_LLM_BASE_URL` (default `http://localhost:11434/v1`),
`ORBITDOCS_LLM_MODEL`, `ORBITDOCS_LLM_API_KEY` (a placeholder for Ollama). Pointing them at OpenAI
or another service that offers the same interface needs no code change. Only the local default is
supported and tested.

### 6.8 Preview and highlighting (`highlight.py`, `api.py`, `web/`)
- `GET /api/documents` lists the eight documents (id, title, page count).
- `GET /api/documents/{id}/pages/{n}.png` renders a page with PyMuPDF and caches it under `data/cache/`.
  The id must be in the manifest and `n` within range; no filename ever comes from the request.
- `GET /api/passages/{chunk_id}/highlight` returns the page and rectangles as fractions of the page
  size. The passage's words are aligned in order with the page's words (`difflib.SequenceMatcher`),
  runs shorter than two words are ignored as chance, and matched words merge into one rectangle per
  line or table cell. The browser draws the rectangles over the image, so it works at any size.
- Passage-level highlighting only. The finer sentence-level layer of the earlier version is left out.
- Limits: it follows the PDF's text layer; a scanned PDF without text could not be highlighted.
- The viewer is one web component used twice: opened from a citation (at the page, with the
  highlight) and opened from the library (page 1, with previous and next).

### 6.9 Interfaces
- CLI (Typer): `build`, `ask`, `search`, `serve`, `doctor`. `doctor` checks that the PDFs are in
  place, the index exists, Ollama answers and the configured model is pulled, and prints a fix for
  anything missing.
- API (FastAPI): `POST /api/ask` (question, optional `doc_ids`) returns the answer,
  abstained flag, warnings and citations; `POST /api/search` (same inputs) returns the ranked
  passages with scores and no answer; the document and highlight endpoints above. The
  same `RAGService` serves the CLI, the API and the tests.
- Web: the landing page plus an Ask page and a document viewer, plain JavaScript modules in the
  same style, no framework. Text direction follows the content (`dir="auto"`), so right-to-left languages display correctly.
  Citation chips open the viewer. If the model is unreachable, the page shows the closest passages and the page preview instead of an answer.
- Settings come from environment variables with the `ORBITDOCS_` prefix plus `.env.example`; no
  value is hard-coded in code.

### 6.10 Stack
PyMuPDF (extraction, page images, word coordinates), sentence-transformers (BGE-M3 and the
reranker), qdrant-client (local folder mode), the OpenAI Python SDK (pointed at Ollama), FastAPI
with uvicorn, Typer, pytest, ruff and mypy. Type hints throughout.

## 7. Repository layout

```
orbitdocs/
  README.md            what it is, quick start, how each stage works and why, limits
  LICENSE              MIT
  pyproject.toml       dependencies, ruff, mypy, pytest
  .env.example
  .github/workflows/   CI: lint, types and tests on every push
  config/corpus.toml
  docs/design.md       this document
  docs/media/          the images used in the README
  data/                raw PDFs, processed chunks, index, cache (all git-ignored)
  src/orbitdocs/
    settings.py  corpus.py  types.py
    ingest/      extract.py  chunk.py  report.py
    embed.py  store.py  retrieve.py
    generate/    prompt.py  llm.py  check.py
    pipeline.py  highlight.py  api.py  cli.py
  web/                 landing page, ask page, viewer
  scripts/smoke.py     a handful of example questions in different languages, run on the real models
  tests/
```

Each module has one job and a short docstring saying what the stage does and why.

## 8. Testing

All tests run offline, with no model downloads.
- Unit tests: chunking (on a small PDF built inside the tests), duplicate and header removal,
  number normalisation (including non-Latin digits), marker and number checks, the evidence floor, highlight
  alignment on the same small PDF.
- Pipeline test: the whole `ask()` flow with a hashing embedder, an in-memory Qdrant and a fake
  model, with questions in English, French, Spanish and German.
- API tests with FastAPI's test client, including a request for a page or document that does not exist.
- Corpus tests on the real PDFs (skipped when the PDFs are absent): page counts, CDS clause 2.2.5
  on page 12, no dot-leader or control characters in chunks, and every passage of 50 characters or
  more located on its page for highlighting.
- `scripts/smoke.py` runs eight example questions on the real models: in each of English, French,
  Spanish and German, one question the documents answer (checked against the PDF) and one they do
  not (checked absent, which should abstain). It prints answers and citations for a person to read.
  The Spanish and German wording has not been reviewed by a native speaker. It is not scored and
  not a benchmark.
- Because nothing is benchmarked, the README states plainly: no retrieval or answer quality
  numbers, and no claim about how well any particular language works. What it can claim is the design, the tests that pass and
  the example output.

## 9. What is verified and what is not

The README lists what is checked and what is not, and how to repeat each check. In short, these are
not verified: cross-language retrieval quality of BGE-M3 on this corpus; how well the local model
writes French, Spanish and German; questions in non-Latin scripts or right-to-left languages end to
end (the four test languages are all left-to-right Latin script, and only the digit-normalisation
function is unit tested for other scripts); how reliably the chosen Ollama model returns the JSON
reply the program reads; and the calibration of the evidence floor.

## 10. Tunable values

The starting values of the settings were chosen by hand and are not tuned: the evidence floor, the
search and rerank depths, the chunk sizes, and the prompt-size estimate (2 characters per token,
measured at 2.30 on English with `gemma3:4b`). Each is an `ORBITDOCS_*` setting listed, with its
default, in `.env.example`.

## 11. How this was built

In thirteen checkpoints, each a small, tested change committed on its own: design and skeleton;
vendored three.js and the landing page; manifest and settings; PDF extraction; chunking and the
build report; embedding and the Qdrant index; retrieval with reranking; the prompt, model client and
answer checks; the ask pipeline; the API; the ask page and document viewer; then the README, licence,
CI and smoke script. The git history shows them in order. It was implemented with Claude
(Anthropic) as a coding assistant, test first, and each checkpoint was reviewed and committed by
the author.
