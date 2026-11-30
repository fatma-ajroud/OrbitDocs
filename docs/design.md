# OrbitDocs: design

Status: approved 2026-11-30. This replaces the earlier build, which stays untouched in
`C:\side_gigs\RAG` as a backup. It is built in thirteen checkpoints (section 12).

Marking: **[Faty]** is something Faty decided. **[call]** is a decision I made and she can reverse.

## 1. What this is, and why

OrbitDocs answers questions about eight English NASA CubeSat documents. The question can be in
English or in another language, and the answer comes back in the language of the question. Every
answer carries document and page citations, and a click on a citation shows the PDF page with the
cited passage highlighted. If the documents do not contain
the answer, it says so instead of guessing.

The point of the project is to **show that Faty understands how a RAG system is built**: each stage
is small enough to read in one sitting, and the README explains why the stage exists. It is
not a benchmark, a comparison of models, or a product. **[Faty]**

The first build grew to about 8,300 lines of source, an evaluation harness, three embedders, a
translate-back step and a paid-API budget system. That is more than one person can explain line
by line, and the free-stack constraint removed the reason for much of it. This version starts
over with a target of roughly 2,000 lines of source (an aim, not a promise). **[call]**

## 2. Goals, non-goals, anti-goals

Goals
- Multilingual by design: ask in English or in another language and get a cited answer in the
  language of the question. No language list exists anywhere in the code, and no single language
  (Arabic included) is a focus. Which languages work well depends on the two retrieval models and
  the local model, and the README says that. The test languages are English, French, Spanish and German; every
  other language is untested. **[Faty]**
- Retrieval from a real vector database, with a reranking stage. **[Faty]**
- Cited passages open in a PDF page preview with the passage highlighted; any of the eight
  documents can also be opened and paged through. **[Faty]**
- Abstain when the evidence is weak.
- Runs on Faty's computer with no paid service and no account. **[Faty]**
- One command builds the index, one command starts the app.

Non-goals
- No benchmarks, no model or embedder comparisons, no ablations, no golden question set. **[Faty]**
- No figure indexing or image descriptions (they need a vision model).
- No uploading of documents; the corpus is a list in `config/corpus.toml`.
- No tested support for documents written in other languages. The eight documents are English, so
  "multilingual" here means questions and answers in many languages over English sources. The
  manifest has a `language` field per document so the design does not rule it out. **[call]**
- No conversation memory: each question stands alone.
- No translation step, no claim-checking model call, no cost or budget tracking.
- No hosted deployment, no login. The server listens on `127.0.0.1` only. **[Faty: local for now]**

Anti-goals (a failure even if the code runs)
- A README or landing page that claims quality nobody measured.
- A codebase Faty cannot walk someone through.
- Silent failure: a failed check never hides an answer, it shows a visible warning.

## 3. Constraints

- Free stack. Embedding, reranking and answer writing all run locally. **[Faty]**
- Python 3.11, Windows 11 development machine, project folder `C:\Users\fatma\orbitdocs`. **[Faty]**
- The model that writes answers runs in Ollama (already installed, with `qwen3`, `gemma3`,
  `qwen2.5` and `llama3.2` pulled). The default model and size are **open** until Faty's
  hardware is known (section 10).
- Faty makes every git commit. Nothing is committed or pushed for her. `.env` is never read or printed.
- The PDFs (about 30 MB) are not committed: most are NASA publications whose manifest entries
  say "verify reuse terms before redistributing". The manifest lists each source URL instead.
- The embedding and reranking models download from Hugging Face on first run (a few GB; check the
  model cards).

## 4. Approaches considered

**Answer language.**
(a) Write an English answer, check it, translate it back. This was the first build. Its checks
compared English answer words to English passages, so it needed the translate step. Rejected:
one more model call, and the checks were tied to the old code.
(b) Write the answer straight in the question's language in one call, checked by tests that do
not depend on language. **Chosen. [call]** Its risk: a small local model writes some languages less well than others. That is
unmeasured and the README says so.

**Retrieval across languages.**
(a) Translate the question to English, then search with keywords. Rejected: translation loses
acronyms and numbers, and keyword search cannot match a question in another language to an English
passage.
(b) One multilingual embedding model puts all languages in one vector space, so no translation
is needed. **Chosen. [call]** BGE-M3's authors describe it as covering more than 100 languages
(their claim; the builder confirms it on the model card, and it is unverified on this corpus).

**Where the model runs.** Hosted free tiers (Mistral, Gemini, Groq) have quotas that change and
can train on prompts. A local model has none of that and makes no network call. **Local chosen. [Faty]**
Hosted or OpenAI use stays a three-line configuration change (section 6.7).

**PDF preview.**
(a) PDF.js in the browser: needs a JavaScript viewer, and matching the passage to its text layer
still has to be solved.
(b) The server renders a page image and the passage's coordinates; the browser overlays
rectangles. **Chosen. [call]** PyMuPDF already gives page images and word coordinates, so
the browser stays plain JavaScript.

## 5. Architecture

```mermaid
flowchart LR
  subgraph Build["orbitdocs build (once)"]
    PDF[8 PDFs] --> X[Extract text, tables, page numbers]
    X --> C[Chunk]
    C --> E[Embed: BGE-M3]
    E --> Q[(Qdrant, local folder)]
  end
  subgraph Ask["Each question"]
    U[Question in any language] --> QE[Embed question]
    QE --> S[Search top 20]
    Q --> S
    S --> R[Rerank: bge-reranker-v2-m3, keep 5]
    R --> G{Best score above floor?}
    G -- no --> N[Abstain, in the question's language]
    G -- yes --> A[Local model writes answer with C1.. markers]
    A --> K[Check markers and numbers]
    K --> O[Answer + page citations]
    O --> P[Open page preview with highlight]
  end
```

Language is handled at the edges only: the knowledge base is English, the multilingual embedder
maps a question in any language it supports into the same space, and the model is told to answer
in the language of the question. There is no language detector and no language list.

## 6. The parts

### 6.1 Corpus manifest
`config/corpus.toml`: one table per document with `id`, `title`, `short_title`, `file`,
`language` (default `en`), `source_url` (where known), `license` note, and `skip_pages` (covers,
contents, drawings). Nothing
else document-specific. The old file is the starting point; three documents (Proposer's Guide,
Lessons Learned, JSpOC) have no source URL yet. **[call]**

### 6.2 Ingestion (`ingest/`)
- PyMuPDF extracts text blocks with font sizes and page numbers; `find_tables()` extracts tables.
- Running headers and footers: a line that repeats in the top or bottom band of more than half of a
  document's pages is dropped. Dot-leader lines (contents pages) are dropped. No per-document
  regular expressions. **[call]**
- Headings: text noticeably larger or bolder than the document's body text starts a section;
  the heading path (for example "CDS > 2.3 Electrical Specifications") is kept with each chunk.
- **A chunk never crosses a page.** A paragraph that continues on the next page becomes two
  chunks. This keeps one page per citation and one page per highlight. **[call]**
- Chunk size: 300 to 1,500 characters. Paragraphs are packed up to the maximum; a long
  paragraph splits at sentence boundaries with 150 characters of overlap; a short section merges
  into the next one. The 1,500 cap keeps question plus passage within the reranker's input size
  (the builder confirms that model's limit and sets it explicitly).
- Tables become row groups; each group repeats the caption and header row.
- Chunk fields: `id` (stable hash of document, page and position), `doc_id`, `page`
  (PDF page, 1-based), `heading`, `kind` (text or table), `language` (from the manifest), `text`.
- The heading path is added to the text that is **embedded**, not to the text that is shown.
- Validation and observability: a document that fails to open is reported and skipped, the
  rest continue. A non-skipped page with almost no text is flagged as possibly scanned.
  Exact-duplicate chunk text is dropped and counted. `orbitdocs build` prints, per document,
  pages read, pages skipped, chunks, tables, duplicates dropped and chunk length (min, median, max),
  and writes the same to `data/processed/ingest_report.json`.
- Known limitation, stated in the README: check-mark matrix tables lose their columns.
- Printed page numbers (the number on the page, which can differ from the PDF page) are not
  used. Citations show the PDF page, which is what the preview shows. **[call]**

### 6.3 Embedding and storage (`embed.py`, `store.py`)
- Embedder: `BAAI/bge-m3`, dense vectors only, 1,024 dimensions, run locally through
  sentence-transformers. Documents and questions use the same model. **[call]**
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
   with a fixed English message as the fallback when the model is not reachable. The floor is an **uncalibrated default**, chosen by hand with a few in-scope
   and out-of-scope questions, and the README says it is uncalibrated.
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
supported and tested. **[call]**

### 6.8 Preview and highlighting (`highlight.py`, `api.py`, `web/`)
- `GET /api/documents` lists the eight documents (id, title, page count).
- `GET /api/documents/{id}/pages/{n}.png` renders a page with PyMuPDF and caches it under `data/cache/`.
  The id must be in the manifest and `n` within range; no filename ever comes from the request.
- `GET /api/passages/{chunk_id}/highlight` returns the page and rectangles as fractions of the page
  size. The passage's words are aligned in order with the page's words (`difflib.SequenceMatcher`),
  runs shorter than two words are ignored as chance, and matched words merge into one rectangle per
  line or table cell. The browser draws the rectangles over the image, so it works at any size.
- Passage-level highlighting only. The finer sentence-level layer of the first build is left out. **[call]**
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
- Web: the finished landing page (unchanged) plus an Ask page and a document viewer, plain
  JavaScript modules in the same style, no framework. Text direction follows the content (`dir="auto"`), so right-to-left languages display correctly.
  Citation chips open the viewer. Without a running model the page still offers search and preview.
- Settings come from environment variables with the `ORBITDOCS_` prefix plus `.env.example`; no
  value is hard-coded in code.

### 6.10 Stack **[call]**
PyMuPDF (extraction, page images, word coordinates), sentence-transformers (BGE-M3 and the
reranker), qdrant-client (local folder mode), the OpenAI Python SDK (pointed at Ollama), FastAPI
with uvicorn, Typer, pytest, ruff and mypy. Type hints throughout.

## 7. Repository layout

```
orbitdocs/
  README.md            what it is, quick start, one section per stage with the why, limits
  pyproject.toml       dependencies, ruff, mypy, pytest
  .env.example
  config/corpus.toml
  docs/design.md       this document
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
  on page 12, no dot-leader or control characters in chunks.
- `scripts/smoke.py` runs eight example questions on the real models: in each of English, French,
  Spanish and German, one question the documents answer (checked against the PDF) and one they do
  not (checked absent, which should abstain). It prints answers and citations for Faty to read.
  The Spanish and German wording is written by me and not reviewed by a native speaker; Faty can
  review the French. It is not scored and not a benchmark.
- Because nothing is benchmarked, the README states plainly: no retrieval or answer quality
  numbers, and no claim about how well any particular language works. What it can claim is the design, the tests that pass and
  the example output.

## 9. What is verified and what is not (to keep honest)

At design time, nothing here is verified on Faty's machine. In particular unverified:
cross-language retrieval quality of BGE-M3 on this corpus, how long the index build and each
question take on her computer, the local model's writing in French, Spanish and German, questions in non-Latin scripts or
right-to-left languages end to end (the four test languages are all left-to-right Latin script;
only the digit-normalisation function is unit tested for other scripts), whether the chosen
Ollama model returns reliable JSON, and the sentence-transformers loading of the reranker. The
first working build will report which of these held.

## 10. Open, and left to the builder

Open (needs Faty):
- Default Ollama model and size, once her hardware is known (the PowerShell output is pending).
- Source URLs for three documents, or copying the PDFs from `C:\side_gigs\RAG\data\raw`.

Left to the builder: exact heading-detection thresholds, the initial evidence-floor value, the
reranker's maximum input length, how the reranker score is scaled before comparing with the
floor, the exact wording of the fixed prompts and abstain messages, and the web page layout
within the style of the landing page.

## 11. Decisions Faty can reverse

Direct-language answers (6.6), page-bounded chunks (6.2), PDF page numbers only (6.2),
dense-only retrieval (6.3), passage-level highlighting (6.8), the 2,000-line aim (1), no language
detector and a model-written abstain message (6.5, 6.6), the three-setting provider switch (6.7),
the commit plan (12), and the removed figure and verification features (2).

## 12. Delivery: a clean history over one week

The repository history should show the project taking shape over the week of Monday 30 November to
Sunday 6 December, with commits made at planned intervals. **[Faty]**

Rules **[call]**
- Faty makes every commit. I prepare each checkpoint's files and never run `git add`, `git commit`
  or `git push`.
- One checkpoint is one commit: a single coherent change, tests passing, and a message that says
  what and why (prefixes `feat`, `docs`, `test`, `chore`, `fix`).
- Real dates. A commit is made when its checkpoint is actually finished and reviewed, with its real
  timestamp. No backdating, and no squashing the week into one commit. If something breaks on
  Faty's computer, the repair is its own `fix:` commit, which is what an honest history looks like.
- Third-party code (three.js) gets its own commit. PDFs, indexes, caches, `.env` and generated
  files are never committed.
- One checkpoint is built at a time, because most need Faty to run the real models on her computer
  and report back. Before each commit she reads `git diff`, runs `pytest` and the check in the
  table, then commits.

Proposed checkpoints. The order is fixed; the days move if her week does.

| # | Day | Commit message | Check before committing |
|---|-----|----------------|-------------------------|
| 1 | Mon 30 Nov | `docs: add design document and project skeleton` | `git status` shows only skeleton files |
| 2 | Mon 30 Nov | `chore(web): vendor three.js r187` | files and licence notice present |
| 3 | Mon 30 Nov | `feat(web): add animated landing page` | page opens from `python -m http.server` |
| 4 | Tue 1 Dec | `feat(corpus): add manifest and settings` | `pytest` passes |
| 5 | Tue 1 Dec | `feat(ingest): extract text and tables from PDFs` | extraction runs on all eight PDFs |
| 6 | Wed 2 Dec | `feat(ingest): chunk by structure and write build report` | report shows sane chunk counts per document |
| 7 | Wed 2 Dec | `feat(index): embed with BGE-M3 and store in Qdrant` | index builds on her computer |
| 8 | Thu 3 Dec | `feat(retrieve): vector search with reranking and search command` | `orbitdocs search` returns sensible pages |
| 9 | Thu 3 Dec | `feat(generate): grounded prompt, local model client and answer checks` | `pytest`; `orbitdocs doctor` finds Ollama |
| 10 | Fri 4 Dec | `feat: ask pipeline with abstention and ask command` | one in-scope and one out-of-scope question |
| 11 | Fri 4 Dec | `feat(api): document, page image, highlight and ask endpoints` | `orbitdocs serve` answers a request |
| 12 | Sat 5 Dec | `feat(web): add ask page and document viewer` | clicking a citation shows the highlighted page |
| 13 | Sun 6 Dec | `docs: write README and add smoke script` | smoke output read and the README claims match it |
