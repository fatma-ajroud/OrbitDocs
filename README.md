<h1 align="center">OrbitDocs</h1>

<p align="center"><strong>Ask questions about CubeSat documents in your own language, and see the answer on the page it came from.</strong></p>

<p align="center">
  <img alt="Python 3.11 or newer" src="https://img.shields.io/badge/python-3.11%2B-3776ab">
  <img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-2ea44f">
  <img alt="Runs on your computer, no paid APIs" src="https://img.shields.io/badge/runs%20on%20your%20computer-no%20paid%20APIs-2f6fed">
</p>
<!-- After the first push, add the CI badge here (replace OWNER/REPO):
[![CI](https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/REPO/actions/workflows/ci.yml) -->

<p align="center">
  <img src="docs/media/landing-hero.png" alt="The OrbitDocs start page: the headline 'Ask the CubeSat documents.' beside a 3D CubeSat" width="860">
</p>

OrbitDocs is a small question-answering tool (retrieval-augmented generation, or RAG) over eight NASA CubeSat documents. You ask a question in English, French, Spanish or German. It finds the relevant passages, writes a short answer with a language model running on your computer, and cites the document and page behind every claim. Click a citation and the real PDF page opens with the passage highlighted. If the documents do not answer the question, it says so instead of guessing.

Everything runs locally and costs nothing: no API keys, no cloud service.

<p align="center">
  <img src="docs/media/answer.png" alt="The ask page: a question about the maximum mass of a 1U CubeSat, an answer with page citations, and the cited PDF page opened with the passage highlighted" width="860">
</p>
<p align="center"><em>A real answer from <code>gemma3:4b</code>, with the first citation opened on its PDF page.</em></p>

**On this page:** [What it does](#what-it-does) · [Quick start](#quick-start) · [How it works](#how-it-works) · [What is and is not verified](#what-is-and-is-not-verified) · [Configuration](#configuration) · [Development](#development) · [Project layout](#project-layout) · [The documents](#the-documents)

## What it does

- **Cites its sources.** Every sentence of an answer ends in a marker such as `[C1]` that points to a document and a page.
- **Shows the evidence.** A citation opens the PDF page as an image with the passage marked, so you can check the answer yourself.
- **Says "the documents do not answer this".** When no passage is close enough to the question, it refuses and lists the closest passages. The refusal is meant to be in the language of the question; with a 4B model it is sometimes in English (see below).
- **Checks its own answer where that is cheap.** It flags a marker that does not exist, a sentence with no citation, and a number that appears in none of the sources.
- **Works across languages.** The documents are English. A multilingual embedding model puts a French, Spanish or German question next to the English passage that answers it, and the model is told to reply in the language of the question. How well a 4B model obeys that is listed under "Not verified".
- **Stays free and local.** Ollama runs the language model, two open models from Hugging Face run the search, and the index is a folder on disk.

<p align="center">
  <img src="docs/media/page-preview.png" alt="The page viewer showing page 12 of the CubeSat Design Specification, Rev. 14.1, with the passage on rail requirements highlighted" width="520"><br>
  <sub>The page viewer: CubeSat Design Specification Rev. 14.1, page 12, with the cited passage marked.</sub>
</p>

## Quick start

You need **Python 3.11 or newer**, **[Ollama](https://ollama.com/download)**, and about 8 GB of free disk for the models (`gemma3:4b` is 3.3 GB; the two search models are roughly 2 GB each and download on first use).

**1. Get the code and install it.** Run these in the project folder.

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows, Git Bash. macOS/Linux: source .venv/bin/activate
                                   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
```

This installs PyTorch, which is large on Linux. On Linux without a GPU, install the smaller CPU build first with `pip install torch --index-url https://download.pytorch.org/whl/cpu`. (On Windows and macOS the default build is already CPU-only.)

**2. Download the eight PDFs** into `data/raw/`, using the exact file names in the table under [The documents](#the-documents). The PDFs are not in this repository because most are NASA publications whose reuse terms should be checked before redistributing.

**3. Download the language model.**

```bash
ollama pull gemma3:4b
```

**4. Build the index and check the setup.**

```bash
orbitdocs build      # reads the PDFs, splits them into passages, builds the search index
orbitdocs doctor     # checks the PDFs, the index and the model, and says how to fix anything missing
```

The first build downloads the embedding model (BGE-M3) and takes a while. You only repeat it if the PDFs or `config/corpus.toml` change.

**5. Ask.**

```bash
orbitdocs serve      # then open http://127.0.0.1:8000/ask.html
```

The page and the documents open at once. The first question downloads the reranking model (once) and loads the models, which can take a few minutes.

Prefer the terminal?

```bash
orbitdocs ask "What is the maximum mass of a 1U CubeSat?"
orbitdocs ask "Quelle est la masse maximale d'un CubeSat 1U ?" --doc cds   # French, one document only
orbitdocs search "deployment switch"                                        # passages only, no answer
```

## How it works

<p align="center">
  <img src="docs/media/how-it-works.svg" alt="How OrbitDocs works. Once, orbitdocs build reads the 8 PDFs, splits them, embeds the passages with BGE-M3 and stores them in a Qdrant index. For each question it searches 20 passages, reranks them and keeps 5. If the evidence is not enough it refuses and lists the closest passages. Otherwise a local model writes the answer, the answer is checked for markers and numbers, and it is shown with page citations and the highlighted PDF page." width="860">
</p>

Each stage is there to solve one specific problem:

| Stage | What it does | Why it exists |
| --- | --- | --- |
| **Read** | PyMuPDF extracts text and tables with page numbers. Running headers, footers and contents pages are dropped. | A citation is only useful if it names a real page, and repeated page furniture would pollute the search. |
| **Split** | Passages of up to 1,500 characters (aiming for at least 300), with 150 characters of overlap. A passage never crosses a page. | One passage lives on one page, so it can be cited and highlighted exactly. |
| **Embed and store** | BGE-M3 turns each passage into a vector. Qdrant keeps them in a local folder. The index records which model built it and refuses to open with a different one. | Search by meaning rather than by keyword, and across languages. The refusal prevents silently mixing vectors from two models. |
| **Search and rerank** | The vector search returns 20 passages. bge-reranker-v2-m3 reads the question and each passage together and keeps the best 5. | Vector search is fast but coarse. The reranker is slower but orders the candidates much better. |
| **Evidence floor** | If the best reranker score is below 0.10, the answering model is never asked. A short call asks for a one-sentence refusal in the question's language, and the closest passages are still listed. | A RAG system that always answers will invent answers. Refusing is cheaper and safer than a wrong answer. |
| **Answer** | One call to the local model through the OpenAI-compatible API. It must reply in JSON (`abstain`, `answer`), cite every sentence as `[C1]`, `[C2]`, …, and write `[NONE]` for a sentence the passages do not support. | It forces the model to commit to sources, and the `abstain` flag gives it a second chance to refuse. If the model sets the flag but writes less than a sentence (a stray word), a fixed English sentence is shown instead. |
| **Check** | The answer is checked for unknown markers, uncited sentences and numbers that appear in no source. Problems are shown as warnings next to the answer. | A cheap guard against the most common failure: confident numbers from nowhere. It never hides the answer, and it is a guard, not a proof. |
| **Fall back** | If the model server is unreachable or replies unreadably twice, you get the closest passages and a note, not an error page. | The search part is useful on its own. |
| **Highlight** | The cited page is rendered as an image. The passage's words are matched against the words PyMuPDF finds on that page, and the matching lines are marked. | Lets you verify the answer in seconds. |

The prompt is cut to fit the model's reading window: the lowest-ranked passages are dropped first, so a small window loses evidence rather than failing. The design notes are in [`docs/design.md`](docs/design.md).

## What is and is not verified

Limits are stated here rather than hidden.

**Checked, and repeatable:**

- **More than 480 automated tests pass**, with about 97% line coverage (`pytest --cov=orbitdocs`). They use small stand-ins for the models, so they need no GPU and no downloads. The least covered file (`retrieve.py`, 82%) is the one that loads the real models.
- **The eight real PDFs are read without error**: 599 pages read, 46 skipped (covers, contents, drawings), 1,624 passages of which 270 are tables. No passage is longer than the limit, and every passage points at a page that exists.
- **Every passage of 50 characters or more can be found on its page**, so it can be highlighted. This holds for all eight PDFs. (Two passages in the whole corpus, the headings "Appendices" in CubeSat 101, are 10 and 16 characters and are not found.) Run both PDF checks with `pytest -m corpus`.
- **The web page's logic** is tested with Node, and its layout was checked in Chromium at desktop width and at 375 px.

**Not verified, so do not rely on it:**

- **Answer quality.** This project has no benchmark on purpose. The opt-in tests with the real models only check plumbing (the models load, and the reply has the expected shape). A 4-billion-parameter model will sometimes be wrong; the citations, the highlight and the warnings are there so you can tell. How often `gemma3:4b` returns the JSON reply the program expects has not been measured either; if it fails twice, you get the closest passages instead of an answer.
- **The evidence floor (0.10) is an uncalibrated placeholder, and in practice it rarely fires.** In a smoke run, questions the documents do not answer still scored 0.55 to 0.66 on the best passage, because CubeSat questions sit close to CubeSat text. Those refusals came from the model's own `abstain` flag, not from the floor. Tune the floor with `ORBITDOCS_EVIDENCE_FLOOR`.
- **Languages.** English, French, Spanish and German are the test languages. The search works across them, but the answering model is weaker. In two smoke runs on `gemma3:4b`, the French question the documents answer was answered correctly, in French. The German one was answered in German with a closing sentence in English. The Spanish one was refused, in English, both times, although the top passages scored 0.95 to 0.99. The refusals for questions the documents do not answer came back in English for Spanish and German, and for French as a single stray word (the program now shows a fixed English sentence instead). Expect English replies to non-English questions, and read the citations. Other languages that BGE-M3 supports may work, but nothing else has been tried, and non-Latin scripts are untested. The interface itself is in English.
- **The prompt-size estimate.** The code assumes 2 characters per token to stay on the safe side. The smoke questions measured 3.0 to 4.4 characters per token (English, French, Spanish and German), so prompts used only 1.3k to 2.0k of the 4,096-token window. The estimate was kept at 2 because the worst case seen, table-heavy English text, measured 2.30.
- **Speed.** On a CPU (no GPU) an answer took one to two minutes across two smoke runs: about 20 to 47 seconds to rerank and 15 to 54 seconds for the model to write. The very first question took longer because the models load (12 and 45 seconds for the embedding model alone). Ollama unloads a model after about five minutes without use, so a question after a pause reloads it. That is Ollama's `OLLAMA_KEEP_ALIVE` setting, not a bug in OrbitDocs.
- **Other model servers.** `ORBITDOCS_LLM_BASE_URL` accepts any server that speaks the OpenAI chat API, but only Ollama with `gemma3:4b` has been tried.

**Scope:**

- It is a single-user tool for eight English documents. The server listens on `127.0.0.1` only, has no login, and answers one question at a time.
- The search index can be opened by one process at a time. Stop `orbitdocs serve` before you run `build`, `ask` or `search`; the command tells you if the index is in use.
- Tables are indexed as text. Figures and drawings are not indexed, so a fact that appears only in a figure cannot be found.
- One passage (CubeSat 101, page 12) gets an oversized highlight box.
- Developed on Windows. The test suite also passes on Linux.

## Configuration

Settings come from `ORBITDOCS_*` environment variables or a `.env` file in the project folder. Copy [`.env.example`](.env.example), which lists every setting with its default and a short explanation. The ones you are most likely to change:

| Setting | Default | What it does |
| --- | --- | --- |
| `ORBITDOCS_LLM_MODEL` | `gemma3:4b` | The Ollama model that writes the answer. |
| `ORBITDOCS_LLM_CONTEXT_TOKENS` | `4096` | How many tokens the model reads at once. Must match the server (see below). |
| `ORBITDOCS_EVIDENCE_FLOOR` | `0.10` | Refuse when the best reranker score is below this. |
| `ORBITDOCS_CONTEXT_K` | `5` | How many passages are given to the model. |
| `ORBITDOCS_LLM_TIMEOUT_S` | `300` | Seconds to wait for one model reply. |
| `ORBITDOCS_PORT` | `8000` | Port for `orbitdocs serve`. |

### A longer reading window for the model

Ollama reads 4,096 tokens at a time unless told otherwise. A larger window fits more passages in the prompt, at the cost of speed and memory. To raise it, make a model with a bigger `num_ctx`, then tell OrbitDocs the same number.

Create a file named `Modelfile`:

```
FROM gemma3:4b
PARAMETER num_ctx 8192
```

Then run:

```bash
ollama create gemma3-8k -f Modelfile
```

And put this in `.env`:

```
ORBITDOCS_LLM_MODEL=gemma3-8k
ORBITDOCS_LLM_CONTEXT_TOKENS=8192
```

If the two numbers disagree, the prompt is either cut more than needed or too long for the server, which may cut it in its own way. `orbitdocs ask` prints how many tokens the prompt used, and warns when it nearly fills the window.

### Adding a document

Put the PDF in `data/raw/`, add a `[[documents]]` table to [`config/corpus.toml`](config/corpus.toml) (the file explains each key), and run `orbitdocs build` again.

## Development

```bash
pip install -e ".[dev]"
pytest -q                       # under a minute, no models or PDFs needed
ruff check . && ruff format --check .
mypy
npm test                        # the web page's tests: Node 18 or newer, nothing to install
```

Two groups of tests are off by default because they are slow or need downloads:

```bash
pytest -m corpus                                         # the real PDFs, about two minutes
ORBITDOCS_RUN_MODEL_TESTS=1 pytest tests/test_models_real.py tests/test_ollama_real.py -q -s
                                                         # the real models: BGE-M3 (about 2 GB) and Ollama
```

To see what the real models do, run the smoke script. It asks eight questions through the real models (one the documents answer and one they do not, in each of English, French, Spanish and German) and prints the answers, citations and timings for you to read. It is not scored.

```bash
python scripts/smoke.py
```

The checks above also run in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

The source is about 3,100 lines of Python and 1,700 lines of plain JavaScript (no framework, no build step), with about 5,300 lines of tests.

## Project layout

The program is the `src/orbitdocs/` package, with one module per stage of the pipeline:

| Module | What it does |
| --- | --- |
| [`ingest/`](src/orbitdocs/ingest) | Reads the PDFs, splits them into passages, and writes a report on both |
| [`embed.py`](src/orbitdocs/embed.py), [`store.py`](src/orbitdocs/store.py) | BGE-M3 embeddings and the Qdrant index |
| [`retrieve.py`](src/orbitdocs/retrieve.py) | Vector search, then reranking and the evidence floor |
| [`generate/`](src/orbitdocs/generate) | The prompt, the call to the local model, and the answer checks |
| [`pipeline.py`](src/orbitdocs/pipeline.py) | Puts the stages together, from a question to a checked answer. The CLI, the API and the tests all use it |
| [`highlight.py`](src/orbitdocs/highlight.py) | Page pictures, and the rectangle of a passage on its page |
| [`api.py`](src/orbitdocs/api.py), [`cli.py`](src/orbitdocs/cli.py) | The web API and the `orbitdocs` command line |
| [`corpus.py`](src/orbitdocs/corpus.py), [`settings.py`](src/orbitdocs/settings.py), [`types.py`](src/orbitdocs/types.py), [`doctor.py`](src/orbitdocs/doctor.py) | The document list, the `ORBITDOCS_*` settings, the shared data types, and the `orbitdocs doctor` checks |

Around the package:

| Path | What it holds |
| --- | --- |
| [`web/`](web) | The start page and the ask page: plain HTML, CSS and JavaScript modules, with no build step |
| [`config/corpus.toml`](config/corpus.toml) | The eight documents: title, file name, source URL, pages to skip |
| [`tests/`](tests) | The Python tests. [`tests/web/`](tests/web) holds the JavaScript ones |
| [`scripts/smoke.py`](scripts/smoke.py) | Eight example questions through the real models, to read |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | CI: lint, types and tests on Python 3.11 and 3.13, and the JavaScript tests |
| [`docs/`](docs) | The design notes, and the images used in them and in this README |

## The documents

All eight are public NASA documents. Download each PDF, name it as in the second column, and put it in `data/raw/`. The same links are in `config/corpus.toml`.

| Document | File name | Passages | Pages read |
| --- | --- | ---: | ---: |
| [CubeSat 101](http://www3.nasa.gov/sites/default/files/atoms/files/nasa_csli_cubesat_101_508.pdf) | `nasa_csli_cubesat_101_508.pdf` | 207 | 86 |
| [CubeSat Design Specification (1U-12U), Rev. 14.1](https://www3.nasa.gov/sites/default/files/atoms/files/cubesatdesignspecificationrev14_12022-02-09.pdf) | `cubesatdesignspecificationrev14_12022-02-09.pdf` | 48 | 19 |
| [State-of-the-Art Small Spacecraft Technology, 2026](https://www.nasa.gov/smallsat-institute/sst-soa/) (download the PDF from this page) | `soa-2026.pdf` | 1,235 | 445 |
| [CubeSat Requirements Document, LSP-REQ-317.01](https://www.nasa.gov/pdf/627972main_LSP-REQ-317_01A.pdf) | `627972main_lsp-req-317_01a.pdf` | 23 | 13 |
| [CSLI Proposer's Guide](https://www.nasa.gov/wp-content/uploads/2023/08/csli-proposers-guide-2023-final.pdf) | `csli-proposers-guide-2023-final.pdf` | 20 | 9 |
| [CubeSat Information and Lessons Learned](https://www.nasa.gov/wp-content/uploads/2023/08/cubesat-information-and-lessons-learned-2023-08-07.pdf) | `cubesat-information-and-lessons-learned-2023-08-07.pdf` | 14 | 5 |
| [Mission Success Handbook for CubeSat Missions, GSFC-HDBK-8007](https://www3.nasa.gov/sites/default/files/atoms/files/gsfc-hdbk-8007_mission_success_handbook_cubesat_missions.pdf) | `gsfc-hdbk-8007_mission_success_handbook_cubesat_missions.pdf` | 67 | 18 |
| [JSpOC Recommendations for Optimal CubeSat Operations](https://www3.nasa.gov/sites/default/files/atoms/files/recommendations_optimal_cubesat_operations_v2.pdf) | `recommendations_optimal_cubesat_operations_v2.pdf` | 10 | 4 |

The smaller documents overlap with the big ones on purpose. Some state the same fact (a second valid page for a question). Some are older revisions that may disagree with the Design Specification, and the model is told to report a disagreement rather than pick a side.

## The start page

The page you get at `http://127.0.0.1:8000/` is a procedural 3D model of a 1U CubeSat (100 × 100 × 113.5 mm, as in the Design Specification Rev. 14.1) that comes apart as you scroll. Each callout paraphrases one requirement and gives its page and requirement number. The body dimensions, the two deployment switches on diagonal corners of one end face, and the 6.5 mm limit on the pin follow the specification; the circuit boards, the camera and the antenna are an illustration, not any real mission's hardware. Without WebGL the page falls back to a plain layout with the same text.

<p align="center">
  <img src="docs/media/landing-anatomy.png" alt="The exploded 1U CubeSat on the start page, with callouts that cite pages of the CubeSat Design Specification" width="860">
</p>

## Third-party files

- `web/vendor/three/`: three.js r187 (MIT), minified. See `web/vendor/three/README.md`.
- `web/fonts/`: Bricolage Grotesque and IBM Plex Mono, Latin subsets, SIL Open Font License 1.1. The licence texts are next to the fonts.
- The page image in this README comes from a NASA publication, the CubeSat Design Specification, which is marked public domain on its cover.

## How this was built

Designed and reviewed by Fatma Ajroud, and implemented with Claude (Anthropic) as a coding assistant, test first. Each step was a small commit made by the author.

## Licence

[MIT](LICENSE) © 2026 Fatma Ajroud. The NASA documents keep their own terms and are not included.
