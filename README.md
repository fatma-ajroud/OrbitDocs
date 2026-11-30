# OrbitDocs

A question-answering assistant for CubeSat documents. You ask in English or another language; it answers from eight public CubeSat documents and points to the pages the answer came from, or says the documents don't cover it.

## Status

Work in progress. This repository was restarted from scratch. At this point it contains the design (`docs/design.md`) and the landing page in `web/`. The question-answering code is added in later commits; until it exists, nothing here answers questions.

## Run the landing page

The page uses ES modules, which browsers will not load from `file://`. Serve the folder instead:

```
cd web
python -m http.server 8000
```

Then open <http://localhost:8000>.

## What the landing page shows

- **Take a 1U CubeSat apart.** A procedural 3D model (no model file) of a 1U CubeSat, 100 x 100 x 113.5 mm as in the CubeSat Design Specification Rev. 14.1, that separates as you scroll: bevelled aluminum rails, solar panels, a stack of circuit boards, a battery, deployment switches, a remove-before-flight pin and a tape antenna that unrolls. Each callout paraphrases one requirement of the specification and gives its page and requirement number. The body dimensions, the two deployment switches in diagonal corners of one end face (Figure 5, p. 13) and the 6.5 mm limit on the pin follow the specification; the boards, the camera and the antenna are an illustration, not any particular mission's hardware.
- **How a question becomes a cited answer.** This describes the intended design. None of it runs yet.
- **Library.** Passage and figure counts per document, taken from the ingest of the earlier prototype (10 November 2026).

Without WebGL, or if the 3D scene fails to start, the page falls back to a plain static layout with the same text.

## Checked so far

Opened in headless Chrome with software WebGL at 1440x900, 1280x720 and 390x844; the scene started with no script errors, the static fallback was rendered with WebGL disabled, and reduced-motion was rendered. Not yet checked: a real GPU, Firefox, Safari, a screen reader.

## Third-party files

- `web/vendor/three/`: three.js r187 (MIT), minified. See `web/vendor/three/README.md`.
- `web/fonts/`: Bricolage Grotesque and IBM Plex Mono, Latin subsets, SIL Open Font License 1.1. Licence texts are alongside the fonts.
