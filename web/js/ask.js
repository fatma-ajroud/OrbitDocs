// The ask page: the question form, the answer with its citations, and the library.

import { ApiError, ask, getHighlight, listDocuments } from "./api.js";
import { el } from "./dom.js";
import { paragraphs, searchOnlyLabel, splitAnswer, warningLabel } from "./format.js";
import { createViewer } from "./viewer.js";

const form = document.getElementById("ask-form");
const question = document.getElementById("question");
const scope = document.getElementById("scope");
const submit = document.getElementById("submit");
const state = document.getElementById("state");
const result = document.getElementById("result");
const shelf = document.getElementById("shelf");
const viewer = createViewer(document.getElementById("viewer"));

let library = []; // the documents, once they have loaded

/* ---------- opening a passage ---------- */

function showPassage(passage) {
  const boxes = getHighlight(passage.chunk_id).then((found) => found.boxes);
  return viewer.open(passage.doc_id, passage.page, boxes);
}

function pageLabel(passage) {
  return `${passage.doc_title}, page ${passage.page}`;
}

/* ---------- the answer ---------- */

function chip(marker, citations) {
  const passage = citations.find((one) => one.marker === marker);
  if (!passage) {
    return el(
      "span",
      { class: "chip chip--off", title: "Not one of the passages found" },
      el("span", { class: "sr" }, `${marker}, not one of the passages found`),
      el("span", { "aria-hidden": "true" }, marker),
    );
  }
  return el(
    "button",
    {
      class: "chip",
      type: "button",
      "aria-label": `Source ${marker}: ${pageLabel(passage)}. Opens the page.`,
      onclick: () => showPassage(passage),
    },
    marker,
  );
}

function answerBlock(text, citations) {
  const block = el("div", { class: "answer" });
  for (const paragraph of paragraphs(text)) {
    const parts = splitAnswer(paragraph);
    if (parts.length === 0) continue;
    block.append(
      el(
        "p",
        { dir: "auto" },
        parts.map((part) => (part.type === "marker" ? chip(part.value, citations) : part.value)),
      ),
    );
  }
  return block;
}

function banner(kind, heading, ...content) {
  return el("div", { class: `banner banner--${kind}` }, el("h2", {}, heading), ...content);
}

function sourceCard(passage, marker) {
  return el(
    "li",
    { class: "source" },
    el(
      "div",
      { class: "source-head" },
      marker && el("span", { class: "chip chip--static" }, marker),
      el(
        "div",
        {},
        el("h3", {}, pageLabel(passage)),
        passage.heading && el("p", { class: "source-heading", dir: "auto" }, passage.heading),
      ),
    ),
    el("blockquote", { class: "excerpt", dir: "auto" }, passage.text),
    el(
      "button",
      {
        class: "btn btn--small btn--quiet",
        type: "button",
        "aria-label": `Open ${pageLabel(passage)}`,
        onclick: () => showPassage(passage),
      },
      `Open page ${passage.page}`,
    ),
  );
}

function sourceList(heading, passages, markers = false) {
  if (passages.length === 0) return null;
  return el(
    "section",
    { class: "sources", "aria-labelledby": "sources-title" },
    el("h2", { id: "sources-title" }, heading),
    el(
      "ul",
      {},
      passages.map((passage) => sourceCard(passage, markers ? passage.marker : null)),
    ),
  );
}

function renderAnswer(data) {
  const warnings = (data.warnings ?? []).map(warningLabel);
  const nodes = [];
  if (data.search_only) {
    nodes.push(banner("warn", "No answer was written", el("p", {}, searchOnlyLabel(data.warnings))));
    nodes.push(sourceList("Closest passages", data.hits));
  } else if (data.abstained) {
    nodes.push(
      banner(
        "notice",
        "The documents don't cover this",
        el("p", { dir: "auto" }, data.answer),
        el(
          "p",
          { class: "banner-note" },
          "The passages below were the closest, but not strong enough to answer from.",
        ),
      ),
    );
    if (warnings.length > 0) nodes.push(el("p", { class: "banner-note" }, warnings.join(" ")));
    nodes.push(sourceList("Closest passages", data.hits));
  } else {
    nodes.push(answerBlock(data.answer, data.citations));
    if (warnings.length > 0) {
      nodes.push(
        banner(
          "warn",
          "Check this against the sources",
          el(
            "ul",
            {},
            warnings.map((text) => el("li", { dir: "auto" }, text)),
          ),
        ),
      );
    }
    nodes.push(
      data.citations.length > 0
        ? sourceList("Sources", data.citations, true)
        : sourceList("Passages searched", data.hits),
    );
  }
  return nodes.filter(Boolean);
}

/* ---------- asking ---------- */

let clock = null;

function setPending(on) {
  submit.disabled = on;
  submit.textContent = on ? "Asking…" : "Ask";
  result.setAttribute("aria-busy", String(on));
  clearInterval(clock);
  if (!on) return;
  const started = Date.now();
  const line = el("p", { class: "pending" });
  const tick = () => {
    const seconds = Math.round((Date.now() - started) / 1000);
    line.textContent =
      seconds < 15
        ? `Searching the documents… ${seconds} s`
        : `Writing the answer… ${seconds} s. The first question loads the models and can take a few minutes.`;
  };
  tick();
  clock = setInterval(tick, 1000);
  result.replaceChildren(line);
}

function chosenDocuments() {
  const boxes = [...scope.querySelectorAll("input[type=checkbox]")];
  const ids = boxes.filter((box) => box.checked).map((box) => box.value);
  return { ids, all: ids.length === boxes.length };
}

function complain(message) {
  result.replaceChildren(el("p", { class: "problem", role: "alert" }, message));
}

async function onSubmit(event) {
  event.preventDefault();
  if (submit.disabled) return;
  const text = question.value.trim();
  if (!text) {
    complain("Type a question first.");
    question.focus();
    return;
  }
  const { ids, all } = chosenDocuments();
  if (library.length > 0 && ids.length === 0) {
    complain("Choose at least one document to search.");
    return;
  }
  viewer.close();
  setPending(true);
  state.textContent = "Searching the documents.";
  try {
    const data = await ask(text, all ? null : ids);
    setPending(false);
    result.replaceChildren(...renderAnswer(data));
    state.textContent = data.search_only
      ? "No answer was written. Closest passages are listed."
      : data.abstained
        ? "The documents do not cover this question."
        : "Answer ready.";
    result.focus({ preventScroll: false });
  } catch (error) {
    setPending(false);
    complain(error instanceof ApiError ? error.message : "Something went wrong.");
    state.textContent = "The question could not be answered.";
  }
}

form.addEventListener("submit", onSubmit);
question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    form.requestSubmit();
  }
});

/* ---------- the library ---------- */

function setAll(checked) {
  for (const box of scope.querySelectorAll("input[type=checkbox]")) box.checked = checked;
}

function renderScope() {
  scope.replaceChildren(
    el("legend", {}, "Search in"),
    el(
      "div",
      { class: "picks" },
      library.map((doc) =>
        el(
          "label",
          { class: "pick" },
          el("input", { type: "checkbox", value: doc.id, checked: true }),
          el("span", {}, doc.short_title),
        ),
      ),
      el("button", { class: "linklike", type: "button", onclick: () => setAll(true) }, "All"),
      el("button", { class: "linklike", type: "button", onclick: () => setAll(false) }, "None"),
    ),
  );
  scope.hidden = false;
}

function renderShelf() {
  shelf.replaceChildren(
    el("h2", { id: "shelf-title" }, "Documents"),
    el(
      "ul",
      { class: "docs" },
      library.map((doc) =>
        el(
          "li",
          { class: "doc" },
          el(
            "div",
            {},
            el("h3", {}, doc.title),
            el("p", { class: "doc-pages" }, doc.pages > 0 ? `${doc.pages} pages` : "PDF not found"),
          ),
          el(
            "button",
            {
              class: "btn btn--small btn--quiet",
              type: "button",
              disabled: doc.pages === 0,
              "aria-label": `Open ${doc.title}`,
              onclick: () => viewer.open(doc.id, 1),
            },
            "Open",
          ),
        ),
      ),
    ),
  );
}

async function loadLibrary() {
  try {
    library = await listDocuments();
  } catch (error) {
    shelf.replaceChildren(
      el("h2", { id: "shelf-title" }, "Documents"),
      el("p", { class: "problem" }, error.message),
      el("button", { class: "btn btn--small btn--quiet", type: "button", onclick: loadLibrary }, "Try again"),
    );
    return;
  }
  renderScope();
  renderShelf();
}

loadLibrary();
