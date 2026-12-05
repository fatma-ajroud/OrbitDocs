// The page viewer: one page of one document as a picture, with the cited passage marked on it.
// It is used twice: opened from a citation (at its page, with the passage marked) and from the
// library (page 1, then previous and next).

import { listDocuments, pageImageUrl } from "./api.js";
import { el } from "./dom.js";
import { boxStyle } from "./format.js";

const ZOOMS = [1, 1.5, 2, 3]; // times the width of the viewer
const WIDE = matchMedia("(min-width: 64rem)"); // the viewer is a side panel; otherwise a full screen
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)");

/**
 * Fills `root` with the viewer. `root.dataset.inert` may hold a selector for the part of the page
 * that is covered while the viewer is a full screen, so the keyboard cannot reach it.
 *
 * open(docId, page, boxes): shows the page at once. `boxes` (optional) is a list of [x0, y0, x1, y1]
 * fractions of the page, or a promise of one: the passage is marked when it arrives.
 */
export function createViewer(root) {
  let current = null; // {docId, page, pages, title}
  let ticket = 0; // a newer request makes older ones stop
  let opener = null;
  let zoom = 0;

  const title = el("h2", { class: "viewer-title", tabindex: "-1" });
  const where = el("p", { class: "viewer-where" });
  const closeButton = el("button", { class: "btn btn--small btn--quiet", type: "button" }, "Close");
  const previous = el("button", { class: "btn btn--small btn--quiet", type: "button" }, "Previous");
  const next = el("button", { class: "btn btn--small btn--quiet", type: "button" }, "Next");
  const pageInput = el("input", {
    class: "page-input",
    type: "number",
    min: "1",
    step: "1",
    inputmode: "numeric",
    "aria-label": "Page number",
  });
  const pageCount = el("span", { class: "page-count" });
  const zoomOut = el(
    "button",
    { class: "btn btn--small btn--quiet", type: "button", "aria-label": "Zoom out" },
    "−",
  );
  const zoomIn = el(
    "button",
    { class: "btn btn--small btn--quiet", type: "button", "aria-label": "Zoom in" },
    "+",
  );
  const zoomLevel = el("span", { class: "zoom-level" });
  const status = el("p", { class: "viewer-status", role: "status" });
  const image = el("img", { class: "sheet-image", alt: "", decoding: "async" });
  const marks = el("div", { class: "marks", "aria-hidden": "true" });
  const sheet = el("div", { class: "sheet" }, image, marks);
  const scroller = el("div", { class: "viewer-scroll" }, sheet);

  const body = el(
    "div",
    { class: "viewer-body", hidden: true },
    el("header", { class: "viewer-head" }, el("div", {}, title, where), closeButton),
    el(
      "div",
      { class: "viewer-tools" },
      previous,
      el("label", { class: "page-field" }, "Page ", pageInput, " of ", pageCount),
      next,
      el("span", { class: "zoom" }, zoomOut, zoomLevel, zoomIn),
    ),
    status,
    scroller,
  );
  const empty = el(
    "p",
    { class: "viewer-empty" },
    "Open a source or a document to see its page here. The passage that supports an answer is marked on it.",
  );
  root.classList.add("viewer");
  root.replaceChildren(empty, body);

  const isOpen = () => "open" in root.dataset;
  const say = (text) => {
    status.textContent = text;
  };
  const clearMarks = () => marks.replaceChildren();

  function setZoom(index) {
    zoom = Math.min(Math.max(index, 0), ZOOMS.length - 1);
    sheet.style.width = `${ZOOMS[zoom] * 100}%`;
    zoomLevel.textContent = `${ZOOMS[zoom] * 100}%`;
    zoomOut.disabled = zoom === 0;
    zoomIn.disabled = zoom === ZOOMS.length - 1;
  }

  function coverBackground(covered) {
    const behind = root.dataset.inert && document.querySelector(root.dataset.inert);
    if (behind) behind.inert = covered && !WIDE.matches;
  }

  function drawMarks(boxes) {
    clearMarks();
    for (const box of boxes) {
      const mark = el("div", { class: "mark" });
      Object.assign(mark.style, boxStyle(box));
      marks.append(mark);
    }
    if (boxes.length === 0) {
      say("The passage could not be marked on this page. Its text is in the source list.");
      return;
    }
    say("Passage highlighted.");
    const top = marks.firstChild.offsetTop - scroller.clientHeight * 0.3;
    scroller.scrollTo({ top: Math.max(top, 0), behavior: REDUCED.matches ? "auto" : "smooth" });
  }

  async function load(docId, wanted, boxes) {
    const mine = ++ticket;
    clearMarks();
    if (boxes !== undefined) Promise.resolve(boxes).catch(() => {}); // handled below, but not yet
    let library = null;
    try {
      library = await listDocuments();
    } catch (error) {
      say(error.message);
    }
    if (mine !== ticket) return;
    const doc = library && library.find((one) => one.id === docId);
    if (library && !doc) {
      say("This document is not in the library.");
      return;
    }
    const pages = doc ? doc.pages : 0;
    const page = pages > 0 ? Math.min(Math.max(Math.trunc(wanted) || 1, 1), pages) : 1;
    current = { docId, page, pages, title: doc ? doc.title : docId };

    title.textContent = current.title;
    where.textContent = pages > 0 ? `Page ${page} of ${pages}` : `Page ${page}`;
    pageInput.value = String(page);
    pageInput.max = pages > 0 ? String(pages) : "";
    pageInput.disabled = pages === 0;
    pageCount.textContent = pages > 0 ? String(pages) : "?";
    previous.disabled = pages === 0 || page <= 1;
    next.disabled = pages === 0 || page >= pages;

    const url = pageImageUrl(docId, page);
    const loaded = new Promise((resolve, reject) => {
      image.onload = resolve;
      image.onerror = () => reject(new Error("This page could not be shown. Its PDF may be missing."));
    });
    image.alt = `Page ${page} of ${current.title}`;
    if (image.getAttribute("src") === url && image.complete && image.naturalWidth > 0) {
      image.onload();
    } else {
      image.src = url;
    }
    say(boxes === undefined ? "Loading the page…" : "Finding the passage…");
    loaded.then(
      () => mine === ticket && boxes === undefined && say(""),
      () => {},
    );

    const [shown, found] = await Promise.allSettled([loaded, Promise.resolve(boxes ?? [])]);
    if (mine !== ticket) return;
    if (shown.status === "rejected") {
      say(shown.reason.message);
    } else if (boxes !== undefined && found.status === "rejected") {
      say(found.reason.message || "The passage could not be located on the page.");
    } else if (boxes !== undefined) {
      drawMarks(found.value);
    }
  }

  function open(docId, page = 1, boxes) {
    if (!isOpen()) {
      opener = document.activeElement;
      root.dataset.open = "";
      document.body.classList.add("has-viewer");
      empty.hidden = true;
      body.hidden = false;
      setZoom(0);
    }
    coverBackground(true);
    title.focus({ preventScroll: true });
    return load(docId, page, boxes);
  }

  function close() {
    if (!isOpen()) return;
    ticket += 1; // an answer still on its way is not wanted any more
    delete root.dataset.open;
    document.body.classList.remove("has-viewer");
    body.hidden = true;
    empty.hidden = false;
    image.removeAttribute("src");
    clearMarks();
    coverBackground(false);
    if (opener && document.contains(opener)) opener.focus();
    opener = null;
  }

  const go = (page) => current && load(current.docId, page);
  closeButton.addEventListener("click", close);
  previous.addEventListener("click", () => go(current.page - 1));
  next.addEventListener("click", () => go(current.page + 1));
  pageInput.addEventListener("change", () => go(Number(pageInput.value)));
  zoomOut.addEventListener("click", () => setZoom(zoom - 1));
  zoomIn.addEventListener("click", () => setZoom(zoom + 1));
  WIDE.addEventListener("change", () => isOpen() && coverBackground(true));
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || !isOpen()) return;
    if (WIDE.matches && !root.contains(document.activeElement)) return;
    event.preventDefault();
    close();
  });

  return { open, close };
}
