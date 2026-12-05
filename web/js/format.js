// Pure helpers for the ask page: no DOM, no network, so Node can test them.

const MARKER = /\[C(\d+)\]/g; // the passage marker the model writes, as the server reads it
const NONE = /\s*\[NONE\]/g; // ends the sentence that says something is not covered

const CHECK_THIS = "Check this part of the answer against the sources.";

/**
 * Cuts an answer into text and citation markers. `[C1]` becomes {type: "marker", value: "C1"},
 * which is the `marker` of a citation from the API. `[NONE]` and the space before it are dropped.
 */
export function splitAnswer(text) {
  const clean = String(text).replace(NONE, "");
  const parts = [];
  let from = 0;
  for (const match of clean.matchAll(MARKER)) {
    if (match.index > from) parts.push({ type: "text", value: clean.slice(from, match.index) });
    parts.push({ type: "marker", value: `C${match[1]}` });
    from = match.index + match[0].length;
  }
  if (from < clean.length) parts.push({ type: "text", value: clean.slice(from) });
  return parts;
}

/** The paragraphs of an answer: blocks of text separated by blank lines. */
export function paragraphs(text) {
  return String(text)
    .split(/\n\s*\n/)
    .map((paragraph) => paragraph.trim())
    .filter(Boolean);
}

function percent(fraction) {
  return `${Number((fraction * 100).toFixed(2))}%`;
}

/** Where to draw a highlight over a page image: [x0, y0, x1, y1] as fractions of the page. */
export function boxStyle([x0, y0, x1, y1]) {
  return {
    left: percent(x0),
    top: percent(y0),
    width: percent(x1 - x0),
    height: percent(y1 - y0),
  };
}

/** A warning code from the API (`number_not_in_sources:6`) as a sentence for the reader. */
export function warningLabel(code) {
  const [kind, ...rest] = String(code).split(":");
  const detail = rest.join(":");
  switch (kind) {
    case "number_not_in_sources":
      return detail ? `The number ${detail} is not in the passages cited next to it.` : CHECK_THIS;
    case "unknown_marker":
      return detail
        ? `The answer cites ${detail}, which is not one of the passages found.`
        : CHECK_THIS;
    case "uncited_sentence":
      return detail ? `A sentence has no citation: “${detail}”` : CHECK_THIS;
    case "model_unavailable":
      return "The answer model isn't available.";
    case "bad_reply":
      return "The answer model's reply could not be read.";
    case "prompt_near_window_limit":
      return "The passages nearly filled the model's window, so the answer may have missed some.";
    default:
      return CHECK_THIS;
  }
}

/** The banner for an answer that was not written, said by what went wrong. */
export function searchOnlyLabel(warnings) {
  const reason = (warnings ?? []).includes("bad_reply")
    ? "The answer model's reply could not be read."
    : "The answer model isn't available.";
  return `${reason} These are the closest passages.`;
}
