// The pure helpers of the ask page. Run with: node --test tests/web/format.test.mjs
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  boxStyle,
  paragraphs,
  searchOnlyLabel,
  splitAnswer,
  warningLabel,
} from "../../web/js/format.js";

test("an answer is split into text and citation markers, and [NONE] is dropped", () => {
  assert.deepEqual(splitAnswer("Max is 2 kg [C1]. Rest not covered [NONE]"), [
    { type: "text", value: "Max is 2 kg " },
    { type: "marker", value: "C1" },
    { type: "text", value: ". Rest not covered" },
  ]);
});

test("several markers in a row stay separate and in order", () => {
  assert.deepEqual(splitAnswer("Both agree [C2][C10]."), [
    { type: "text", value: "Both agree " },
    { type: "marker", value: "C2" },
    { type: "marker", value: "C10" },
    { type: "text", value: "." },
  ]);
});

test("text without a marker is one text part, and nothing gives no parts", () => {
  assert.deepEqual(splitAnswer("No markers here."), [{ type: "text", value: "No markers here." }]);
  assert.deepEqual(splitAnswer(""), []);
  assert.deepEqual(splitAnswer("[NONE]"), []);
});

test("only the exact marker form is a marker", () => {
  const parts = splitAnswer("Not a marker: [C], [c1], [C1a], [CX] and [C 1].");
  assert.deepEqual(parts, [{ type: "text", value: "Not a marker: [C], [c1], [C1a], [CX] and [C 1]." }]);
});

test("[NONE] takes the space before it but keeps the text after it", () => {
  assert.deepEqual(splitAnswer("Mass is 2 kg [C1]. Cost is not covered [NONE]. Done."), [
    { type: "text", value: "Mass is 2 kg " },
    { type: "marker", value: "C1" },
    { type: "text", value: ". Cost is not covered. Done." },
  ]);
});

test("an answer is cut into paragraphs at blank lines", () => {
  assert.deepEqual(paragraphs("One.\n\nTwo\nstill two.\n\n\n  \nThree."), [
    "One.",
    "Two\nstill two.",
    "Three.",
  ]);
  assert.deepEqual(paragraphs("   "), []);
});

test("a box of fractions becomes percentages of the page", () => {
  assert.deepEqual(boxStyle([0.1, 0.2, 0.5, 0.25]), {
    left: "10%",
    top: "20%",
    width: "40%",
    height: "5%",
  });
});

test("percentages carry no floating point noise and keep two places", () => {
  assert.deepEqual(boxStyle([0.0723, 0.1119, 0.9277, 0.1301]), {
    left: "7.23%",
    top: "11.19%",
    width: "85.54%",
    height: "1.82%",
  });
  assert.equal(boxStyle([0.3, 0.3, 0.6, 0.6]).width, "30%");
});

test("a warning about a number names the number", () => {
  assert.match(warningLabel("number_not_in_sources:6"), /\b6\b/);
  assert.match(warningLabel("number_not_in_sources:1.5"), /1\.5/);
});

test("a warning about a marker names it, a sentence without a citation quotes it", () => {
  assert.match(warningLabel("unknown_marker:C9"), /C9/);
  assert.match(warningLabel("uncited_sentence:The mass limit is high…"), /The mass limit is high…/);
});

test("the other known warnings have their own wording", () => {
  const labels = ["model_unavailable", "bad_reply", "prompt_near_window_limit"].map(warningLabel);
  assert.equal(new Set(labels).size, 3);
  for (const label of labels) assert.ok(label.length > 20);
});

test("an unknown warning gets a generic label that does not repeat the code", () => {
  const label = warningLabel("something_new:42");
  assert.ok(label.length > 10);
  assert.ok(!label.includes("something_new"));
  assert.equal(label, warningLabel("another_code"));
});

test("the search-only message says why there is no answer", () => {
  assert.equal(
    searchOnlyLabel(["model_unavailable"]),
    "The answer model isn't available. These are the closest passages.",
  );
  assert.match(searchOnlyLabel(["bad_reply"]), /could not be read/);
  assert.equal(searchOnlyLabel([]), searchOnlyLabel(["model_unavailable"]));
});
