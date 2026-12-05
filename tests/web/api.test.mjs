// The page's calls to the server, with fetch replaced by a recording fake.
import assert from "node:assert/strict";
import { afterEach, beforeEach, test } from "node:test";

const realFetch = globalThis.fetch;
let calls;

function reply(status, body, { json = true } = {}) {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => {
      if (!json) throw new SyntaxError("not json");
      return body;
    },
  };
}

function serve(...responses) {
  calls = [];
  globalThis.fetch = async (path, options) => {
    calls.push({ path, options });
    const next = responses.length > 1 ? responses.shift() : responses[0];
    if (next instanceof Error) throw next;
    return next;
  };
}

// listDocuments keeps the library between calls, so each test gets a fresh copy of the module.
let api;
let counter = 0;
beforeEach(async () => {
  api = await import(`../../web/js/api.js?run=${counter++}`);
});
afterEach(() => {
  globalThis.fetch = realFetch;
});

test("ask posts the question as JSON to /api/ask and returns the reply", async () => {
  serve(reply(200, { answer: "A [C1]." }));
  const data = await api.ask("What is a CubeSat?", ["cds"]);
  assert.deepEqual(data, { answer: "A [C1]." });
  assert.equal(calls[0].path, "/api/ask");
  assert.equal(calls[0].options.method, "POST");
  assert.equal(calls[0].options.headers["Content-Type"], "application/json");
  assert.deepEqual(JSON.parse(calls[0].options.body), {
    question: "What is a CubeSat?",
    doc_ids: ["cds"],
  });
});

test("ask leaves doc_ids out when no documents are chosen or the choice is all of them (null)", async () => {
  serve(reply(200, {}));
  await api.ask("q", null);
  await api.ask("q", []);
  await api.ask("q");
  for (const call of calls) assert.deepEqual(JSON.parse(call.options.body), { question: "q" });
});

test("a network failure reads 'Could not reach the server.'", async () => {
  serve(new TypeError("Failed to fetch"));
  await assert.rejects(api.ask("q", null), (error) => {
    assert.ok(error instanceof api.ApiError);
    assert.equal(error.message, "Could not reach the server.");
    return true;
  });
});

test("a refused request shows the server's own detail", async () => {
  serve(reply(422, { detail: "The question is empty." }));
  await assert.rejects(api.ask("", null), { message: "The question is empty." });
});

test("an error with no readable detail names the status instead", async () => {
  serve(reply(500, null, { json: false }));
  await assert.rejects(api.ask("q", null), {
    message: "The server returned an error (500).",
  });
  serve(reply(503, { detail: ["not", "text"] }));
  await assert.rejects(api.ask("q", null), {
    message: "The server returned an error (503).",
  });
  serve(reply(503, { detail: "" }));
  await assert.rejects(api.ask("q", null), {
    message: "The server returned an error (503).",
  });
});

test("a success reply that is not JSON is reported, not thrown as a SyntaxError", async () => {
  serve(reply(200, null, { json: false }));
  await assert.rejects(api.ask("q", null), (error) => {
    assert.ok(error instanceof api.ApiError);
    assert.equal(error.message, "The server sent an answer that could not be read.");
    return true;
  });
});

test("listDocuments returns the documents and asks the server once", async () => {
  serve(reply(200, { documents: [{ id: "cds" }] }));
  assert.deepEqual(await api.listDocuments(), [{ id: "cds" }]);
  assert.deepEqual(await api.listDocuments(), [{ id: "cds" }]);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].path, "/api/documents");
});

test("a failed listDocuments is not remembered: the next call asks again", async () => {
  serve(new TypeError("down"), reply(200, { documents: [{ id: "cds" }] }));
  await assert.rejects(api.listDocuments(), { message: "Could not reach the server." });
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(await api.listDocuments(), [{ id: "cds" }]);
  assert.equal(calls.length, 2);
});

test("getHighlight asks for the passage's box and escapes the id", async () => {
  serve(reply(200, { boxes: [[0.1, 0.2, 0.5, 0.25]] }));
  const data = await api.getHighlight("cds:p12/3?x");
  assert.deepEqual(data.boxes, [[0.1, 0.2, 0.5, 0.25]]);
  assert.equal(calls[0].path, "/api/passages/cds%3Ap12%2F3%3Fx/highlight");
  assert.equal(calls[0].options, undefined);
});

test("pageImageUrl names the page picture and escapes the document id", () => {
  assert.equal(api.pageImageUrl("cds", 7), "/api/documents/cds/pages/7.png");
  assert.equal(api.pageImageUrl("a b/c", 1), "/api/documents/a%20b%2Fc/pages/1.png");
});
