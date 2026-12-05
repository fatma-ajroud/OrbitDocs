// The calls the page makes to the server. Every failure is an ApiError whose message can be
// shown to the reader as it is.

export class ApiError extends Error {}

const OFFLINE = "Could not reach the server.";

async function request(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new ApiError(OFFLINE);
  }
  if (!response.ok) {
    let detail = "";
    try {
      detail = (await response.json()).detail;
    } catch {
      // not JSON: the status below says enough
    }
    throw new ApiError(
      typeof detail === "string" && detail
        ? detail
        : `The server returned an error (${response.status}).`,
    );
  }
  try {
    return await response.json();
  } catch {
    throw new ApiError("The server sent an answer that could not be read.");
  }
}

/** Asks a question. `docIds` limits the search to those documents; null or empty means all. */
export function ask(question, docIds) {
  const body = { question };
  if (docIds && docIds.length > 0) body.doc_ids = docIds;
  return request("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

let documents = null;

/** The library, loaded once. A failed load is not remembered, so the next call tries again. */
export function listDocuments() {
  if (!documents) {
    documents = request("/api/documents").then((body) => body.documents);
    documents.catch(() => {
      documents = null;
    });
  }
  return documents;
}

/** Where a passage sits on its page: {boxes: [[x0, y0, x1, y1], ...]} as fractions of the page. */
export function getHighlight(chunkId) {
  return request(`/api/passages/${encodeURIComponent(chunkId)}/highlight`);
}

/** The address of the picture of a page (pages count from 1). */
export function pageImageUrl(docId, page) {
  return `/api/documents/${encodeURIComponent(docId)}/pages/${page}.png`;
}
