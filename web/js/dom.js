// A tiny helper for building elements. Text always goes in as text, never as HTML.

/**
 * el("button", {class: "chip", type: "button", onclick: handler}, "C1") makes a <button>.
 * Props: `class`, `on<event>` handlers, `true` for a bare attribute, `false`/null to leave one out.
 * Children: strings, nodes, or arrays of them; null and false are skipped.
 */
export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (value === false || value === null || value === undefined) continue;
    if (name === "class") node.className = value;
    else if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else node.setAttribute(name, value === true ? "" : String(value));
  }
  node.append(...children.flat(Infinity).filter((child) => child !== null && child !== false));
  return node;
}
