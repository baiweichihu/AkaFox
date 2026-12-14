/** Minimal DOM helpers: no framework, no virtual DOM. */

export type Child = Node | string | number | null | undefined | false;

export interface Attrs {
  class?: string;
  text?: string | number;
  title?: string;
  dataset?: Record<string, string>;
  style?: Record<string, string>;
  on?: Partial<Record<keyof HTMLElementEventMap, (event: Event) => void>>;
  attrs?: Record<string, string | number | boolean | null | undefined>;
}

export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs: Attrs = {},
  ...children: Child[]
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (attrs.class) node.className = attrs.class;
  if (attrs.text !== undefined) node.textContent = String(attrs.text);
  if (attrs.title) node.title = attrs.title;
  if (attrs.dataset) {
    for (const [key, value] of Object.entries(attrs.dataset)) node.dataset[key] = value;
  }
  if (attrs.style) {
    for (const [key, value] of Object.entries(attrs.style)) node.style.setProperty(key, value);
  }
  if (attrs.attrs) {
    for (const [key, value] of Object.entries(attrs.attrs)) {
      if (value === null || value === undefined || value === false) continue;
      node.setAttribute(key, value === true ? "" : String(value));
    }
  }
  if (attrs.on) {
    for (const [type, handler] of Object.entries(attrs.on)) {
      if (handler) node.addEventListener(type, handler as EventListener);
    }
  }
  append(node, ...children);
  return node;
}

export function append(parent: Node, ...children: Child[]): void {
  for (const child of children) {
    if (child === null || child === undefined || child === false) continue;
    parent.appendChild(typeof child === "object" ? child : document.createTextNode(String(child)));
  }
}

/** `1` -> `25,000`, `-12000` -> `-12,000`. */
export function formatScore(score: number): string {
  const sign = score < 0 ? "-" : "";
  return sign + Math.abs(score).toLocaleString("en-US");
}
