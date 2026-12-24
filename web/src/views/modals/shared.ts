/** Shared form/layout primitives used across overlay modals. */

import { h } from "../../dom";
import { t } from "../../i18n";
import { closeOverlays, ui } from "../../store";

export function backdrop(children: HTMLElement, extra = ""): HTMLElement {
  return h(
    "div",
    {
      class: `overlay ${extra}${ui.overlayAnimate ? " modal-enter" : ""}`.trim(),
      on: {
        click: (event) => {
          if (event.target === event.currentTarget) closeOverlays();
        },
      },
    },
    children,
  );
}

export function switchRow(label: string, checked: boolean, onChange: (value: boolean) => void): HTMLElement {
  return h(
    "label",
    { class: "row-switch" },
    h("span", { text: label }),
    h(
      "span",
      { class: `flip${checked ? " on" : ""}` },
      h("input", {
        attrs: { type: "checkbox", checked },
        on: { change: (event) => onChange((event.target as HTMLInputElement).checked) },
      }),
      h("i"),
    ),
  );
}

export function segmented(
  options: { value: string; label: string }[],
  current: string,
  onPick: (value: string) => void,
): HTMLElement {
  return h(
    "div",
    { class: "segmented" },
    ...options.map((option) =>
      h("button", {
        class: `seg${option.value === current ? " on" : ""}`,
        text: option.label,
        attrs: { disabled: ui.busy },
        on: { click: () => onPick(option.value) },
      }),
    ),
  );
}

export function section(title: string, ...body: (Node | null | false)[]): HTMLElement {
  return h(
    "section",
    { class: "modal-section" },
    h("h4", { text: title }),
    ...body,
  );
}

export function modelKindText(kind: string): string {
  if (kind === "akafox") return t("setup.kindAkafox");
  if (kind === "heuristic") return t("setup.kindHeuristic");
  if (kind === "other") return t("setup.kindOther");
  return t("setup.kindMortal");
}

export function modelKindClass(kind: string): string {
  if (kind === "akafox") return "akafox";
  if (kind === "heuristic") return "heuristic";
  return "mortal";
}
