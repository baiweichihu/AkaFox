/** Two-step validated MJAI replay import modal. */

import { closeOverlayAnimated } from "../../components/shell";
import { formatScore, h } from "../../dom";
import { t, windShort } from "../../i18n";
import { Check, lucideEl, Upload, X } from "../../icons";
import {
  closeReplayImport,
  openReplayImport,
  saveReplayImport,
  ui,
  validateReplayImport,
} from "../../store";

function importStepper(step: 1 | 2): HTMLElement {
  return h(
    "div",
    { class: "ui-stepper" },
    h(
      "span",
      { class: `ui-step ${step === 1 ? "active" : "done"}` },
      h("span", { class: "ui-step-num" }, step === 1 ? "1" : lucideEl(Check, 12, 2.5)),
      h("span", { text: t("import.step1") }),
    ),
    h("span", { class: "ui-step-line" }),
    h(
      "span",
      { class: `ui-step ${step === 2 ? "active" : ""}` },
      h("span", { class: "ui-step-num", text: "2" }),
      h("span", { text: t("import.step2") }),
    ),
  );
}

function replayImportCloseBtn(onClose: () => void): HTMLButtonElement {
  return h(
    "button",
    {
      class: "ui-icon-btn",
      style: { width: "30px", height: "30px" },
      title: t("common.closeEsc"),
      attrs: { type: "button", "aria-label": t("common.close") },
      on: { click: onClose },
    },
    lucideEl(X, 16, 2),
  );
}

export function replayImportModal(): HTMLElement | null {
  if (!ui.replayImportOpen) return null;
  const preview = ui.replayImportPreview;
  let overlay!: HTMLElement;
  const dismissImport = (): void => closeOverlayAnimated(overlay, closeReplayImport);

  const rawArea = h("textarea", {
    class: "import-textarea",
    attrs: {
      placeholder: t("import.placeholder"),
      value: ui.replayImportRaw,
    },
    on: {
      input: (event) => {
        ui.replayImportRaw = (event.target as HTMLTextAreaElement).value;
      },
    },
  }) as HTMLTextAreaElement;
  rawArea.value = ui.replayImportRaw;

  const fileInput = h("input", {
    attrs: { type: "file", accept: ".json,.jsonl,.txt", style: "display:none" },
    on: {
      change: () => {
        const file = fileInput.files?.[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = () => {
          const text = typeof reader.result === "string" ? reader.result : "";
          ui.replayImportRaw = text;
          void validateReplayImport(text);
        };
        reader.readAsText(file, "utf-8");
      },
    },
  }) as HTMLInputElement;

  if (!preview) {
    overlay = h(
      "div",
      {
        class: "overlay modal-enter",
        on: {
          click: (event) => {
            if (event.target === event.currentTarget) dismissImport();
          },
        },
      },
      h(
        "div",
        { class: "modal settings-modal" },
        h(
          "header",
          { class: "modal-head" },
          h("h3", { text: t("import.title1") }),
          replayImportCloseBtn(dismissImport),
        ),
        h(
          "div",
          { class: "modal-body" },
          importStepper(1),
          h(
            "div",
            { class: "row" },
            fileInput,
            h(
              "button",
              {
                class: "ui-btn sm",
                attrs: { type: "button" },
                on: { click: () => fileInput.click() },
              },
              lucideEl(Upload, 14, 1.9),
              h("span", { text: t("import.pickFile") }),
            ),
            h("span", { class: "muted", text: t("import.onlyComplete") }),
          ),
          rawArea,
          ui.error ? h("div", { class: "ui-alert", text: ui.error }) : null,
        ),
        h(
          "footer",
          { class: "modal-foot" },
          h(
            "div",
            { class: "modal-foot-actions" },
            h("button", { class: "btn small ghost", text: t("common.cancel"), on: { click: dismissImport } }),
            h("button", {
              class: "btn small primary",
              text: ui.busy ? t("import.validating") : t("import.validateBtn"),
              attrs: { disabled: ui.busy },
              on: { click: () => void validateReplayImport(rawArea.value) },
            }),
          ),
        ),
      ),
    );
    return overlay;
  }

  const titleInput = h("input", {
    class: "input",
    attrs: { type: "text", value: preview.default_title },
  }) as HTMLInputElement;
  titleInput.value = preview.default_title;

  const notesInput = h("input", {
    class: "input",
    attrs: { type: "text", placeholder: t("import.notesPlaceholder") },
  }) as HTMLInputElement;

  const seatInputs = preview.seat_names.map((name, idx) => {
    const inp = h("input", {
      class: "input",
      attrs: { type: "text", value: name },
    }) as HTMLInputElement;
    inp.value = name;
    return h(
      "label",
      { class: "field" },
      h("span", { text: t("import.seatLabel", { wind: windShort(idx) }) }),
      inp,
    );
  });

  const lengthSelect = h("select", { class: "input" }) as HTMLSelectElement;
  for (const opt of [
    { value: "8", label: t("length.8Full") },
    { value: "4", label: t("length.4Full") },
  ]) {
    const o = h("option", { text: opt.label }) as HTMLOptionElement;
    o.value = opt.value;
    if (Number(opt.value) === preview.length) o.selected = true;
    lengthSelect.append(o);
  }

  const viewerSelect = h("select", { class: "input" }) as HTMLSelectElement;
  for (let i = 0; i < 4; i += 1) {
    const o = h("option", { text: `${windShort(i)} · ${preview.seat_names[i] ?? `P${i}`}` }) as HTMLOptionElement;
    o.value = String(i);
    if (i === 0) o.selected = true;
    viewerSelect.append(o);
  }

  overlay = h(
    "div",
    {
      class: "overlay modal-enter",
      on: {
        click: (event) => {
          if (event.target === event.currentTarget) dismissImport();
        },
      },
    },
    h(
      "div",
      { class: "modal settings-modal" },
      h(
        "header",
        { class: "modal-head" },
        h("h3", { text: t("import.title2") }),
        h("span", { class: "ui-badge accent", text: t("import.passedBadge", { n: preview.kyoku_count }) }),
        replayImportCloseBtn(dismissImport),
      ),
      h(
        "div",
        { class: "modal-body" },
        importStepper(2),
        h(
          "div",
          { class: "row" },
          h("span", { class: "muted", text: t("import.finalScores") }),
          ...preview.scores.map((sc, i) =>
            h("span", {
              class: `replay-seat-pill${preview.ranks[i] === 1 ? " rank-1" : ""}`,
              text: t("import.rankShort", {
                wind: windShort(i),
                rank: preview.ranks[i],
                score: formatScore(sc),
              }),
            }),
          ),
        ),
        h("label", { class: "field" }, h("span", { text: t("import.fieldTitle") }), titleInput),
        h("label", { class: "field" }, h("span", { text: t("import.fieldNotes") }), notesInput),
        h("div", { class: "import-seat-grid" }, ...seatInputs),
        h(
          "div",
          { class: "row" },
          h("label", { class: "field" }, h("span", { text: t("import.fieldLength") }), lengthSelect),
          h("label", { class: "field" }, h("span", { text: t("import.fieldViewer") }), viewerSelect),
        ),
        ui.error ? h("div", { class: "alert", text: ui.error }) : null,
      ),
      h(
        "footer",
        { class: "modal-foot" },
        h("button", {
          class: "btn small ghost",
          text: t("import.repick"),
          on: {
            click: () => {
              ui.replayImportPreview = null;
              ui.error = "";
              openReplayImport();
            },
          },
        }),
        h(
          "div",
          { class: "modal-foot-actions" },
          h("button", { class: "btn small ghost", text: t("common.cancel"), on: { click: dismissImport } }),
          h("button", {
            class: "btn small primary",
            text: ui.busy ? t("import.saving") : t("import.saveAndView"),
            attrs: { disabled: ui.busy },
            on: {
              click: () => {
                const names = seatInputs.map(
                  (node, idx) => (node.querySelector("input")?.value ?? "").trim() || `P${idx}`,
                );
                void saveReplayImport({
                  title: titleInput.value.trim() || preview.default_title,
                  notes: notesInput.value.trim(),
                  seat_names: names,
                  length: Number(lengthSelect.value) || 8,
                  human_seat: Number(viewerSelect.value) || 0,
                });
              },
            },
          }),
        ),
      ),
    ),
  );
  return overlay;
}
