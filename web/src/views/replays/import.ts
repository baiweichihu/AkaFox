/** Two-step validated MJAI replay import modal. */

import { closeOverlayAnimated } from "../../components/shell";
import { formatScore, h } from "../../dom";
import { WINDS } from "../../format";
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
      h("span", { text: "格式校验" }),
    ),
    h("span", { class: "ui-step-line" }),
    h(
      "span",
      { class: `ui-step ${step === 2 ? "active" : ""}` },
      h("span", { class: "ui-step-num", text: "2" }),
      h("span", { text: "填写信息" }),
    ),
  );
}

function replayImportCloseBtn(onClose: () => void): HTMLButtonElement {
  return h(
    "button",
    {
      class: "ui-icon-btn",
      style: { width: "30px", height: "30px" },
      title: "关闭 (Esc)",
      attrs: { type: "button", "aria-label": "关闭" },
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
      placeholder: "粘贴标准 MJAI JSON 数组或 JSONL 内容，或点击上方选择本地 .mjai.json / .jsonl 文件…",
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
          h("h3", { text: "导入 MJAI 牌谱" }),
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
              h("span", { text: "选择本地文件 (.mjai.json / .jsonl)" }),
            ),
            h("span", { class: "muted", text: "仅完整且规则合法的对局牌谱可导入" }),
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
            h("button", { class: "btn small ghost", text: "取消", on: { click: dismissImport } }),
            h("button", {
              class: "btn small primary",
              text: ui.busy ? "校验中…" : "校验完整性",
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
    attrs: { type: "text", placeholder: "可选备注（例如：雀魂金之间东四逆转）" },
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
      h("span", { text: `${WINDS[idx]}家` }),
      inp,
    );
  });

  const lengthSelect = h("select", { class: "input" }) as HTMLSelectElement;
  for (const opt of [
    { value: "8", label: "半庄（东南战）" },
    { value: "4", label: "东风战" },
  ]) {
    const o = h("option", { text: opt.label }) as HTMLOptionElement;
    o.value = opt.value;
    if (Number(opt.value) === preview.length) o.selected = true;
    lengthSelect.append(o);
  }

  const viewerSelect = h("select", { class: "input" }) as HTMLSelectElement;
  for (let i = 0; i < 4; i += 1) {
    const o = h("option", { text: `${WINDS[i]} · ${preview.seat_names[i] ?? `P${i}`}` }) as HTMLOptionElement;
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
        h("h3", { text: "保存导入牌谱" }),
        h("span", { class: "ui-badge accent", text: `校验通过 · ${preview.kyoku_count} 小局` }),
        replayImportCloseBtn(dismissImport),
      ),
      h(
        "div",
        { class: "modal-body" },
        importStepper(2),
        h(
          "div",
          { class: "row" },
          h("span", { class: "muted", text: "终局点数：" }),
          ...preview.scores.map((sc, i) =>
            h("span", {
              class: `replay-seat-pill${preview.ranks[i] === 1 ? " rank-1" : ""}`,
              text: `${WINDS[i]} ${preview.ranks[i]}位 ${formatScore(sc)}`,
            }),
          ),
        ),
        h("label", { class: "field" }, h("span", { text: "牌谱标题" }), titleInput),
        h("label", { class: "field" }, h("span", { text: "备注" }), notesInput),
        h("div", { class: "import-seat-grid" }, ...seatInputs),
        h(
          "div",
          { class: "row" },
          h("label", { class: "field" }, h("span", { text: "局制" }), lengthSelect),
          h("label", { class: "field" }, h("span", { text: "默认主视角" }), viewerSelect),
        ),
        ui.error ? h("div", { class: "alert", text: ui.error }) : null,
      ),
      h(
        "footer",
        { class: "modal-foot" },
        h("button", {
          class: "btn small ghost",
          text: "重新选择文件",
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
          h("button", { class: "btn small ghost", text: "取消", on: { click: dismissImport } }),
          h("button", {
            class: "btn small primary",
            text: ui.busy ? "保存中…" : "确认保存并查看",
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
