/** Shared shadcn-style page shell, locked corner icon controls, and skeletons. */

import { h, type Child } from "../dom";
import { t } from "../i18n";
import { ArrowLeft, CircleHelp, lucideEl, Settings, X } from "../icons";

const OVERLAY_EXIT_MS = 260;

/** Plays the calm exit animation on a modal overlay before invoking `onDone`. */
export function closeOverlayAnimated(overlayEl: HTMLElement | null | undefined, onDone: () => void): void {
  if (!overlayEl || overlayEl.classList.contains("modal-exit")) {
    onDone();
    return;
  }
  if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) {
    onDone();
    return;
  }
  overlayEl.classList.remove("modal-enter");
  overlayEl.classList.add("modal-exit");
  window.setTimeout(onDone, OVERLAY_EXIT_MS);
}

export function cornerBackBtn(onClick: () => void, title = t("common.back")): HTMLButtonElement {
  const btn = h("button", {
    class: "ui-icon-btn",
    title,
    attrs: { type: "button", "aria-label": title },
    on: { click: onClick },
  });
  btn.append(lucideEl(ArrowLeft, 18, 2));
  return btn;
}

export function cornerHelpBtn(onClick: () => void, title = t("common.help")): HTMLButtonElement {
  const btn = h("button", {
    class: "ui-icon-btn",
    title,
    attrs: { type: "button", "aria-label": title },
    on: { click: onClick },
  });
  btn.append(lucideEl(CircleHelp, 18, 1.9));
  return btn;
}

export function cornerSettingsBtn(onClick: () => void, title = t("common.settings")): HTMLButtonElement {
  const btn = h("button", {
    class: "ui-icon-btn",
    title,
    attrs: { type: "button", "aria-label": title },
    on: { click: onClick },
  });
  btn.append(lucideEl(Settings, 18, 1.9));
  return btn;
}

export interface PageHeaderOpts {
  title?: string;
  onBack?: () => void;
  backTitle?: string;
  center?: Child;
  right?: Child[];
  borderless?: boolean;
}

/** Unified 56px top bar used on all non-table views so Back / Help / Settings
 *  occupy the exact same pixel coordinates on every page.
 */
export function pageHeader(opts: PageHeaderOpts): HTMLElement {
  const left: Child[] = [];
  if (opts.onBack) left.push(cornerBackBtn(opts.onBack, opts.backTitle ?? t("common.backHome")));
  if (opts.title) left.push(h("h1", { class: "ui-header-title", text: opts.title }));

  return h(
    "header",
    { class: `ui-header${opts.borderless ? " borderless" : ""}` },
    h("div", { class: "ui-header-left" }, ...left),
    h("div", { class: "ui-header-center" }, opts.center ?? null),
    h("div", { class: "ui-header-right" }, ...(opts.right ?? [])),
  );
}

export function skeletonBlock(height: number, width = "100%"): HTMLElement {
  return h("div", {
    class: "ui-skel",
    style: { height: `${height}px`, width },
  });
}

export function skeletonTableRows(count = 5): HTMLElement {
  const rows = Array.from({ length: count }, () =>
    h(
      "div",
      { class: "ui-skel-row" },
      h("div", { style: { display: "flex", flexDirection: "column", gap: "8px" } },
        skeletonBlock(14, "68%"),
        skeletonBlock(10, "42%"),
      ),
      skeletonBlock(12, "85%"),
      skeletonBlock(22, "44px"),
      skeletonBlock(28, "84px"),
    ),
  );
  return h("div", { class: "ui-table-card" }, ...rows);
}

export function skeletonBento(): HTMLElement {
  return h(
    "div",
    {},
    h(
      "div",
      { class: "ui-bento-kpi" },
      h("div", { class: "ui-kpi-card hero" }, skeletonBlock(56, "56px"), h("div", { style: { flex: "1", display: "flex", flexDirection: "column", gap: "8px" } }, skeletonBlock(12, "40%"), skeletonBlock(24, "60%"))),
      h("div", { class: "ui-kpi-card" }, skeletonBlock(12, "45%"), skeletonBlock(26, "50%")),
      h("div", { class: "ui-kpi-card" }, skeletonBlock(12, "45%"), skeletonBlock(26, "50%")),
    ),
    h(
      "div",
      { class: "ui-bento-main" },
      h("div", { class: "ui-card", style: { display: "flex", flexDirection: "column", gap: "14px" } }, skeletonBlock(14, "35%"), skeletonBlock(10), skeletonBlock(10), skeletonBlock(10), skeletonBlock(10)),
      h("div", { class: "ui-card", style: { display: "flex", flexDirection: "column", gap: "14px" } }, skeletonBlock(14, "30%"), h("div", { class: "ui-rate-grid" }, ...Array.from({ length: 6 }, () => skeletonBlock(64)))),
    ),
  );
}

export interface ConfirmModalOpts {
  title: string;
  message: string;
  confirmLabel?: string;
  cancelLabel?: string;
  danger?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}

/** Reusable shadcn-styled confirmation dialog (replaces native window.confirm). */
export function confirmModal(opts: ConfirmModalOpts): HTMLElement {
  let overlay!: HTMLElement;
  const close = (cb: () => void): void => closeOverlayAnimated(overlay, cb);

  overlay = h(
    "div",
    {
      class: "overlay modal-enter",
      on: {
        click: (event) => {
          if (event.target === event.currentTarget) close(opts.onCancel);
        },
      },
    },
    h(
      "div",
      { class: "modal", style: { width: "400px", maxWidth: "calc(100vw - 32px)" } },
      h(
        "header",
        { class: "modal-head" },
        h("h3", { text: opts.title }),
        h(
          "button",
          {
            class: "ui-icon-btn",
            style: { width: "30px", height: "30px" },
            title: t("common.close"),
            attrs: { type: "button", "aria-label": t("common.close") },
            on: { click: () => close(opts.onCancel) },
          },
          lucideEl(X, 16, 2),
        ),
      ),
      h(
        "div",
        { class: "modal-body" },
        h("p", {
          style: { margin: "0", lineHeight: "1.6", fontSize: "13.5px", color: "var(--ui-fg-muted)" },
          text: opts.message,
        }),
      ),
      h(
        "footer",
        { class: "modal-foot" },
        h("button", {
          class: "ui-btn sm ghost",
          text: opts.cancelLabel ?? t("common.cancel"),
          attrs: { type: "button" },
          on: { click: () => close(opts.onCancel) },
        }),
        h("button", {
          class: `ui-btn sm ${opts.danger ? "primary" : "primary"}`,
          style: opts.danger ? { background: "#dc2626", borderColor: "#dc2626", color: "#fff" } : undefined,
          text: opts.confirmLabel ?? t("common.confirm"),
          attrs: { type: "button" },
          on: { click: () => close(opts.onConfirm) },
        }),
      ),
    ),
  );
  return overlay;
}

export interface InputModalOpts {
  title: string;
  label?: string;
  value: string;
  placeholder?: string;
  confirmLabel?: string;
  cancelLabel?: string;
  onConfirm: (value: string) => void;
  onCancel: () => void;
}

/** Reusable shadcn-styled text input dialog (replaces native window.prompt). */
export function inputModal(opts: InputModalOpts): HTMLElement {
  let overlay!: HTMLElement;
  const close = (cb: () => void): void => closeOverlayAnimated(overlay, cb);

  const input = h("input", {
    class: "ui-input",
    style: { width: "100%" },
    attrs: { type: "text", placeholder: opts.placeholder ?? "", value: opts.value },
    on: {
      keydown: (event) => {
        const ke = event as KeyboardEvent;
        if (ke.key === "Enter") {
          ke.preventDefault();
          const val = input.value.trim();
          if (val) close(() => opts.onConfirm(val));
        } else if (ke.key === "Escape") {
          close(opts.onCancel);
        }
      },
    },
  }) as HTMLInputElement;
  input.value = opts.value;
  queueMicrotask(() => {
    input.focus();
    input.select();
  });

  overlay = h(
    "div",
    {
      class: "overlay modal-enter",
      on: {
        click: (event) => {
          if (event.target === event.currentTarget) close(opts.onCancel);
        },
      },
    },
    h(
      "div",
      { class: "modal", style: { width: "420px", maxWidth: "calc(100vw - 32px)" } },
      h(
        "header",
        { class: "modal-head" },
        h("h3", { text: opts.title }),
        h(
          "button",
          {
            class: "ui-icon-btn",
            style: { width: "30px", height: "30px" },
            title: t("common.close"),
            attrs: { type: "button", "aria-label": t("common.close") },
            on: { click: () => close(opts.onCancel) },
          },
          lucideEl(X, 16, 2),
        ),
      ),
      h(
        "div",
        { class: "modal-body", style: { display: "flex", flexDirection: "column", gap: "8px" } },
        opts.label ? h("span", { style: { fontSize: "12.5px", color: "var(--ui-fg-muted)" }, text: opts.label }) : null,
        input,
      ),
      h(
        "footer",
        { class: "modal-foot" },
        h("button", {
          class: "ui-btn sm ghost",
          text: opts.cancelLabel ?? t("common.cancel"),
          attrs: { type: "button" },
          on: { click: () => close(opts.onCancel) },
        }),
        h("button", {
          class: "ui-btn sm primary",
          text: opts.confirmLabel ?? t("common.save"),
          attrs: { type: "button" },
          on: {
            click: () => {
              const val = input.value.trim();
              if (val) close(() => opts.onConfirm(val));
            },
          },
        }),
      ),
    ),
  );
  return overlay;
}
