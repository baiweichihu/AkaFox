/** In-game exit confirmation modal. */

import { h } from "../../dom";
import { t } from "../../i18n";
import { exitToWelcome, setExitConfirmOpen, ui } from "../../store";

export function exitConfirmModal(): HTMLElement {
  return h(
    "div",
    {
      class: `overlay${ui.overlayAnimate ? " modal-enter" : ""}`,
      on: {
        click: (event) => {
          if (event.target === event.currentTarget) setExitConfirmOpen(false);
        },
      },
    },
    h(
      "div",
      { class: "modal", style: { width: "380px", maxWidth: "calc(100vw - 32px)" } },
      h(
        "header",
        { class: "modal-head" },
        h("h3", { text: t("exit.title") }),
        h("button", { class: "icon-btn", text: "×", title: t("common.closeEsc"), on: { click: () => setExitConfirmOpen(false) } }),
      ),
      h(
        "div",
        { class: "modal-body" },
        h("p", {
          style: { margin: "0", lineHeight: "1.6", fontSize: "13.5px" },
          text: t("exit.body"),
        }),
      ),
      h(
        "footer",
        { class: "modal-foot" },
        h("button", { class: "btn", text: t("common.cancel"), on: { click: () => setExitConfirmOpen(false) } }),
        h("button", { class: "btn danger", text: t("exit.confirm"), on: { click: () => exitToWelcome() } }),
      ),
    ),
  );
}
