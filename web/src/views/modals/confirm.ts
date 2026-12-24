/** In-game exit confirmation modal. */

import { h } from "../../dom";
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
        h("h3", { text: "退出对局" }),
        h("button", { class: "icon-btn", text: "×", title: "关闭 (Esc)", on: { click: () => setExitConfirmOpen(false) } }),
      ),
      h(
        "div",
        { class: "modal-body" },
        h("p", {
          style: { margin: "0", lineHeight: "1.6", fontSize: "13.5px" },
          text: "确认退出当前对局并返回首页吗？未正常结束的对局不会被保存到历史牌谱。",
        }),
      ),
      h(
        "footer",
        { class: "modal-foot" },
        h("button", { class: "btn", text: "取消", on: { click: () => setExitConfirmOpen(false) } }),
        h("button", { class: "btn danger", text: "确认退出", on: { click: () => exitToWelcome() } }),
      ),
    ),
  );
}
