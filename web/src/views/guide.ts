/** Plain README-style documentation modals (scoped to Product or Tools). */

import { closeOverlayAnimated } from "../components/shell";
import { h } from "../dom";
import { lucideEl, X } from "../icons";
import { closeGuide, ui } from "../store";

const REPO_URL = "https://github.com/baiweichihu/AkaFox";
const RELEASE_URL = "https://github.com/baiweichihu/AkaFox/releases";

function productReadme(): HTMLElement {
  return h(
    "article",
    { class: "readme-doc" },
    h("h1", { text: "AkaFox Playground" }),
    h("p", {
      text: "AkaFox 是基于自主研发的立直麻将神经网络架构 MapleNet（35-Token Tile Transformer + Oracle Critic + 他家听牌/待牌预测）打造的本地对弈、牌谱复盘与立直麻将计算实验平台。",
    }),
    h("h2", { text: "主要功能" }),
    h(
      "ul",
      {},
      h("li", {}, h("b", { text: "人机与 AI 对弈" }), "：自由配置四家座位（人类玩家 / AkaFox / Mortal ONNX / 启发式），支持局内实时上帝视角、多模型参谋分布与读牌预测。"),
      h("li", {}, h("b", { text: "历史牌谱与复盘" }), "：完赛后自动存档，亦支持导入标准 MJAI 格式牌谱。可分小局单步回放、联动切换四家视角，并由 AI 考官逐手给出综合评级（S–D）与恶手清单。"),
      h("li", {}, h("b", { text: "工具箱" }), "：提供 13/14 张牌的向听数、听牌最优切法与待牌查询，以及支持副露和宝牌/里宝牌的和牌番符点数计算。"),
    ),
    h("h2", { text: "默认规则与快捷操作" }),
    h("p", {
      text: "采用天凤原生四麻规则（有食断、赤宝牌 5m/5p/5s 各 1 枚、双倍役满封顶为单倍、无切上满贯）。复盘模式中支持 ←/→ 单步跳转，弹窗界面均支持 Esc 关闭。",
    }),
    h("p", {
      text: "局内可在右上角「牌桌设定」中开启「启用键盘操作」：轮到切牌时默认聚焦最右侧手牌，使用 ←/→ 切换选牌、Enter 切牌；动作快捷键为 H（和了）、R（立直）、P（碰）、C（吃）、K（杠）、N（九种九牌）、Space（过）；小局结算面板亦支持按 Enter 确认继续。当吃/碰/杠存在多种候选组合时，会弹出组合选择框，同样支持 ←/→ 与 Enter 确认（默认最左侧候选）或 Esc 取消。",
    }),
    h("h2", { text: "复盘初始手牌评分说明" }),
    h("p", {
      text: "复盘右侧面板展示的「初始手牌评分」（0–100 分）仅针对该视角玩家每小局的 13 张起手配牌、初始宝牌指示牌与场风/自风独立计算，「整局概览」中的平均初始手牌评分为整场各小局初始手牌评分的算术平均值。单局按以下四项求和并截断至 [0, 100]：",
    }),
    h(
      "ul",
      {},
      h("li", {}, h("b", { text: "基础向听分" }), "：计算 13 张配牌的综合向听数 s（含一般形、七对子、国士无双），得分为 max(0, 76 − 12 × s)（0 向听 76 分，1 向听 64 分，2 向听 52 分，3 向听 40 分，4 向听 28 分，5 向听 16 分，6 向听 4 分）。"),
      h("li", {}, h("b", { text: "有效进张效率分（最高 +14 分）" }), "：统计 34 种牌中所有能减少向听数的剩余可用枚数总和 u（扣除自身手牌与已翻宝牌指示牌），得分为 min(14, u / 56 × 14)。"),
      h("li", {}, h("b", { text: "打点潜力加分（两项合计最高 +22 分）" }), "：每张宝牌或赤宝牌加 4.5 分（赤五兼宝牌时叠加计算，单项上限 +18 分）；三元牌与场风/自风役牌每组对子加 3 分、暗刻加 5 分（连风牌按两份计，单项上限 +10 分）。"),
      h("li", {}, h("b", { text: "孤张字牌扣分（最多 −6 分）" }), "：每张既非对子/刻子也非宝牌的孤立字牌扣 1.2 分。"),
    ),
    h("h2", { text: "项目仓库与版本信息" }),
    h(
      "ul",
      {},
      h(
        "li",
        {},
        h("b", { text: "GitHub 仓库：" }),
        h("a", {
          class: "readme-link",
          text: REPO_URL,
          attrs: { href: REPO_URL, target: "_blank", rel: "noopener noreferrer" },
        }),
      ),
      h(
        "li",
        {},
        h("b", { text: "Release 版本：" }),
        "当前暂无正式 Release（开发中版本），后续发布将同步于 ",
        h("a", {
          class: "readme-link",
          text: "GitHub Releases",
          attrs: { href: RELEASE_URL, target: "_blank", rel: "noopener noreferrer" },
        }),
        "。",
      ),
    ),
  );
}

function toolsReadme(): HTMLElement {
  return h(
    "article",
    { class: "readme-doc" },
    h("h1", { text: "立直麻将工具箱 · 使用说明" }),
    h("p", {
      text: "本页提供「听牌 / 何切」与「和牌算点」两项离线计算工具，均严格基于天凤四麻规则计算。",
    }),
    h("h2", { text: "1. 听牌与向听计算（支持 13 / 14 张）" }),
    h(
      "ul",
      {},
      h("li", {}, h("b", { text: "输入 13 张等效牌" }), "：若已听牌，将显示「听牌」及所听的全部待牌；若尚未听牌，仅计算并显示当前向听数（如一向听、两向听）。"),
      h("li", {}, h("b", { text: "输入 14 张等效牌" }), "：首先判断是否已经构成和牌型（若已和牌则直接提示「已和牌」，不再给出何切）；否则仅基于理论牌效率，输出最优切法（存在并列最优时会一并列出；若切后听牌，将附带所听待牌）。"),
      h("li", {}, h("b", { text: "副露选择" }), "：切换添加目标为「副露」并选择「吃 / 碰 / 明杠 / 暗杠」后点击牌面即可添加，副露会自动紧贴显示在手牌右侧。选择「吃」时仅保留可作为顺子最小张的 1–7 数牌。"),
    ),
    h("h2", { text: "2. 和牌算点计算器" }),
    h(
      "ul",
      {},
      h("li", {}, h("b", { text: "和牌张规则" }), "：前 13 张有效牌会自动理牌排序，最后填入的第 14 张固定孤立于最右侧作为和牌张（无需单独切换和牌张入口）。"),
      h("li", {}, h("b", { text: "宝牌与里宝牌" }), "：通过上方「宝牌指示」「里宝牌指示」目标按钮点选对应指示牌，各最多 5 张；点击已填入的牌可移除。"),
      h("li", {}, h("b", { text: "场况设置" }), "：支持配置场风、自风、本场、供托以及自摸 / 立直 / 双立直 / 一发 / 岭上 / 抢杠 / 海底 / 河底 / 天地和，自动计算役种、番符与各方应付点数。"),
    ),
  );
}

export function guideModal(): HTMLElement | null {
  if (!ui.guideOpen) return null;
  const isTools = ui.guideScope === "tools";
  let overlay!: HTMLElement;
  const dismiss = (): void => closeOverlayAnimated(overlay, closeGuide);

  overlay = h(
    "div",
    {
      class: "overlay modal-enter",
      on: {
        click: (event) => {
          if (event.target === event.currentTarget) dismiss();
        },
      },
    },
    h(
      "div",
      { class: "modal guide-modal" },
      h(
        "header",
        { class: "modal-head" },
        h("h3", { text: isTools ? "工具箱说明" : "关于 AkaFox" }),
        h(
          "button",
          {
            class: "ui-icon-btn",
            style: { width: "30px", height: "30px" },
            title: "关闭 (Esc)",
            attrs: { type: "button", "aria-label": "关闭" },
            on: { click: dismiss },
          },
          lucideEl(X, 16, 2),
        ),
      ),
      h("div", { class: "modal-body guide-doc-body" }, isTools ? toolsReadme() : productReadme()),
    ),
  );
  return overlay;
}
