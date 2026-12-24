"""Composable template-based mahjong commentary generator (V1).

Zero-LLM, zero-hallucination, millisecond-latency natural-language explainer
built on top of the deterministic Evidence Pack (`explain_evidence.py`).

Design highlights:
- 8 composable atomic reason modules (`efficiency_loss`, `wait_shape`,
  `defense_safety`, `push_fold_eval`, `value_yaku`, `riichi_judgment`,
  `call_judgment`, `score_condition`).
- Each module scores the core conflict quantitatively; the router selects the
  Top 1~2 highest-impact reasons to synthesize a concise 2~3 sentence Chinese
  commentary (no rambling hand recitations).
- Structured output (`headline`, `summary`, `reasons: [{tag, tag_label, weight,
  params, text}]`, optional `evidence`) is i18n-ready and exposes an
  `ExplanationRenderer` protocol for future tiny-model reranking/polishing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .explain_evidence import extract_evidence

EXPLAINER_VERSION = "v1"

TAG_LABELS_ZH: dict[str, str] = {
    "efficiency_loss": "牌效",
    "wait_shape": "形质",
    "defense_safety": "防守",
    "push_fold_eval": "攻守",
    "value_yaku": "打点",
    "riichi_judgment": "立直",
    "call_judgment": "鸣牌",
    "score_condition": "顺位",
}

_YAKU_POTENTIAL_ZH: dict[str, str] = {
    "tanyao": "断幺",
    "tanyao_possible": "断幺",
    "yakuhai": "役牌",
    "yakuhai_pair": "役牌",
    "pinfu": "平和",
    "honitsu": "混一色",
    "chinitsu": "清一色",
    "chiitoi": "七对子",
}

_SHANTEN_ZH = {
    0: "听牌",
    1: "一向听",
    2: "两向听",
    3: "三向听",
    4: "四向听",
    5: "五向听",
    6: "六向听",
}


def _shanten_cn(shanten: int) -> str:
    return _SHANTEN_ZH.get(shanten, f"{shanten}向听")


def _pct_int(prob: float | None) -> str:
    if prob is None:
        return ""
    return f"{round(float(prob) * 100)}%"


@dataclass
class ReasonDraft:
    tag: str
    weight: float
    headline: str
    text: str
    params: dict[str, Any]
    recommendation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tag": self.tag,
            "tag_label": TAG_LABELS_ZH.get(self.tag, self.tag),
            "weight": round(self.weight, 3),
            "params": self.params,
            "text": self.text,
        }


class ExplanationRenderer(Protocol):
    """Extension hook for future i18n renderers or tiny-model polishers."""

    def render(
        self,
        evidence: dict[str, Any],
        reasons: list[ReasonDraft],
        headline: str,
        locale: str = "zh-CN",
    ) -> str: ...


class TemplateRenderer:
    """Default deterministic zh-CN renderer composing 1~2 top reasons cleanly."""

    def render(
        self,
        evidence: dict[str, Any],
        reasons: list[ReasonDraft],
        headline: str,
        locale: str = "zh-CN",
    ) -> str:
        _ = (headline, locale)
        if not reasons:
            pair = evidence["action_pair"]
            chosen_lbl = pair["chosen"].get("label", "实际选择")
            best_lbl = pair["best"].get("label", "AI 推荐")
            return f"此处局面较为接近，AI 更倾向 {best_lbl} 而非 {chosen_lbl}。"

        primary = reasons[0]
        parts: list[str] = [primary.text.rstrip("。；;")]
        if len(reasons) >= 2:
            sec = reasons[1]
            sec_text = sec.text.rstrip("。；;")
            if sec_text and sec_text not in parts[0]:
                parts.append(sec_text)

        body = "；".join(parts) + "。"
        rec = primary.recommendation.strip()
        if not rec and len(reasons) >= 2:
            rec = reasons[1].recommendation.strip()
        if rec:
            rec = rec.rstrip("。") + "。"
            if rec not in body:
                return f"{body}{rec}"
        return body


_DEFAULT_RENDERER = TemplateRenderer()


# ----------------------------------------------------------- atomic reasoners


def _threat_desc(safety: dict[str, Any], threats: list[dict[str, Any]]) -> str:
    rel = safety.get("worst_opp_rel") or "对手"
    seat = safety.get("worst_opp_seat")
    t_obj = next((t for t in threats if t["seat"] == seat), None)
    if safety.get("worst_opp_riichi"):
        b_tp = safety.get("worst_opp_tenpai")
        if b_tp is not None and b_tp >= 0.85:
            return f"{rel}已立直"
        return f"{rel}已立直"
    if t_obj is not None:
        b_tp = t_obj.get("belief_tenpai")
        melds = int(t_obj.get("open_melds", 0))
        if b_tp is not None and b_tp >= 0.50:
            if melds >= 1:
                return f"{rel}{melds}副露（听牌率 {_pct_int(b_tp)}）"
            return f"{rel}疑似听牌（听牌率 {_pct_int(b_tp)}）"
        if melds >= 2:
            return f"{rel}已{melds}副露逼近"
    return f"{rel}进攻态势明显"


def _reason_defense_and_push_fold(evidence: dict[str, Any]) -> list[ReasonDraft]:
    pair = evidence["action_pair"]
    if pair["category"] != "discard_vs_discard":
        return []

    ctx = evidence["context"]
    threats = evidence["threats"]
    chosen = pair["chosen"]
    best = pair["best"]
    cs = chosen["safety"]
    bs = best["safety"]
    if not cs["has_threat"]:
        return []

    risk_diff = float(cs["worst_risk"]) - float(bs["worst_risk"])
    drafts: list[ReasonDraft] = []

    # Case 1: Human played risky tile, AI played clearly safer tile
    if risk_diff >= 0.25 and cs["worst_risk"] >= 0.40:
        t_desc = _threat_desc(cs, threats)
        c_tile = chosen["tile_cn"]
        b_tile = best["tile_cn"]
        c_tier = cs["worst_tier_cn"]
        b_tier = bs["worst_tier_cn"]
        b_wait = cs.get("worst_belief_wait_prob")

        # Weight calculation
        weight = 0.62 + min(0.32, risk_diff * 0.45)
        if cs["worst_opp_riichi"] and bs["is_safe_to_all"]:
            weight = max(weight, 0.90)
        if b_wait is not None and b_wait >= 0.20:
            weight = min(0.97, weight + 0.06)

        wait_note = ""
        if b_wait is not None and b_wait >= 0.18:
            wait_note = f"（读牌待牌概率 {_pct_int(b_wait)}）"

        is_fold = best["shanten"] > chosen["shanten"] or best["shanten"] > ctx["min_possible_shanten"]
        best_safe_desc = (
            f"相对更安全的老头牌 {b_tile}"
            if bs["worst_tier"] == "musuji_19"
            else f"相对更安全的 {b_tile}"
            if bs["worst_tier"].startswith("musuji_") or bs["worst_tier"] == "suji_half"
            else f"{b_tier} {b_tile}"
        )
        if is_fold:
            headline = "危险张强攻，宜防守弃和"
            text = f"{t_desc}，切{c_tier} {c_tile} 放铳风险过高{wait_note}"
            rec = f"AI 选择切{best_safe_desc} 弃和避险"
            drafts.append(
                ReasonDraft(
                    tag="defense_safety",
                    weight=weight,
                    headline=headline,
                    text=text,
                    params={
                        "threat": t_desc,
                        "chosen_tile": chosen["tile"],
                        "chosen_tier": cs["worst_tier"],
                        "best_tile": best["tile"],
                        "best_tier": bs["worst_tier"],
                        "risk_diff": round(risk_diff, 3),
                        "belief_wait_prob": b_wait,
                        "mode": "fold",
                    },
                    recommendation=rec,
                )
            )
            # Add push_fold context explaining why own hand wasn't worth pushing
            if chosen["shanten"] >= 1:
                pf_text = (
                    f"自家仅{_shanten_cn(chosen['shanten'])}且未听牌，强行对攻得不偿失"
                    if chosen["dora_kept"] <= 2
                    else f"自家仍处{_shanten_cn(chosen['shanten'])}，对攻回报不足以覆盖放铳风险"
                )
                drafts.append(
                    ReasonDraft(
                        tag="push_fold_eval",
                        weight=min(0.84, weight - 0.08),
                        headline="手牌未听，不宜对攻",
                        text=pf_text,
                        params={
                            "self_shanten": chosen["shanten"],
                            "dora_kept": chosen["dora_kept"],
                            "stance": "fold",
                        },
                    )
                )
            elif chosen["shanten"] == 0 and not chosen["is_good_wait"] and chosen["dora_kept"] <= 1:
                drafts.append(
                    ReasonDraft(
                        tag="push_fold_eval",
                        weight=0.76,
                        headline="低打点愚形不宜硬攻",
                        text=f"自家虽听牌但为{chosen['wait_shape_cn']}愚形（仅 {chosen['ukeire_total']} 枚），硬攻性价比偏低",
                        params={
                            "wait_shape": chosen["wait_shape"],
                            "ukeire": chosen["ukeire_total"],
                            "dora_kept": chosen["dora_kept"],
                            "stance": "fold",
                        },
                    )
                )
        else:
            headline = "有更安全切牌可兜牌"
            text = f"{t_desc}，切{c_tier} {c_tile} 风险偏高{wait_note}"
            if best["shanten"] == chosen["shanten"]:
                rec = f"AI 改切{best_safe_desc}，在维持{_shanten_cn(best['shanten'])}的同时兼顾防守"
            else:
                rec = f"AI 改切{best_safe_desc}，既更安全又推进了手牌"
            drafts.append(
                ReasonDraft(
                    tag="defense_safety",
                    weight=weight,
                    headline=headline,
                    text=text,
                    params={
                        "threat": t_desc,
                        "chosen_tile": chosen["tile"],
                        "chosen_tier": cs["worst_tier"],
                        "best_tile": best["tile"],
                        "best_tier": bs["worst_tier"],
                        "risk_diff": round(risk_diff, 3),
                        "belief_wait_prob": b_wait,
                        "mode": "mawashi",
                    },
                    recommendation=rec,
                )
            )

    # Case 2: Human over-folded (safer discard, but retreated shanten when AI pushed)
    elif risk_diff <= -0.20 and chosen["shanten"] > best["shanten"]:
        b_tile = best["tile_cn"]
        c_tile = chosen["tile_cn"]
        if best["shanten"] == 0 and (best["is_good_wait"] or best["dora_kept"] >= 2 or ctx["is_oya"]):
            qual = (
                f"{best['wait_shape_cn']}听牌（{best['ukeire_total']} 枚）"
                if best["is_good_wait"]
                else f"带 {best['dora_kept']} 宝牌的听牌"
            )
            drafts.append(
                ReasonDraft(
                    tag="push_fold_eval",
                    weight=0.88,
                    headline="过早弃和，应保持进攻",
                    text=f"自家已有{qual}，切 {c_tile} 退回{_shanten_cn(chosen['shanten'])}过于保守",
                    params={
                        "chosen_tile": chosen["tile"],
                        "best_tile": best["tile"],
                        "best_shanten": best["shanten"],
                        "chosen_shanten": chosen["shanten"],
                        "stance": "push",
                    },
                    recommendation=f"AI 选择切 {b_tile} 继续对攻争和",
                )
            )
        elif ctx["riichi_count"] == 0 and chosen["shanten"] > best["shanten"]:
            drafts.append(
                ReasonDraft(
                    tag="push_fold_eval",
                    weight=0.78,
                    headline="威胁尚可控，退守过早",
                    text=f"场上尚无立直压迫，切 {c_tile} 退回{_shanten_cn(chosen['shanten'])}损失进攻节奏",
                    params={
                        "chosen_tile": chosen["tile"],
                        "best_tile": best["tile"],
                        "stance": "push",
                    },
                    recommendation=f"AI 选择切 {b_tile} 维持{_shanten_cn(best['shanten'])}（{best['ukeire_total']} 枚进张）",
                )
            )

    return drafts


def _reason_efficiency_and_shape(evidence: dict[str, Any]) -> list[ReasonDraft]:
    pair = evidence["action_pair"]
    if pair["category"] != "discard_vs_discard":
        return []

    chosen = pair["chosen"]
    best = pair["best"]
    c_tile = chosen["tile_cn"]
    b_tile = best["tile_cn"]
    sh_diff = int(chosen["shanten"]) - int(best["shanten"])
    uk_diff = int(best["ukeire_total"]) - int(chosen["ukeire_total"])
    drafts: list[ReasonDraft] = []

    # 1. Shanten regression (human retreated compared to AI)
    if sh_diff > 0:
        if best["shanten"] == 0:
            headline = "错失听牌机会"
            wait_note = f"{best['wait_shape_cn']}听牌（{best['ukeire_total']} 枚）"
            text = f"切 {c_tile} 错失听牌、退回{_shanten_cn(chosen['shanten'])}"
            rec = f"AI 推荐切 {b_tile} 直接{wait_note}"
            weight = 0.91
        else:
            headline = "向听数倒退"
            text = (
                f"切 {c_tile} 会退回{_shanten_cn(chosen['shanten'])}，"
                f"拖慢进张速度"
            )
            rec = (
                f"AI 推荐切 {b_tile} 维持{_shanten_cn(best['shanten'])}"
                f"（有效进张 {best['ukeire_total']} 枚）"
            )
            weight = 0.86
        drafts.append(
            ReasonDraft(
                tag="efficiency_loss",
                weight=weight,
                headline=headline,
                text=text,
                params={
                    "chosen_tile": chosen["tile"],
                    "best_tile": best["tile"],
                    "chosen_shanten": chosen["shanten"],
                    "best_shanten": best["shanten"],
                    "best_ukeire": best["ukeire_total"],
                },
                recommendation=rec,
            )
        )
        return drafts

    # 2. Equal shanten at tenpai: furiten / wait shape / wait count
    if sh_diff == 0 and best["shanten"] == 0:
        if chosen["is_furiten"] and not best["is_furiten"]:
            drafts.append(
                ReasonDraft(
                    tag="wait_shape",
                    weight=0.93,
                    headline="避免振听听牌",
                    text=f"切 {c_tile} 会形成振听听牌，只能自摸和了",
                    params={
                        "chosen_tile": chosen["tile"],
                        "best_tile": best["tile"],
                        "furiten": True,
                    },
                    recommendation=f"AI 推荐切 {b_tile} 保持无振听{best['wait_shape_cn']}（{best['ukeire_total']} 枚）",
                )
            )
        elif not chosen["is_good_wait"] and best["is_good_wait"]:
            drafts.append(
                ReasonDraft(
                    tag="wait_shape",
                    weight=0.87,
                    headline="听牌形质明显偏弱",
                    text=(
                        f"切 {c_tile} 仅留{chosen['wait_shape_cn']}愚形（{chosen['ukeire_total']} 枚），"
                        f"和牌率偏低"
                    ),
                    params={
                        "chosen_shape": chosen["wait_shape"],
                        "best_shape": best["wait_shape"],
                        "chosen_ukeire": chosen["ukeire_total"],
                        "best_ukeire": best["ukeire_total"],
                    },
                    recommendation=f"AI 推荐切 {b_tile} 留{best['wait_shape_cn']}好形（{best['ukeire_total']} 枚）",
                )
            )
        elif uk_diff >= 2:
            drafts.append(
                ReasonDraft(
                    tag="wait_shape",
                    weight=min(0.84, 0.64 + uk_diff * 0.04),
                    headline="待牌枚数更少",
                    text=(
                        f"切 {c_tile} 听牌剩余仅 {chosen['ukeire_total']} 枚，"
                        f"比切 {b_tile}（{best['ukeire_total']} 枚）少了 {uk_diff} 枚"
                    ),
                    params={
                        "chosen_ukeire": chosen["ukeire_total"],
                        "best_ukeire": best["ukeire_total"],
                        "diff": uk_diff,
                    },
                    recommendation=f"AI 优先切 {b_tile} 争取更宽待牌",
                )
            )
        return drafts

    # 3. Equal shanten (>= 1): raw ukeire & 1-shanten good-shape ukeire
    if sh_diff == 0:
        if uk_diff >= 4:
            weight = min(0.88, 0.62 + uk_diff * 0.022)
            drafts.append(
                ReasonDraft(
                    tag="efficiency_loss",
                    weight=weight,
                    headline="有效进张损失明显",
                    text=(
                        f"切 {c_tile} 相比切 {b_tile} 少了 {uk_diff} 枚有效进张"
                        f"（{chosen['ukeire_total']} 枚 vs {best['ukeire_total']} 枚）"
                    ),
                    params={
                        "chosen_tile": chosen["tile"],
                        "best_tile": best["tile"],
                        "shanten": best["shanten"],
                        "chosen_ukeire": chosen["ukeire_total"],
                        "best_ukeire": best["ukeire_total"],
                        "diff": uk_diff,
                    },
                    recommendation=f"AI 推荐切 {b_tile} 保留最宽{_shanten_cn(best['shanten'])}进张",
                )
            )
        elif (
            best["shanten"] == 1
            and best.get("good_tenpai_ukeire") is not None
            and chosen.get("good_tenpai_ukeire") is not None
            and (int(best["good_tenpai_ukeire"]) - int(chosen["good_tenpai_ukeire"])) >= 4
        ):
            g_best = int(best["good_tenpai_ukeire"])
            g_chosen = int(chosen["good_tenpai_ukeire"])
            g_diff = g_best - g_chosen
            drafts.append(
                ReasonDraft(
                    tag="wait_shape",
                    weight=min(0.82, 0.65 + g_diff * 0.02),
                    headline="好形一向听进张更优",
                    text=(
                        f"同为一向听，切 {c_tile} 的好形听牌进张偏少"
                        f"（好形进张 {g_chosen} 枚 vs 切 {b_tile} 的 {g_best} 枚）"
                    ),
                    params={
                        "chosen_good_ukeire": g_chosen,
                        "best_good_ukeire": g_best,
                        "diff": g_diff,
                    },
                    recommendation=f"AI 优先切 {b_tile} 锁定更易成好形听牌的搭子结构",
                )
            )
        elif uk_diff >= 1:
            drafts.append(
                ReasonDraft(
                    tag="efficiency_loss",
                    weight=0.45 + uk_diff * 0.05,
                    headline="进张略窄",
                    text=(
                        f"切 {c_tile} 有效进张略少"
                        f"（{chosen['ukeire_total']} 枚 vs 切 {b_tile} 的 {best['ukeire_total']} 枚）"
                    ),
                    params={
                        "chosen_tile": chosen["tile"],
                        "best_tile": best["tile"],
                        "chosen_ukeire": chosen["ukeire_total"],
                        "best_ukeire": best["ukeire_total"],
                        "diff": uk_diff,
                    },
                    recommendation=f"AI 推荐切 {b_tile} 保持更优牌效",
                )
            )

    # 4. Human actually had lower shanten than AI, and no defense reason (AI broke tenpai/1-shanten for shape/value)
    if sh_diff < 0 and not best["safety"]["has_threat"]:
        if chosen["shanten"] == 0 and not chosen["is_good_wait"] and best["shanten"] == 1:
            drafts.append(
                ReasonDraft(
                    tag="wait_shape",
                    weight=0.72,
                    headline="低质愚形听牌宜外拆改良",
                    text=(
                        f"切 {c_tile} 虽即刻听牌但仅{chosen['wait_shape_cn']}（{chosen['ukeire_total']} 枚），"
                        f"后续改良空间小"
                    ),
                    params={
                        "chosen_shape": chosen["wait_shape"],
                        "chosen_ukeire": chosen["ukeire_total"],
                    },
                    recommendation=f"AI 选择切 {b_tile} 暂缓听牌，以宽进张一向听（{best['ukeire_total']} 枚）寻求好形或高打点",
                )
            )

    return drafts


def _reason_value_and_yaku(evidence: dict[str, Any]) -> list[ReasonDraft]:
    pair = evidence["action_pair"]
    if pair["category"] != "discard_vs_discard":
        return []

    chosen = pair["chosen"]
    best = pair["best"]
    c_tile = chosen["tile_cn"]
    b_tile = best["tile_cn"]
    drafts: list[ReasonDraft] = []

    # 1. Discarded red 5 instead of normal 5 of the same suit
    if chosen["tid"] == best["tid"] and chosen["is_aka"] and not best["is_aka"]:
        drafts.append(
            ReasonDraft(
                tag="value_yaku",
                weight=0.99,
                headline="误切赤宝牌",
                text=f"手牌同时有普通 {b_tile}，切出 {c_tile} 白白损失 1 番赤宝牌",
                params={"chosen_tile": chosen["tile"], "best_tile": best["tile"]},
                recommendation=f"应改切普通 {b_tile} 保留宝牌打点",
            )
        )
        return drafts

    # 2. Dora dropped unnecessarily
    dora_loss = int(chosen["dora_dropped"]) - int(best["dora_dropped"])
    if dora_loss > 0:
        # Don't scold dropping dora if AI only kept it because human folded
        if not (chosen["safety"]["has_threat"] and chosen["safety"]["worst_risk"] + 0.25 < best["safety"]["worst_risk"]):
            weight = min(0.89, 0.72 + dora_loss * 0.08)
            drafts.append(
                ReasonDraft(
                    tag="value_yaku",
                    weight=weight,
                    headline="过早切出宝牌损失打点",
                    text=f"切 {c_tile} 直接丢掉 {dora_loss} 枚宝牌打点",
                    params={
                        "chosen_tile": chosen["tile"],
                        "best_tile": best["tile"],
                        "dora_loss": dora_loss,
                    },
                    recommendation=f"AI 推荐改切 {b_tile} 保留宝牌（当前手牌 {best['dora_kept']} 宝牌）",
                )
            )

    # 3. Tenpai exact scoring difference
    cts = chosen.get("tenpai_score")
    bts = best.get("tenpai_score")
    if cts and bts:
        if not cts["dama_has_yaku"] and bts["dama_has_yaku"]:
            y_names = "、".join(bts["dama_yaku"][:2]) or "有效役种"
            drafts.append(
                ReasonDraft(
                    tag="value_yaku",
                    weight=0.88,
                    headline="切牌失去默听有役",
                    text=f"切 {c_tile} 后默听无役，失去灵活和牌手段",
                    params={"best_yaku": bts["dama_yaku"]},
                    recommendation=f"AI 推荐切 {b_tile} 保留{y_names}（默听 {bts['dama_min_han']} 番起）",
                )
            )
        else:
            han_diff = max(
                int(bts["dama_min_han"]) - int(cts["dama_min_han"]),
                int(bts["riichi_min_han"]) - int(cts["riichi_min_han"]),
            )
            if han_diff >= 1:
                y_diff = sorted(set(bts["riichi_yaku"] + bts["dama_yaku"]) - set(cts["riichi_yaku"] + cts["dama_yaku"]))
                y_note = f"（可保留{'、'.join(y_diff[:2])}）" if y_diff else ""
                drafts.append(
                    ReasonDraft(
                        tag="value_yaku",
                        weight=min(0.86, 0.70 + han_diff * 0.08),
                        headline="听牌打点受损",
                        text=f"切 {c_tile} 会比切 {b_tile} 少 {han_diff} 番打点{y_note}",
                        params={"han_diff": han_diff, "yaku_gained": y_diff},
                        recommendation=f"AI 推荐切 {b_tile} 维持更高和牌打点",
                    )
                )

    # 4. Pre-tenpai yaku potential loss
    c_yp = chosen["yaku_potential"]
    b_yp = best["yaku_potential"]
    lost_yaku: list[str] = []
    if best["shanten"] <= 2 and b_yp["tanyao_confirmed"] and not c_yp["tanyao_confirmed"]:
        lost_yaku.append("断幺")
    elif best["shanten"] <= 1 and b_yp["tanyao_possible"] and not c_yp["tanyao_possible"]:
        lost_yaku.append("断幺")
    if b_yp["yakuhai_confirmed"] and not c_yp["yakuhai_confirmed"]:
        lost_yaku.append("役牌")
    elif b_yp["yakuhai_pair"] and not c_yp["yakuhai_pair"] and not c_yp["yakuhai_confirmed"]:
        lost_yaku.append("役牌")
    if b_yp["chinitsu_possible"] and not c_yp["chinitsu_possible"]:
        lost_yaku.append("清一色")
    elif b_yp["honitsu_possible"] and not c_yp["honitsu_possible"]:
        lost_yaku.append("混一色")
    if b_yp["pinfu_possible"] and not c_yp["pinfu_possible"] and best["shanten"] <= 1:
        lost_yaku.append("平和")
    if b_yp["chiitoi_possible"] and not c_yp["chiitoi_possible"]:
        lost_yaku.append("七对子")

    if lost_yaku:
        # Higher weight if hand is open (needs yaku!) or low shanten
        is_open = evidence["context"]["open_meld_count"] > 0
        weight = 0.78 if is_open else 0.64 if best["shanten"] <= 1 else 0.56
        if "清一色" in lost_yaku or "混一色" in lost_yaku:
            weight = max(weight, 0.72)
        y_str = "、".join(lost_yaku[:2])
        if lost_yaku == ["断幺"] and b_yp["tanyao_confirmed"] and (best["tid"] in {0, 8, 9, 17, 18, 26} or best["tid"] >= 27):
            y_text = f"留着 {b_tile} 而切 {c_tile} 会错失确定断幺的机会"
        else:
            y_text = f"切 {c_tile} 会破坏{y_str}潜力"
        drafts.append(
            ReasonDraft(
                tag="value_yaku",
                weight=weight,
                headline=f"破坏{y_str}役种路线",
                text=y_text,
                params={"lost_yaku": lost_yaku, "chosen_tile": chosen["tile"], "best_tile": best["tile"]},
                recommendation=f"AI 推荐切 {b_tile} 保留{y_str}打点路线",
            )
        )

    return drafts


def _reason_riichi(evidence: dict[str, Any]) -> list[ReasonDraft]:
    pair = evidence["action_pair"]
    cat = pair["category"]
    if cat not in ("riichi_vs_other", "other_vs_riichi"):
        return []

    ctx = evidence["context"]
    threats = evidence["threats"]
    chosen = pair["chosen"]
    best = pair["best"]
    drafts: list[ReasonDraft] = []

    if cat == "riichi_vs_other":
        # Human chose riichi (37); AI chose a discard (dama or break tenpai / fold)
        r_disc = chosen.get("riichi_discard")
        b_tile = best["tile_cn"]
        if best["shanten"] == 0:
            # AI chose Dama!
            bts = best.get("tenpai_score") or {}
            dama_han = int(bts.get("dama_min_han", 0))
            if dama_han >= 4:
                text = f"手牌默听已达 {dama_han} 番满贯级打点，立直反而会逼退他家降低荣和率"
                headline = "高打点宜默听"
            elif not best["is_good_wait"] and bts.get("dama_has_yaku"):
                text = f"当前为{best['wait_shape_cn']}愚形（仅 {best['ukeire_total']} 枚）且默听有役，立直后无法换张改良或防守"
                headline = "愚形有役宜默听"
            elif best["safety"]["has_threat"]:
                t_desc = _threat_desc(best["safety"], threats)
                text = f"{t_desc}，此时立直将丧失防守退路"
                headline = "面对威胁宜默听"
            else:
                text = f"当前局况下立直收益有限，且会锁死手牌失去改良与退守空间"
                headline = "此局宜默听观望"
            drafts.append(
                ReasonDraft(
                    tag="riichi_judgment",
                    weight=0.88,
                    headline=headline,
                    text=text,
                    params={
                        "mode": "prefer_dama",
                        "best_tile": best["tile"],
                        "dama_min_han": dama_han,
                        "wait_shape": best["wait_shape"],
                        "ukeire": best["ukeire_total"],
                    },
                    recommendation=f"AI 推荐切 {b_tile} 默听（剩余 {best['ukeire_total']} 枚）",
                )
            )
        else:
            # AI broke tenpai (either folding or upgrading bad wait)
            bs = best["safety"]
            if bs["has_threat"] and bs["is_safe_to_all"] and r_disc and r_disc["safety"]["worst_risk"] >= 0.40:
                t_desc = _threat_desc(r_disc["safety"], threats)
                drafts.append(
                    ReasonDraft(
                        tag="riichi_judgment",
                        weight=0.90,
                        headline="立直风险过高，宜兜牌避险",
                        text=f"{t_desc}，立直需切出危险张 {r_disc['tile_cn']} 且后续无法弃和",
                        params={"mode": "avoid_riichi_fold", "best_tile": best["tile"]},
                        recommendation=f"AI 选择切{bs['worst_tier_cn']} {b_tile} 暂缓进攻、保全防守",
                    )
                )
            else:
                r_shape = r_disc["wait_shape_cn"] if r_disc else "愚形"
                r_uk = r_disc["ukeire_total"] if r_disc else 0
                drafts.append(
                    ReasonDraft(
                        tag="riichi_judgment",
                        weight=0.85,
                        headline="劣质听牌不宜勉强立直",
                        text=(
                            f"即刻立直仅能形成{r_shape}听牌（剩余 {r_uk} 枚），"
                            f"一旦立直即锁死手牌且难和出"
                        ),
                        params={
                            "mode": "avoid_bad_riichi",
                            "riichi_shape": r_disc["wait_shape"] if r_disc else "unknown",
                            "riichi_ukeire": r_uk,
                            "best_tile": best["tile"],
                            "best_ukeire": best["ukeire_total"],
                        },
                        recommendation=(
                            f"AI 倾向切 {b_tile} 暂退{_shanten_cn(best['shanten'])}"
                            f"（进张 {best['ukeire_total']} 枚）等待更好形听牌"
                        ),
                    )
                )
        return drafts

    # cat == "other_vs_riichi": Human discarded (dama or folded), AI wanted riichi!
    r_disc = best.get("riichi_discard")
    c_tile = chosen["tile_cn"]
    if chosen["shanten"] == 0:
        cts = chosen.get("tenpai_score") or {}
        if not cts.get("dama_has_yaku"):
            drafts.append(
                ReasonDraft(
                    tag="riichi_judgment",
                    weight=0.94,
                    headline="默听无役，应果断立直",
                    text=f"切 {c_tile} 默听无役，无法荣和且错失立直压制力",
                    params={"mode": "must_riichi_no_yaku", "chosen_tile": chosen["tile"]},
                    recommendation=f"AI 推荐直接立直（{chosen['wait_shape_cn']} {chosen['ukeire_total']} 枚），争取立直+一发+里宝牌收益",
                )
            )
        else:
            dama_han = int(cts.get("dama_min_han", 1))
            shape_note = f"{chosen['wait_shape_cn']}（{chosen['ukeire_total']} 枚）"
            drafts.append(
                ReasonDraft(
                    tag="riichi_judgment",
                    weight=0.86,
                    headline="应果断立直放大打点",
                    text=f"手牌为{shape_note}听牌但默听仅 {dama_han} 番，切 {c_tile} 默听打点偏低",
                    params={
                        "mode": "prefer_riichi_value",
                        "dama_han": dama_han,
                        "wait_shape": chosen["wait_shape"],
                        "ukeire": chosen["ukeire_total"],
                    },
                    recommendation="AI 推荐直接立直，借助立直、一发与里宝牌提升打点并施压他家",
                )
            )
    else:
        r_shape = r_disc["wait_shape_cn"] if r_disc else "听牌"
        r_uk = r_disc["ukeire_total"] if r_disc else 0
        drafts.append(
            ReasonDraft(
                tag="riichi_judgment",
                weight=0.87,
                headline="错失先制立直时机",
                text=f"手牌已可立直形成{r_shape}（{r_uk} 枚），切 {c_tile} 退回{_shanten_cn(chosen['shanten'])}过于保守",
                params={"mode": "prefer_riichi_over_retreat", "chosen_tile": chosen["tile"]},
                recommendation="AI 推荐果断立直抢占先手",
            )
        )
    _ = ctx
    return drafts


def _reason_calls_and_kan(evidence: dict[str, Any]) -> list[ReasonDraft]:
    pair = evidence["action_pair"]
    cat = pair["category"]
    if cat not in (
        "call_vs_pass",
        "pass_vs_call",
        "kan_vs_pass",
        "pass_vs_kan",
        "self_kan_vs_discard",
        "discard_vs_self_kan",
        "call_vs_call",
    ):
        return []

    ctx = evidence["context"]
    threats = evidence["threats"]
    chosen = pair["chosen"]
    best = pair["best"]
    drafts: list[ReasonDraft] = []

    if cat == "call_vs_pass":
        # Human called chi/pon; AI passed
        c_sh = int(chosen.get("shanten", ctx["self_shanten"]))
        p_sh = int(best.get("shanten", ctx["self_shanten"]))
        sh_gain = p_sh - c_sh
        called_cn = chosen.get("called_tile_cn") or ctx.get("called_tile_cn") or "此张"
        verb = "碰" if chosen["kind"] == "pon" else "吃"
        yp = chosen.get("yaku_potential") or {}
        reasons_bits: list[str] = []
        high_t = next((t for t in threats if t["danger_level"] == "high"), None) if ctx["high_threat_count"] > 0 else None
        if sh_gain <= 0:
            reasons_bits.append(f"向听数未推进（仍为{_shanten_cn(c_sh)}）")
        elif c_sh >= 2:
            reasons_bits.append(f"仍处{_shanten_cn(c_sh)}、距听牌尚远")
        if high_t is not None:
            t_state = "已立直" if high_t["riichi"] else "已逼近听牌"
            reasons_bits.append(f"面对{high_t['rel']}{t_state}会大幅削弱防守手牌")
        elif not yp.get("open_yaku_ready") and not yp.get("open_yaku_path"):
            reasons_bits.append("副露后缺乏明确役种")
        elif not yp.get("open_yaku_ready") and best.get("is_menzen"):
            reasons_bits.append("过早失去门清立直打点与防守退路")
        elif best.get("is_menzen") and sh_gain <= 1 and c_sh >= 1:
            reasons_bits.append("失去门清立直潜力且防守手牌变短")

        detail = "，".join(reasons_bits[:2]) or "收益不足且损失门清与防守空间"
        headline = "不宜强行副露" if c_sh >= 2 or sh_gain <= 0 else "过早副露损失门清"
        drafts.append(
            ReasonDraft(
                tag="call_judgment",
                weight=0.88 if (sh_gain <= 0 or c_sh >= 2) else 0.80,
                headline=headline,
                text=f"{verb} {called_cn} 后{detail}",
                params={
                    "mode": "avoid_call",
                    "verb": verb,
                    "called_tile": chosen.get("called_tile"),
                    "shanten_before": p_sh,
                    "shanten_after": c_sh,
                    "open_yaku_ready": yp.get("open_yaku_ready"),
                },
                recommendation="AI 倾向先过牌保持门清与手牌灵活度",
            )
        )
        return drafts

    if cat == "pass_vs_call":
        # Human passed; AI called chi/pon
        b_sh = int(best.get("shanten", ctx["self_shanten"]))
        p_sh = int(chosen.get("shanten", ctx["self_shanten"]))
        sh_gain = p_sh - b_sh
        called_cn = best.get("called_tile_cn") or ctx.get("called_tile_cn") or "此张"
        verb = "碰" if best["kind"] == "pon" else "吃"
        yp = best.get("yaku_potential") or {}

        highlights: list[str] = []
        if best.get("is_yakuhai_call"):
            highlights.append("直接确定役牌")
        if b_sh == 0:
            highlights.append(f"立刻进入听牌（{best.get('wait_shape_cn', '')} {best.get('ukeire_total', 0)} 枚）")
        elif sh_gain >= 1:
            highlights.append(f"提速至{_shanten_cn(b_sh)}（有效进张 {best.get('ukeire_total', 0)} 枚）")
        if not best.get("is_yakuhai_call") and yp.get("tanyao_confirmed"):
            highlights.append("保底断幺役种")
        if int(best.get("dora_total", 0)) >= 2:
            highlights.append(f"手牌自带 {best['dora_total']} 宝牌")

        benefit = "并".join(highlights[:2]) or f"可明显提速至{_shanten_cn(b_sh)}"
        headline = "应果断鸣牌听牌" if b_sh == 0 else "应鸣牌提速"
        drafts.append(
            ReasonDraft(
                tag="call_judgment",
                weight=0.90 if (b_sh == 0 or best.get("is_yakuhai_call")) else 0.82,
                headline=headline,
                text=f"此处过牌错失抢先提速窗口，{verb} {called_cn} 可{benefit}",
                params={
                    "mode": "should_call",
                    "verb": verb,
                    "called_tile": best.get("called_tile"),
                    "shanten_before": p_sh,
                    "shanten_after": b_sh,
                    "is_yakuhai_call": best.get("is_yakuhai_call"),
                },
                recommendation=f"AI 推荐果断{verb} {called_cn} 加快和牌节奏",
            )
        )
        return drafts

    if cat in ("kan_vs_pass", "self_kan_vs_discard"):
        is_daiminkan = cat == "kan_vs_pass"
        sub = "大明杠" if is_daiminkan else ("加杠" if chosen.get("kan_subkind") == "kakan" else "暗杠")
        tile_cn = (
            chosen.get("called_tile_cn")
            if is_daiminkan
            else chosen.get("tile_cn") or ""
        )
        risks: list[str] = ["会翻出新宝牌给他家增番"]
        if is_daiminkan:
            risks.append("损失门清与防守手牌")
        elif chosen.get("kan_subkind") == "kakan":
            risks.append("存在被抢杠的风险")
        if ctx["high_threat_count"] > 0:
            risks.insert(0, "场上已有立直/听牌威胁")
        elif ctx["self_shanten"] >= 2:
            risks.append(f"且自家仍处{_shanten_cn(ctx['self_shanten'])}、自身受益有限")

        rec = "AI 倾向过牌不杠" if is_daiminkan else f"AI 倾向直接{best['label']}，不开杠"
        prefix = f"{sub} {tile_cn} 时" if tile_cn else f"{sub}时"
        drafts.append(
            ReasonDraft(
                tag="call_judgment",
                weight=0.87,
                headline=f"{sub}风险大于收益",
                text=f"{prefix}{'，'.join(risks[:2])}",
                params={"mode": "avoid_kan", "kan_kind": sub, "tile": tile_cn},
                recommendation=rec,
            )
        )
        return drafts

    if cat in ("pass_vs_kan", "discard_vs_self_kan"):
        drafts.append(
            ReasonDraft(
                tag="call_judgment",
                weight=0.78,
                headline="可开杠扩大打点与摸牌机会",
                text="手牌进张紧凑且场上风险可控，开杠可增加符数/宝牌潜力并多一次岭上摸牌",
                params={"mode": "should_kan"},
                recommendation=f"AI 推荐选择 {best['label']}",
            )
        )
        return drafts

    if cat == "call_vs_call":
        c_sh = int(chosen.get("shanten", 8))
        b_sh = int(best.get("shanten", 8))
        c_uk = int(chosen.get("ukeire_total", 0))
        b_uk = int(best.get("ukeire_total", 0))
        c_cons = "、".join(chosen.get("consumed_cn") or [])
        b_cons = "、".join(best.get("consumed_cn") or [])
        c_dora = int(chosen.get("dora_total", 0))
        b_dora = int(best.get("dora_total", 0))
        called_cn = chosen.get("called_tile_cn") or ""
        if b_sh < c_sh:
            text = f"用 {c_cons} 吃 {called_cn} 后为{_shanten_cn(c_sh)}，不如用 {b_cons} 吃直接进至{_shanten_cn(b_sh)}"
        elif b_uk > c_uk + 2:
            text = f"用 {c_cons} 吃 {called_cn} 后有效进张偏窄（{c_uk} 枚 vs {b_uk} 枚）"
        elif b_dora > c_dora:
            text = f"用 {c_cons} 吃 {called_cn} 未能保留更优的宝牌/搭子结构"
        else:
            text = f"同样鸣牌 {called_cn}，用 {c_cons} 吃会拆弱手牌剩余搭子形质"
        drafts.append(
            ReasonDraft(
                tag="call_judgment",
                weight=0.84,
                headline="吃牌搭子选择欠佳",
                text=text,
                params={
                    "mode": "call_choice",
                    "chosen_consumed": chosen.get("consumed_cn"),
                    "best_consumed": best.get("consumed_cn"),
                    "chosen_ukeire": c_uk,
                    "best_ukeire": b_uk,
                },
                recommendation=f"AI 推荐用 {b_cons} 吃（{best['label']}），保留更宽进张与役种路线",
            )
        )
        return drafts

    return drafts


def _reason_score_condition(evidence: dict[str, Any]) -> list[ReasonDraft]:
    """Supporting modifier for late-south / all-last rank conditions or rich kyotaku."""
    ctx = evidence["context"]
    pair = evidence["action_pair"]
    chosen = pair["chosen"]
    best = pair["best"]
    drafts: list[ReasonDraft] = []

    if ctx["is_south_late"]:
        stage = "南四局（All Last）" if ctx["is_all_last"] else "南局尾盘"
        rank = ctx["self_rank"]
        if (
            rank == 1
            and ctx["gap_to_below"] >= 3000
            and pair["category"] == "discard_vs_discard"
            and best["safety"]["worst_risk"] + 0.15 < chosen["safety"]["worst_risk"]
        ):
            drafts.append(
                ReasonDraft(
                    tag="score_condition",
                    weight=0.52,
                    headline="领先保位优先避铳",
                    text=f"{stage}目前一位领先 {ctx['gap_to_below']} 点，避铳保位权重更高",
                    params={"stage": stage, "rank": rank, "gap_to_below": ctx["gap_to_below"]},
                )
            )
        elif rank == 4 and ctx["gap_to_above"] <= 12000:
            drafts.append(
                ReasonDraft(
                    tag="score_condition",
                    weight=0.48,
                    headline="末位条件战需抢分",
                    text=f"{stage}暂居四位（距三位差 {ctx['gap_to_above']} 点），需兼顾速度与逆转打点",
                    params={"stage": stage, "rank": rank, "gap_to_above": ctx["gap_to_above"]},
                )
            )
    elif ctx["kyotaku"] >= 2 and pair["category"] in ("pass_vs_call", "other_vs_riichi"):
        drafts.append(
            ReasonDraft(
                tag="score_condition",
                weight=0.45,
                headline="场供丰厚宜抢和",
                text=f"场上已有 {ctx['kyotaku']} 根立直棒供托，速攻抢和额外收益显著",
                params={"kyotaku": ctx["kyotaku"]},
            )
        )
    return drafts


def _reason_subtle_discard_nuance(evidence: dict[str, Any]) -> list[ReasonDraft]:
    """Honest fallback for equal-shanten / similar-ukeire positional discard nuances."""
    pair = evidence["action_pair"]
    if pair["category"] != "discard_vs_discard":
        return []

    chosen = pair["chosen"]
    best = pair["best"]
    c_tile = chosen["tile_cn"]
    b_tile = best["tile_cn"]
    c_tid = int(chosen["tid"])
    b_tid = int(best["tid"])

    # Check structural differences: broken triplet, yakuhai retention, center vs edge, safety margin
    if chosen.get("triplet_broken") and not best.get("triplet_broken"):
        return [
            ReasonDraft(
                tag="wait_shape",
                weight=0.66,
                headline="不宜拆掉已成暗刻",
                text=f"切 {c_tile} 会拆掉已完成的暗刻面子，削弱门清手牌结构与打点变化",
                params={"chosen_tile": chosen["tile"], "best_tile": best["tile"], "nuance": "keep_triplet"},
                recommendation=f"AI 推荐切 {b_tile} 保留完整暗刻",
            )
        ]

    ctx = evidence["context"]
    c_is_honor = c_tid >= 27
    b_is_honor = b_tid >= 27
    c_is_mid = (not c_is_honor) and (3 <= (c_tid % 9) + 1 <= 7)
    b_is_edge = (not b_is_honor) and ((b_tid % 9) + 1 in (1, 2, 8, 9))
    b_is_terminal = (not b_is_honor) and ((b_tid % 9) + 1 in (1, 9))

    # Early/mid-game yakuhai priority (double wind > live yakuhai > seen yakuhai / guest wind / terminal)
    if ctx["phase"] != "late" and ctx["riichi_count"] == 0:
        if chosen.get("is_double_wind") and not best.get("is_double_wind"):
            return [
                ReasonDraft(
                    tag="value_yaku",
                    weight=0.68,
                    headline="优先保留连风役牌",
                    text=f"{c_tile} 为场风兼自风的连风牌（重叠即 2 番），打点价值明显高于 {b_tile}",
                    params={"chosen_tile": chosen["tile"], "best_tile": best["tile"], "nuance": "keep_double_wind"},
                    recommendation=f"AI 优先切 {b_tile}，保留连风牌 {c_tile}",
                )
            ]
        if (
            chosen.get("is_yakuhai_tile")
            and best.get("is_yakuhai_tile")
            and int(best.get("tile_public_seen", 0)) > int(chosen.get("tile_public_seen", 0))
        ):
            seen_n = int(best.get("tile_public_seen", 0))
            return [
                ReasonDraft(
                    tag="value_yaku",
                    weight=0.60,
                    headline="先切已现役牌，留生张役牌",
                    text=f"同为役牌，{b_tile} 场内已现 {seen_n} 张、重叠概率更低，先切 {c_tile} 反而放弃了生张役牌",
                    params={"chosen_tile": chosen["tile"], "best_tile": best["tile"], "seen": seen_n, "nuance": "keep_live_yakuhai"},
                    recommendation=f"AI 优先切已现的 {b_tile}，留住生张役牌 {c_tile}",
                )
            ]
        if chosen.get("is_yakuhai_tile") and not best.get("is_yakuhai_tile") and (b_is_terminal or b_is_honor):
            return [
                ReasonDraft(
                    tag="value_yaku",
                    weight=0.58,
                    headline="优先保留役牌重叠机会",
                    text=f"两者直接进张相近，先切役牌 {c_tile} 会放弃重叠成对后快速成役的机会",
                    params={"chosen_tile": chosen["tile"], "best_tile": best["tile"], "nuance": "keep_yakuhai"},
                    recommendation=f"AI 优先清理价值较低的 {b_tile}，留住役牌 {c_tile}",
                )
            ]

    if c_is_mid and (b_is_honor or b_is_edge):
        return [
            ReasonDraft(
                tag="wait_shape",
                weight=0.52,
                headline="保留中张改良与好形潜力",
                text=f"两者同向听且直接进张接近，但先切中张 {c_tile} 会损失后续两面改良与靠张潜力",
                params={"chosen_tile": chosen["tile"], "best_tile": best["tile"], "nuance": "keep_middle"},
                recommendation=f"AI 优先先处理边张/字牌 {b_tile}，保留中张靠张与好形变化",
            )
        ]

    if chosen["safety"]["has_threat"] and (chosen["safety"]["worst_risk"] - best["safety"]["worst_risk"]) >= 0.12:
        return [
            ReasonDraft(
                tag="defense_safety",
                weight=0.50,
                headline="兼顾安牌与将来安全度",
                text=(
                    f"两者牌效相近，但切 {c_tile}（{chosen['safety']['worst_tier_cn']}）"
                    f"比切 {b_tile}（{best['safety']['worst_tier_cn']}）风险更高"
                ),
                params={"chosen_tile": chosen["tile"], "best_tile": best["tile"], "nuance": "safety_tiebreak"},
                recommendation=f"AI 优先切更安全的 {b_tile} 控制局势",
            )
        ]

    if b_is_honor and not c_is_honor:
        return [
            ReasonDraft(
                tag="wait_shape",
                weight=0.46,
                headline="优先清理孤张字牌",
                text=f"两者直接进张接近，但切数牌 {c_tile} 会削弱后续靠张改良空间",
                params={"chosen_tile": chosen["tile"], "best_tile": best["tile"], "nuance": "cut_honor"},
                recommendation=f"AI 优先切出字牌 {b_tile}，保留数牌的顺子延伸潜力",
            )
        ]

    if c_is_honor and not b_is_honor:
        return [
            ReasonDraft(
                tag="defense_safety",
                weight=0.44,
                headline="留字牌兼顾安牌与后手防守",
                text=f"两者进张接近，先切字牌 {c_tile} 会少一张后续可用的安牌",
                params={"chosen_tile": chosen["tile"], "best_tile": best["tile"], "nuance": "keep_safe_honor"},
                recommendation=f"AI 倾向先切低效率数牌 {b_tile}，留住字牌兼顾防守灵活度",
            )
        ]

    return [
        ReasonDraft(
            tag="wait_shape",
            weight=0.40,
            headline="搭子结构与改良空间差异",
            text=f"两者向听数与直接进张接近，但切 {c_tile} 相比切 {b_tile} 后续改良与安全度平衡稍逊",
            params={"chosen_tile": chosen["tile"], "best_tile": best["tile"], "nuance": "positional"},
            recommendation=f"AI 更倾向切 {b_tile} 维持更均衡的攻守形质",
        )
    ]


# --------------------------------------------------------------- routing engine


def _select_top_reasons(drafts: list[ReasonDraft], max_reasons: int = 2) -> list[ReasonDraft]:
    """Deduplicates by tag and selects Top 1~2 mutually consistent reasons."""
    if not drafts:
        return []

    # Keep highest-weight draft per tag
    best_by_tag: dict[str, ReasonDraft] = {}
    for d in drafts:
        prev = best_by_tag.get(d.tag)
        if prev is None or d.weight > prev.weight:
            best_by_tag[d.tag] = d

    ordered = sorted(best_by_tag.values(), key=lambda d: -d.weight)
    selected = [ordered[0]]

    for cand in ordered[1:]:
        if len(selected) >= max_reasons:
            break
        # Don't attach weak secondary noise when primary is already decisive
        if cand.weight < 0.45:
            continue
        if selected[0].weight >= 0.78 and cand.weight <= 0.55 and cand.tag == "efficiency_loss":
            continue
        if selected[0].weight >= 0.92 and cand.weight < 0.55 and cand.tag not in ("push_fold_eval", "score_condition"):
            continue
        # Avoid contradiction: if AI folded for defense, don't add efficiency_loss
        if selected[0].tag == "defense_safety" and selected[0].params.get("mode") == "fold" and cand.tag == "efficiency_loss":
            continue
        selected.append(cand)

    return selected


def explain_from_evidence(
    evidence: dict[str, Any],
    *,
    include_evidence: bool = False,
    locale: str = "zh-CN",
    renderer: ExplanationRenderer | None = None,
) -> dict[str, Any]:
    """Generates structured explanation from a pre-computed Evidence Pack."""
    drafts: list[ReasonDraft] = []
    drafts.extend(_reason_defense_and_push_fold(evidence))
    drafts.extend(_reason_efficiency_and_shape(evidence))
    drafts.extend(_reason_value_and_yaku(evidence))
    drafts.extend(_reason_riichi(evidence))
    drafts.extend(_reason_calls_and_kan(evidence))
    drafts.extend(_reason_score_condition(evidence))

    # Only invoke subtle positional fallback if no substantive reason fired
    if not drafts or max(d.weight for d in drafts) < 0.55:
        drafts.extend(_reason_subtle_discard_nuance(evidence))

    selected = _select_top_reasons(drafts, max_reasons=2)
    headline = selected[0].headline if selected else "AI 偏好更均衡选择"
    active_renderer = renderer or _DEFAULT_RENDERER
    summary = active_renderer.render(evidence, selected, headline, locale=locale)

    result: dict[str, Any] = {
        "version": EXPLAINER_VERSION,
        "locale": locale,
        "category": evidence["action_pair"]["category"],
        "headline": headline,
        "summary": summary,
        "reasons": [r.to_dict() for r in selected],
    }
    if include_evidence:
        result["evidence"] = evidence
    return result


def explain_decision(
    frame: dict[str, Any],
    decision: dict[str, Any],
    frames: list[dict[str, Any]] | None = None,
    *,
    include_evidence: bool = False,
    locale: str = "zh-CN",
    renderer: ExplanationRenderer | None = None,
) -> dict[str, Any]:
    """End-to-end entry point: Evidence extraction + Composable explanation."""
    evidence = extract_evidence(frame, decision, frames=frames)
    return explain_from_evidence(
        evidence,
        include_evidence=include_evidence,
        locale=locale,
        renderer=renderer,
    )
