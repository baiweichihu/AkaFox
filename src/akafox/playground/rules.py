"""Riichi rule presets and custom rule validation for the playground.

Presets mirror the default rules of Mahjong Soul (雀魂), Tenhou (天凤) and
M.League, plus a fully custom set. `libriichi.arena.InteractiveTable` currently
enforces only the keys listed in `ENFORCED_RULES` (the rest are carried in the
session state so presets and custom rule sets round-trip deterministically and
can be wired into the engine incrementally).
"""

from __future__ import annotations

from typing import Any


class RuleError(ValueError):
    """Raised when a rule set or rule value is invalid."""


RULE_FIELDS: list[dict[str, Any]] = [
    {
        "key": "starting_points",
        "label": "起始点数",
        "kind": "number",
        "default": 25000,
        "min": 5000,
        "max": 100000,
        "step": 1000,
        "description": "每家开局持有分数（不影响返点/马点）",
        "enforced": True,
    },
    {
        "key": "aka_dora",
        "label": "赤宝牌",
        "kind": "bool",
        "default": True,
        "description": "使用 5 万 / 5 筒 / 5 索各一枚赤宝牌",
        "enforced": True,
    },
    {
        "key": "negative_points_continue",
        "label": "负点续行（无击飞）",
        "kind": "bool",
        "default": False,
        "description": "开启后负分不结束对局；关闭则击飞立即终局",
        "enforced": True,
    },
    {
        "key": "open_tanyao",
        "label": "食断（鸣断）",
        "kind": "bool",
        "default": True,
        "description": "副露后断幺九仍计一番",
    },
    {
        "key": "forbid_kuitan",
        "label": "禁止食替",
        "kind": "bool",
        "default": True,
        "description": "鸣牌后不能立刻打出可组成同一顺子的牌",
    },
    {
        "key": "allow_atodzuke",
        "label": "后付",
        "kind": "bool",
        "default": True,
        "description": "允许听牌时无役、和牌时由和牌张补足役",
    },
    {
        "key": "kazoe_yakuman",
        "label": "累计役满",
        "kind": "bool",
        "default": True,
        "description": "非役满牌型 13 番以上按役满结算；关闭则三倍满封顶",
    },
    {
        "key": "double_yakuman",
        "label": "双倍役满",
        "kind": "bool",
        "default": False,
        "description": "四暗刻单骑、国士十三面、大四喜、纯正九莲按双倍役满",
    },
    {
        "key": "kiriage_mangan",
        "label": "切上满贯",
        "kind": "bool",
        "default": False,
        "description": "3 番 60 符 / 4 番 30 符向上取整为满贯",
    },
    {
        "key": "multi_ron",
        "label": "多响处理",
        "kind": "select",
        "default": "tenhou",
        "options": [
            {"value": "all", "label": "多响结算", "description": "双响 / 三响均各自结算"},
            {"value": "tenhou", "label": "三响流局", "description": "双响结算，三响流局"},
            {"value": "head_bump", "label": "头跳", "description": "只由最近一家荣和"},
        ],
        "description": "同一张铳牌被多家荣和时的处理方式",
    },
    {
        "key": "abortive_draws",
        "label": "途中流局",
        "kind": "bool",
        "default": True,
        "description": "九种九牌、四风连打、四家立直、四杠散了等途中流局",
    },
    {
        "key": "nagashi_mangan",
        "label": "流局满贯",
        "kind": "bool",
        "default": True,
        "description": "荒牌流局时全弃幺九且未被鸣按满贯结算",
    },
    {
        "key": "west_round",
        "label": "西入（加时）",
        "kind": "bool",
        "default": True,
        "description": "All Last 无人达到返点线时进入西场",
    },
    {
        "key": "kokushi_chankan",
        "label": "国士抢暗杠",
        "kind": "bool",
        "default": False,
        "description": "国士无双听牌时可以抢别家暗杠",
    },
    {
        "key": "pao_scope",
        "label": "包牌（责任払い）",
        "kind": "select",
        "default": "daishangen_daisuushi",
        "options": [
            {"value": "none", "label": "不采用"},
            {"value": "daishangen_daisuushi", "label": "大三元 / 大四喜"},
            {"value": "all", "label": "大三元 / 大四喜 / 四杠子"},
        ],
        "description": "需要放铳者承担部分或全部点数的役满范围",
    },
    {
        "key": "renhou",
        "label": "人和",
        "kind": "bool",
        "default": False,
        "description": "子家第一次摸牌前、无人鸣牌时荣和",
    },
    {
        "key": "formal_tenpai",
        "label": "形式听牌",
        "kind": "bool",
        "default": True,
        "description": "空听 / 已用尽和牌张也认作听牌",
    },
    {
        "key": "double_wind_pair_fu",
        "label": "连风牌雀头符",
        "kind": "select",
        "default": 4,
        "options": [
            {"value": 2, "label": "2 符"},
            {"value": 4, "label": "4 符"},
        ],
        "description": "场风与自风相同的字牌作雀头时的符数",
    },
    {
        "key": "noten_penalty",
        "label": "流局听牌料（不听罚符）",
        "kind": "bool",
        "default": True,
        "description": "荒牌流局时向不听家收取 / 支付罚符",
    },
]

FIELD_BY_KEY: dict[str, dict[str, Any]] = {field["key"]: field for field in RULE_FIELDS}


def _rules(**overrides: Any) -> dict[str, Any]:
    rules = {field["key"]: field["default"] for field in RULE_FIELDS}
    rules.update(overrides)
    return rules


RULE_SETS: dict[str, dict[str, Any]] = {
    "tenhou": {
        "label": "天凤规则",
        "description": "天凤四人段位战默认：有赤 / 食断 / 累计役满，无双倍役满，三响流局，可击飞。",
        "rules": _rules(),
    },
    "mahjong_soul": {
        "label": "雀魂规则",
        "description": "雀魂四人段位场默认：有赤 / 食断 / 累计役满 / 双倍役满，无切上满贯，多响均结算，可击飞。",
        "rules": _rules(
            double_yakuman=True,
            kokushi_chankan=True,
            multi_ron="all",
        ),
    },
    "m_league": {
        "label": "Mリーグ规则",
        "description": "Mリーグ官方：有赤 / 食断 / 切上满贯，无累计役满 / 途中流局 / 击飞 / 西入，头跳，连风雀头 2 符。",
        "rules": _rules(
            negative_points_continue=True,
            kazoe_yakuman=False,
            kiriage_mangan=True,
            multi_ron="head_bump",
            abortive_draws=False,
            nagashi_mangan=False,
            west_round=False,
            pao_scope="all",
            formal_tenpai=False,
            double_wind_pair_fu=2,
        ),
    },
}

DEFAULT_RULE_SET = "tenhou"

#: Keys actually wired into the engine / session today.
ENFORCED_RULES: tuple[str, ...] = tuple(
    field["key"] for field in RULE_FIELDS if field.get("enforced")
)


def validate_value(field: dict[str, Any], value: Any) -> Any:
    key = field["key"]
    kind = field["kind"]
    if kind == "bool":
        if not isinstance(value, bool):
            raise RuleError(f"rule {key} must be a boolean")
        return value
    if kind == "number":
        if isinstance(value, bool) or not isinstance(value, int):
            raise RuleError(f"rule {key} must be an integer")
        if not field["min"] <= value <= field["max"]:
            raise RuleError(f"rule {key} must be in {field['min']}..{field['max']}")
        return value
    if kind == "select":
        allowed = [option["value"] for option in field["options"]]
        if value not in allowed:
            raise RuleError(f"rule {key} must be one of {allowed}")
        return value
    raise RuleError(f"unknown rule kind for {key}: {kind}")


def normalize_rules(
    rule_set: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Resolves a rule set + overrides into a validated `(rule_set, rules)` pair."""
    if rule_set is None:
        rule_set = DEFAULT_RULE_SET
    if rule_set != "custom" and rule_set not in RULE_SETS:
        raise RuleError(f"unknown rule set: {rule_set}")
    base_id = DEFAULT_RULE_SET if rule_set == "custom" else rule_set
    normalized = dict(RULE_SETS[base_id]["rules"])
    for key, value in (overrides or {}).items():
        field = FIELD_BY_KEY.get(key)
        if field is None:
            raise RuleError(f"unknown rule: {key}")
        normalized[key] = validate_value(field, value)
    return rule_set, normalized


def rule_set_label(rule_set: str) -> str:
    if rule_set in RULE_SETS:
        return str(RULE_SETS[rule_set]["label"])
    return "自定义规则"
