"""Locked native Tenhou rule preset for the playground.

The trained models assume Tenhou native rules, so `starting_points` and
`aka_dora` are fixed; only `negative_points_continue` is configurable.
"""

from __future__ import annotations

from typing import Any


class RuleError(ValueError):
    """Raised when a rule set or rule value is invalid."""


RULE_FIELDS: list[dict[str, Any]] = [
    {
        "key": "negative_points_continue",
        "label": "负点续行（无击飞）",
        "kind": "bool",
        "default": False,
        "description": "开启后负分不结束对局；关闭则按天凤原生规则击飞终局",
        "enforced": True,
    },
]

FIELD_BY_KEY: dict[str, dict[str, Any]] = {field["key"]: field for field in RULE_FIELDS}

#: Fixed native Tenhou values aligned with the trained models.
TENHOU_RULES: dict[str, Any] = {
    "starting_points": 25000,
    "aka_dora": True,
    "negative_points_continue": False,
}

RULE_SETS: dict[str, dict[str, Any]] = {
    "tenhou": {
        "label": "天凤原生规则",
        "description": "与训练模型对齐的天凤原生规则：25000 点起、有赤 / 食断 / 累计役满，默认可击飞；仅可切换负点续行。",
        "rules": dict(TENHOU_RULES),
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
    """Resolves the locked Tenhou preset + overrides into `(rule_set, rules)`."""
    if rule_set is None:
        rule_set = DEFAULT_RULE_SET
    if rule_set != "tenhou":
        raise RuleError(f"unknown rule set: {rule_set}")
    normalized = dict(TENHOU_RULES)
    for key, value in (overrides or {}).items():
        if key in TENHOU_RULES and key not in FIELD_BY_KEY:
            # Accept idempotent round-trip of locked Tenhou constants, reject overrides.
            if value == TENHOU_RULES[key] and type(value) is type(TENHOU_RULES[key]):
                continue
            raise RuleError(f"rule {key} is locked to {TENHOU_RULES[key]}")
        field = FIELD_BY_KEY.get(key)
        if field is None:
            raise RuleError(f"unknown rule: {key}")
        normalized[key] = validate_value(field, value)
    return "tenhou", normalized


def rule_set_label(rule_set: str) -> str:
    if rule_set in RULE_SETS:
        return str(RULE_SETS[rule_set]["label"])
    return "天凤原生规则"
