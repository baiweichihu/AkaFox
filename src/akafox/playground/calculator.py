"""Pure calculation utilities for the Welcome-page tools.

Two stateless helpers built on the `mahjong` library:

- `calculate_tenpai`: shanten, waits and remaining tile counts for a 13-tile
  hand, or discard-by-discard options for a 14-tile hand.
- `calculate_score`: yaku / han / fu / points for a finished hand under the
  same Tenhou rules used by `settlement.py`.

Both raise `CalculatorError` for malformed user input; scoring problems that
are valid requests (not winning, no yaku) come back as `valid: False`.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from mahjong.constants import EAST, NORTH, SOUTH, WEST
from mahjong.hand_calculating.hand_config import HandConfig
from mahjong.meld import Meld
from mahjong.shanten import Shanten

from .settlement import (
    LEVEL_CN,
    YAKU_CN,
    _CALCULATOR,
    _RULES,
    _allocate_136,
    _indicator_136,
)


class CalculatorError(ValueError):
    """Invalid tool input (bad tile syntax, illegal hand shape, ...)."""


TILE_NAMES: tuple[str, ...] = tuple(
    [f"{n}{suit}" for suit in "mps" for n in range(1, 10)]
    + ["E", "S", "W", "N", "P", "F", "C"]
)
_TILE_INDEX: dict[str, int] = {name: index for index, name in enumerate(TILE_NAMES)}

_RED_TILES = frozenset({"5mr", "5pr", "5sr"})
_RED_FROM_ZERO = {"0m": "5mr", "0p": "5pr", "0s": "5sr"}
_HONOR_LETTERS = frozenset({"E", "S", "W", "N", "P", "F", "C"})
_HONOR_Z = "ESWNPFC"  # 1z..7z
_WIND_34 = {"E": EAST, "S": SOUTH, "W": WEST, "N": NORTH}

_MELD_TYPES = frozenset({"chi", "pon", "minkan", "ankan"})
_COMPACT_RE = re.compile(r"^(?:[0-9]+[mpsz])+$")
_COMPACT_PART_RE = re.compile(r"([0-9]+)([mpsz])")

_SHANTEN_LABELS = {
    -1: "已和牌",
    0: "听牌",
    1: "一向听",
    2: "两向听",
    3: "三向听",
    4: "四向听",
    5: "五向听",
    6: "六向听",
}

_ERROR_MAP = {
    "hand_not_winning": "手牌未和牌",
    "Hand is not winning": "手牌未和牌",
    "no_yaku": "无役（不能和牌）",
    "There are no yaku in the hand": "无役（不能和牌）",
    "winning_tile_not_in_hand": "找不到和牌张",
    "ippatsu_without_riichi_not_allowed": "一发必须先宣言立直",
    "ippatsu_with_rinshan_not_allowed": "岭上开花不能同时算一发",
    "rinshan_without_kan_not_allowed": "岭上开花需要有杠副露",
    "rinshan_without_tsumo_not_allowed": "岭上开花必须是自摸",
    "chankan_with_tsumo_not_allowed": "抢杠不能同时勾选自摸",
    "haitei_without_tsumo_not_allowed": "海底摸月必须是自摸",
    "haitei_with_rinshan_not_allowed": "海底摸月不能与岭上开花共存",
    "houtei_with_tsumo_not_allowed": "河底捞鱼必须是荣和（取消自摸）",
    "houtei_with_chankan_not_allowed": "河底捞鱼不能与抢杠共存",
    "tenhou_without_tsumo_not_allowed": "天和必须是自摸",
    "tenhou_not_as_dealer_not_allowed": "天和必须是亲家（自风东）",
    "tenhou_with_meld_not_allowed": "天和不能有副露",
    "chiihou_without_tsumo_not_allowed": "地和必须是自摸",
    "chiihou_as_dealer_not_allowed": "地和必须是子家（非东家）",
    "chiihou_with_meld_not_allowed": "地和不能有副露",
    "open_hand_riichi_not_allowed": "副露后不能立直",
    "open_hand_daburi_not_allowed": "副露后不能双立直",
}


def _base_tile(tile: str) -> str:
    return tile[:-1] if tile in _RED_TILES else tile


def _tile_sort_key(tile: str) -> tuple[int, str]:
    return (_TILE_INDEX[_base_tile(tile)], tile)


def _validate_copy_limits(groups: Iterable[Iterable[str]]) -> None:
    base_counts = [0] * 34
    red_counts = {tile: 0 for tile in _RED_TILES}
    for group in groups:
        for tile in group:
            base_counts[_TILE_INDEX[_base_tile(tile)]] += 1
            if tile in _RED_TILES:
                red_counts[tile] += 1
    for index, count in enumerate(base_counts):
        if count > 4:
            raise CalculatorError(f"{TILE_NAMES[index]} 的数量超过 4 张")
    for tile, count in red_counts.items():
        if count > 1:
            raise CalculatorError(f"赤牌 {tile} 的数量超过 1 张")


def parse_tiles(raw: list[str] | str) -> list[str]:
    """Parses MJAI tokens or compact shorthand into canonical tile strings.

    Accepts e.g. `["1m", "5mr", "E"]`, `"1m 2m,3m"`, `"123m456p789s1177z"`
    and `"123m0p456s"` (`0m/0p/0s` become the red fives, `1z..7z` become
    `E,S,W,N,P,F,C`).
    """
    if isinstance(raw, str):
        tokens = [token for token in re.split(r"[\s,]+", raw.strip()) if token]
    else:
        tokens = []
        for item in raw:
            if not isinstance(item, str):
                raise CalculatorError(f"无效的牌张: {item!r}")
            tokens.extend(token for token in re.split(r"[\s,]+", item.strip()) if token)

    tiles: list[str] = []
    for token in tokens:
        if token in _RED_TILES or token in _HONOR_LETTERS:
            tiles.append(token)
            continue
        if _COMPACT_RE.fullmatch(token):
            for digits, suit in _COMPACT_PART_RE.findall(token):
                for char in digits:
                    if suit in "mps":
                        if char == "0":
                            tiles.append(_RED_FROM_ZERO[f"0{suit}"])
                        elif "1" <= char <= "9":
                            tiles.append(f"{char}{suit}")
                        else:
                            raise CalculatorError(f"无法解析牌张: {token}")
                    elif char in "1234567":
                        tiles.append(_HONOR_Z[int(char) - 1])
                    else:
                        raise CalculatorError(f"无法解析牌张: {token}")
            continue
        raise CalculatorError(f"无法解析牌张: {token}")

    _validate_copy_limits([tiles])
    return tiles


def _validate_meld_shape(kind: str, tiles: list[str]) -> None:
    bases = [_base_tile(tile) for tile in tiles]
    if kind == "chi":
        if any(len(base) != 2 or base[1] not in "mps" for base in bases):
            raise CalculatorError("吃副露必须是数牌顺子")
        suits = {base[1] for base in bases}
        if len(suits) != 1:
            raise CalculatorError("吃副露必须是同花色顺子")
        numbers = sorted(int(base[0]) for base in bases)
        if (
            len(set(numbers)) != 3
            or numbers[1] != numbers[0] + 1
            or numbers[2] != numbers[1] + 1
        ):
            raise CalculatorError("吃副露必须是连续的顺子")
        return
    if len(set(bases)) != 1:
        raise CalculatorError(f"{kind} 副露必须是相同的牌")


def _parse_melds(melds: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not melds:
        return []
    parsed: list[dict[str, Any]] = []
    for item in melds:
        if not isinstance(item, dict):
            raise CalculatorError("副露格式无效")
        kind = str(item.get("type", "")).strip()
        if kind not in _MELD_TYPES:
            raise CalculatorError(f"无效的副露类型: {kind or '空'}")
        raw_tiles = item.get("tiles")
        if raw_tiles is None:
            raise CalculatorError("副露缺少牌张")
        tiles = parse_tiles(raw_tiles)
        expected = 4 if kind in ("minkan", "ankan") else 3
        if len(tiles) != expected:
            raise CalculatorError(
                f"{kind} 副露需要 {expected} 张牌，实际 {len(tiles)} 张"
            )
        _validate_meld_shape(kind, tiles)
        parsed.append(
            {"type": kind, "tiles": sorted(tiles, key=_tile_sort_key)}
        )
    return parsed


def _shanten(
    counts: list[int], *, use_chiitoitsu: bool, use_kokushi: bool
) -> int:
    """Wrapper that tolerates the library's static/instance API variants."""
    try:
        calculator = Shanten(
            use_chiitoitsu=use_chiitoitsu, use_kokushi=use_kokushi
        )
        return int(calculator.calculate_shanten(counts))
    except TypeError:
        pass
    try:
        return int(
            Shanten.calculate_shanten(
                counts,
                use_chiitoitsu=use_chiitoitsu,
                use_kokushi=use_kokushi,
            )
        )
    except TypeError:
        calculator = Shanten()
        calculator.use_chiitoitsu = use_chiitoitsu
        calculator.use_kokushi = use_kokushi
        return int(calculator.calculate_shanten(counts))


def _shanten_label(shanten: int) -> str:
    return _SHANTEN_LABELS.get(shanten, f"{shanten}向听")


def _counts(tiles: Iterable[str]) -> list[int]:
    counts = [0] * 34
    for tile in tiles:
        counts[_TILE_INDEX[_base_tile(tile)]] += 1
    return counts


def calculate_tenpai(
    tiles: list[str] | str,
    melds: list[dict[str, Any]] | None = None,
    visible: list[str] | str | None = None,
) -> dict[str, Any]:
    standing = parse_tiles(tiles)
    parsed_melds = _parse_melds(melds)
    visible_tiles = parse_tiles(visible) if visible is not None else []

    _validate_copy_limits(
        [standing, visible_tiles, *[meld["tiles"] for meld in parsed_melds]]
    )

    effective = len(standing) + 3 * len(parsed_melds)
    if effective not in (13, 14):
        raise CalculatorError(
            f"手牌张数不正确：需要 13 或 14 张有效牌，实际 {effective} 张"
        )

    hand_counts = _counts(standing)
    meld_counts = _counts(
        tile for meld in parsed_melds for tile in meld["tiles"]
    )
    visible_counts = _counts(visible_tiles)
    remaining = [
        max(0, 4 - hand_counts[i] - meld_counts[i] - visible_counts[i])
        for i in range(34)
    ]

    # Evaluate shanten strictly on the standing closed hand (`13 - 3*k` or
    # `14 - 3*k` tiles). Melds are fixed completed sets and must NEVER be mixed
    # into the standing hand when computing shanten or candidate waits.
    shanten_counts = list(hand_counts)

    use_chiitoitsu = len(parsed_melds) == 0
    use_kokushi = len(parsed_melds) == 0
    shanten = _shanten(
        shanten_counts,
        use_chiitoitsu=use_chiitoitsu,
        use_kokushi=use_kokushi,
    )

    def improving_tiles(
        hand_state: list[int],
        shanten_state: list[int],
        base_shanten: int,
    ) -> tuple[list[dict[str, Any]], int]:
        ukeire: list[dict[str, Any]] = []
        total = 0
        for tile_index in range(34):
            if hand_state[tile_index] + meld_counts[tile_index] >= 4:
                continue
            candidate = list(shanten_state)
            candidate[tile_index] += 1
            new_shanten = _shanten(
                candidate,
                use_chiitoitsu=use_chiitoitsu,
                use_kokushi=use_kokushi,
            )
            if new_shanten < base_shanten:
                ukeire.append(
                    {
                        "tile": TILE_NAMES[tile_index],
                        "remaining": remaining[tile_index],
                    }
                )
                total += remaining[tile_index]
        return ukeire, total

    if effective == 13:
        ukeire, ukeire_total = improving_tiles(
            hand_counts, shanten_counts, shanten
        )
        return {
            "mode": "13",
            "tile_count": effective,
            "standing_tiles": standing,
            "melds": parsed_melds,
            "shanten": shanten,
            "is_tenpai": shanten == 0,
            "is_agari": False,
            "shanten_label": _shanten_label(shanten),
            "ukeire_total": ukeire_total,
            "ukeire": ukeire,
            "discards": [],
        }

    if shanten == -1:
        return {
            "mode": "14",
            "tile_count": effective,
            "standing_tiles": standing,
            "melds": parsed_melds,
            "shanten": shanten,
            "is_agari": True,
            "is_tenpai": False,
            "shanten_label": _shanten_label(shanten),
            "ukeire_total": 0,
            "ukeire": [],
            "discards": [],
        }

    discards: list[dict[str, Any]] = []
    for discard_tile in sorted(set(standing), key=_tile_sort_key):
        tile_index = _TILE_INDEX[_base_tile(discard_tile)]
        after_counts = list(shanten_counts)
        after_counts[tile_index] -= 1
        after_hand_counts = list(hand_counts)
        after_hand_counts[tile_index] -= 1
        after_shanten = _shanten(
            after_counts,
            use_chiitoitsu=use_chiitoitsu,
            use_kokushi=use_kokushi,
        )
        option_ukeire, option_total = improving_tiles(
            after_hand_counts, after_counts, after_shanten
        )
        discards.append(
            {
                "discard": discard_tile,
                "shanten": after_shanten,
                "shanten_label": _shanten_label(after_shanten),
                "ukeire_total": option_total,
                "ukeire": option_ukeire,
            }
        )

    discards.sort(
        key=lambda item: (
            item["shanten"],
            -item["ukeire_total"],
            _tile_sort_key(item["discard"]),
        )
    )
    if discards:
        min_shanten = discards[0]["shanten"]
        discards = [item for item in discards if item["shanten"] == min_shanten]
    min_after_shanten = discards[0]["shanten"] if discards else shanten
    return {
        "mode": "14",
        "tile_count": effective,
        "standing_tiles": standing,
        "melds": parsed_melds,
        "shanten": shanten,
        "is_agari": False,
        "is_tenpai": min_after_shanten == 0,
        "shanten_label": _shanten_label(shanten),
        "ukeire_total": 0,
        "ukeire": [],
        "discards": discards,
    }


def _translate_error(message: str) -> str:
    text = str(message).strip()
    if text in _ERROR_MAP:
        return _ERROR_MAP[text]
    lowered = text.lower()
    if "not_winning" in lowered or "not winning" in lowered:
        return "手牌未和牌"
    if "no_yaku" in lowered or "no yaku" in lowered:
        return "无役（不能和牌）"
    if "winning_tile" in lowered or "winning tile" in lowered:
        return "找不到和牌张"
    return text or "无法计算点数"


def _wind_34(value: Any, label: str) -> int:
    text = str(value).strip().upper()
    if text not in _WIND_34:
        raise CalculatorError(f"无效的{label}: {value}")
    return _WIND_34[text]


def calculate_score(
    tiles: list[str] | str,
    win_tile: str,
    melds: list[dict[str, Any]] | None = None,
    dora_indicators: list[str] | str | None = None,
    ura_indicators: list[str] | str | None = None,
    tiles_include_win: bool = False,
    is_tsumo: bool = False,
    is_riichi: bool = False,
    is_daburu_riichi: bool = False,
    is_ippatsu: bool = False,
    is_rinshan: bool = False,
    is_chankan: bool = False,
    is_haitei: bool = False,
    is_houtei: bool = False,
    is_tenhou: bool = False,
    is_chiihou: bool = False,
    player_wind: str = "E",
    round_wind: str = "E",
    honba: int = 0,
    kyotaku: int = 0,
) -> dict[str, Any]:
    standing = parse_tiles(tiles)
    win_tiles = parse_tiles([win_tile])
    if len(win_tiles) != 1:
        raise CalculatorError("和牌张必须恰好是一张牌")
    win = win_tiles[0]

    parsed_melds = _parse_melds(melds)
    dora = parse_tiles(dora_indicators) if dora_indicators is not None else []
    ura = parse_tiles(ura_indicators) if ura_indicators is not None else []
    if len(dora) > 5:
        raise CalculatorError("宝牌指示牌不能超过 5 张")
    if len(ura) > 5:
        raise CalculatorError("里宝牌指示牌不能超过 5 张")

    if tiles_include_win:
        try:
            standing.remove(win)
        except ValueError:
            raise CalculatorError("和牌张不在手牌中") from None

    effective = len(standing) + 3 * len(parsed_melds)
    if effective != 13:
        raise CalculatorError(
            f"和牌手牌张数不正确：需要 13 张有效牌，实际 {effective} 张"
        )

    _validate_copy_limits(
        [
            standing,
            [win],
            *[meld["tiles"] for meld in parsed_melds],
            dora,
            ura,
        ]
    )

    player_wind_34 = _wind_34(player_wind, "自风")
    round_wind_34 = _wind_34(round_wind, "场风")
    is_dealer = player_wind_34 == EAST

    has_open = any(meld["type"] != "ankan" for meld in parsed_melds)
    if has_open and (is_riichi or is_daburu_riichi):
        raise CalculatorError("副露后不能立直")

    try:
        honba_value = int(honba)
        kyotaku_value = int(kyotaku)
    except (TypeError, ValueError):
        raise CalculatorError("本场和供托必须是整数") from None
    if honba_value < 0 or kyotaku_value < 0:
        raise CalculatorError("本场和供托不能为负数")

    base_result: dict[str, Any] = {
        "valid": False,
        "error": None,
        "han": 0,
        "fu": 0,
        "yaku_level": "",
        "level_cn": "",
        "yaku": [],
        "points": None,
        "summary": "",
        "is_dealer": is_dealer,
        "is_tsumo": bool(is_tsumo),
        "closed": standing,
        "win_tile": win,
        "melds": parsed_melds,
        "dora_indicators": dora,
        "ura_indicators": ura,
    }

    groups = [standing + [win]] + [meld["tiles"] for meld in parsed_melds]
    allocated = _allocate_136(groups)
    closed_ids = allocated[0]
    win_id = closed_ids[-1]
    meld_ids = allocated[1:]

    mahjong_melds: list[Meld] = []
    for meld, ids in zip(parsed_melds, meld_ids, strict=True):
        kind = meld["type"]
        if kind == "ankan":
            mahjong_melds.append(
                Meld(meld_type=Meld.KAN, tiles=ids, opened=False, who=0)
            )
            continue
        if kind == "minkan":
            meld_type = Meld.KAN
        elif kind == "pon":
            meld_type = Meld.PON
        else:
            meld_type = Meld.CHI
        mahjong_melds.append(
            Meld(
                meld_type=meld_type,
                tiles=ids,
                opened=True,
                called_tile=ids[-1],
                who=0,
                from_who=1,
            )
        )

    config = HandConfig(
        is_tsumo=bool(is_tsumo),
        is_riichi=bool(is_riichi and not is_daburu_riichi),
        is_daburu_riichi=bool(is_daburu_riichi),
        is_ippatsu=bool(is_ippatsu),
        is_rinshan=bool(is_rinshan),
        is_chankan=bool(is_chankan),
        is_haitei=bool(is_haitei),
        is_houtei=bool(is_houtei),
        is_tenhou=bool(is_tenhou),
        is_chiihou=bool(is_chiihou),
        player_wind=player_wind_34,
        round_wind=round_wind_34,
        options=_RULES,
        kyoutaku_number=kyotaku_value,
        tsumi_number=honba_value,
    )

    dora_ids = [_indicator_136(tile) for tile in dora]
    ura_ids = (
        [_indicator_136(tile) for tile in ura]
        if (is_riichi or is_daburu_riichi)
        else []
    )
    all_ids = closed_ids + [tile_id for ids in meld_ids for tile_id in ids]
    response = _CALCULATOR.estimate_hand_value(
        all_ids,
        win_id,
        melds=mahjong_melds,
        dora_indicators=dora_ids,
        config=config,
        ura_dora_indicators=ura_ids,
    )

    if response.error:
        message = _translate_error(str(response.error))
        return {
            **base_result,
            "valid": False,
            "error": message,
            "summary": message,
        }

    yaku_items: list[dict[str, Any]] = []
    for yaku in response.yaku or []:
        han_value = yaku.han_open if has_open and yaku.han_open else yaku.han_closed
        yaku_items.append(
            {
                "name": YAKU_CN.get(yaku.yaku_id, yaku.name),
                "han": int(han_value or 0),
            }
        )

    han = int(response.han or 0)
    fu = int(response.fu or 0)
    cost = response.cost
    yaku_level = str(cost.get("yaku_level") or "") if cost is not None else ""
    level_cn = LEVEL_CN.get(yaku_level, yaku_level)
    points = None
    if cost is not None:
        points = {
            "main": int(cost.get("main", 0)),
            "additional": int(cost.get("additional", 0)),
            "main_bonus": int(cost.get("main_bonus", 0)),
            "additional_bonus": int(cost.get("additional_bonus", 0)),
            "kyoutaku_bonus": int(cost.get("kyoutaku_bonus", 0)),
            "total": int(cost.get("total", 0)),
        }

    yaku_text = "・".join(item["name"] for item in yaku_items) if yaku_items else "无役"
    han_fu = f"{han}番" + (f"{fu}符" if fu else "")
    summary_parts = [yaku_text, han_fu]
    if level_cn:
        summary_parts.append(level_cn)
    if points is not None:
        summary_parts.append(f"共 {points['total']} 点")

    return {
        **base_result,
        "valid": True,
        "error": None,
        "han": han,
        "fu": fu,
        "yaku_level": yaku_level,
        "level_cn": level_cn,
        "yaku": yaku_items,
        "points": points,
        "summary": " ".join(summary_parts),
    }


_OPENING_SHANTEN = Shanten()


def _next_dora_index(indicator_idx: int) -> int:
    if indicator_idx < 27:
        suit_base = (indicator_idx // 9) * 9
        return suit_base + ((indicator_idx - suit_base + 1) % 9)
    if indicator_idx < 31:
        return 27 + ((indicator_idx - 27 + 1) % 4)
    return 31 + ((indicator_idx - 31 + 1) % 3)


def score_opening_hand(
    hand: Iterable[str],
    dora_indicator: str | None = None,
    bakaze: str = "E",
    jikaze: str = "E",
) -> float | None:
    """Scores a 13-tile opening haipai on a transparent 0-100 scale.

    Components:
      - Shanten base: max(0, 76 - 12 * shanten)
      - Effective draws (ukeire): min(14, ukeire / 56 * 14)
      - Value potential: min(22, min(18, dora_total * 4.5) + min(10, yakuhai_pts))
        where each yakuhai pair = +3, triplet = +5 (double wind counted twice)
      - Isolated non-dora honor penalty: -min(6, count * 1.2)
    """
    tiles = [str(t) for t in hand]
    if len(tiles) != 13 or any(t == "?" for t in tiles):
        return None

    counts_34 = [0] * 34
    aka_count = 0
    for tile in tiles:
        base = _base_tile(tile)
        idx = _TILE_INDEX.get(base)
        if idx is None:
            return None
        counts_34[idx] += 1
        if tile in _RED_TILES:
            aka_count += 1

    ind_idx: int | None = None
    dora_idx: int | None = None
    if dora_indicator:
        ind_base = _base_tile(str(dora_indicator))
        if ind_base in _TILE_INDEX:
            ind_idx = _TILE_INDEX[ind_base]
            dora_idx = _next_dora_index(ind_idx)

    shanten = max(0, min(6, int(_OPENING_SHANTEN.calculate_shanten(counts_34))))
    shanten_pts = max(0.0, 76.0 - 12.0 * shanten)

    ukeire = 0
    for i in range(34):
        used = counts_34[i] + (1 if i == ind_idx else 0)
        rem = 4 - used
        if rem <= 0:
            continue
        counts_34[i] += 1
        if int(_OPENING_SHANTEN.calculate_shanten(counts_34)) < shanten:
            ukeire += rem
        counts_34[i] -= 1
    ukeire_pts = min(14.0, (ukeire / 56.0) * 14.0)

    dora_total = aka_count + (counts_34[dora_idx] if dora_idx is not None else 0)
    dora_pts = min(18.0, dora_total * 4.5)

    yakuhai_indices = [31, 32, 33]
    if bakaze in _TILE_INDEX:
        yakuhai_indices.append(_TILE_INDEX[bakaze])
    if jikaze in _TILE_INDEX:
        yakuhai_indices.append(_TILE_INDEX[jikaze])
    yakuhai_pts = 0.0
    for y_idx in yakuhai_indices:
        if counts_34[y_idx] >= 3:
            yakuhai_pts += 5.0
        elif counts_34[y_idx] == 2:
            yakuhai_pts += 3.0
    yakuhai_pts = min(10.0, yakuhai_pts)
    value_pts = min(22.0, dora_pts + yakuhai_pts)

    isolated_honors = sum(
        1 for i in range(27, 34) if counts_34[i] == 1 and i != dora_idx
    )
    orphan_penalty = min(6.0, isolated_honors * 1.2)

    total = max(0.0, min(100.0, shanten_pts + ukeire_pts + value_pts - orphan_penalty))
    return round(total, 1)
