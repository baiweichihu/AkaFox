//! Stateless Riichi Mahjong calculation utilities exported to WASM:
//! - `calculate_tenpai`: 13/14-tile shanten, waits, ukeire & discard options
//! - `calculate_score`: yaku, fu breakdown, han, limit tier & Tenhou points
//! - `analyze_kyoku`: full settlement payload from one kyoku's MJAI events
//! - `score_opening_hand`: 0-100 haipai evaluation score
//! - `heuristic_evaluate`: tile-efficiency policy distribution (matches `HeuristicEngine`)

use crate::algo::agari::{AgariCalculator, ExtraYakuFlags};
use crate::algo::point::Point;
use crate::algo::shanten;
use crate::consts::ACTION_SPACE;
use crate::tile::Tile;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashSet;

pub const TILE_NAMES: [&str; 34] = [
    "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p", "5p", "6p",
    "7p", "8p", "9p", "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "E", "S", "W", "N",
    "P", "F", "C",
];

fn is_red(tile: &str) -> bool {
    matches!(tile, "5mr" | "5pr" | "5sr")
}

fn base_tile(tile: &str) -> &str {
    if is_red(tile) {
        &tile[..tile.len() - 1]
    } else {
        tile
    }
}

pub fn tile_to_34(tile: &str) -> Option<usize> {
    let base = base_tile(tile);
    TILE_NAMES.iter().position(|&t| t == base)
}

fn tile_sort_key(tile: &str) -> (usize, &str) {
    (tile_to_34(tile).unwrap_or(99), tile)
}

pub fn next_dora_index(ind: usize) -> usize {
    if ind < 27 {
        let suit_base = (ind / 9) * 9;
        suit_base + ((ind - suit_base + 1) % 9)
    } else if ind < 31 {
        27 + ((ind - 27 + 1) % 4)
    } else {
        31 + ((ind - 31 + 1) % 3)
    }
}

fn shanten_label(sh: i8) -> String {
    match sh {
        -1 => "已和牌".to_string(),
        0 => "听牌".to_string(),
        1 => "一向听".to_string(),
        2 => "两向听".to_string(),
        3 => "三向听".to_string(),
        4 => "四向听".to_string(),
        5 => "五向听".to_string(),
        6 => "六向听".to_string(),
        n => format!("{n}向听"),
    }
}

pub fn calc_shanten(counts: &[u8; 34], allow_chitoi_kokushi: bool) -> i8 {
    let total: u8 = counts.iter().sum();
    let len_div3 = total / 3;
    if allow_chitoi_kokushi && len_div3 == 4 {
        shanten::calc_all(counts, len_div3)
    } else {
        shanten::calc_normal(counts, len_div3)
    }
}

fn validate_copy_limits<'a>(groups: impl IntoIterator<Item = &'a [String]>) -> Result<()> {
    let mut base_counts = [0u8; 34];
    let mut red_counts = [0u8; 3];
    for group in groups {
        for tile in group {
            let idx = tile_to_34(tile).ok_or_else(|| anyhow::anyhow!("无法解析牌张: {tile}"))?;
            base_counts[idx] += 1;
            match tile.as_str() {
                "5mr" => red_counts[0] += 1,
                "5pr" => red_counts[1] += 1,
                "5sr" => red_counts[2] += 1,
                _ => {}
            }
        }
    }
    for (idx, &c) in base_counts.iter().enumerate() {
        if c > 4 {
            bail!("{} 的数量超过 4 张", TILE_NAMES[idx]);
        }
    }
    for (i, &c) in red_counts.iter().enumerate() {
        if c > 1 {
            let r = ["5mr", "5pr", "5sr"][i];
            bail!("赤牌 {r} 的数量超过 1 张");
        }
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum TilesInput {
    Str(String),
    List(Vec<String>),
}

fn parse_tiles_input(raw: &TilesInput) -> Result<Vec<String>> {
    let mut tokens: Vec<&str> = Vec::new();
    match raw {
        TilesInput::Str(s) => {
            for tok in s.split(|c: char| c.is_whitespace() || c == ',') {
                if !tok.is_empty() {
                    tokens.push(tok);
                }
            }
        }
        TilesInput::List(list) => {
            for item in list {
                for tok in item.split(|c: char| c.is_whitespace() || c == ',') {
                    if !tok.is_empty() {
                        tokens.push(tok);
                    }
                }
            }
        }
    }

    let honor_z = ["E", "S", "W", "N", "P", "F", "C"];
    let mut tiles: Vec<String> = Vec::new();
    for tok in tokens {
        if is_red(tok) || matches!(tok, "E" | "S" | "W" | "N" | "P" | "F" | "C") {
            tiles.push(tok.to_string());
            continue;
        }
        // Compact notation: e.g. 123m0p456s1177z
        let bytes = tok.as_bytes();
        let mut i = 0;
        let mut ok = !bytes.is_empty();
        let mut parsed_tok: Vec<String> = Vec::new();
        while i < bytes.len() && ok {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i == start || i >= bytes.len() {
                ok = false;
                break;
            }
            let suit = bytes[i] as char;
            i += 1;
            if !matches!(suit, 'm' | 'p' | 's' | 'z') {
                ok = false;
                break;
            }
            for &b in &bytes[start..i - 1] {
                let ch = b as char;
                if matches!(suit, 'm' | 'p' | 's') {
                    if ch == '0' {
                        parsed_tok.push(format!("5{suit}r"));
                    } else if ('1'..='9').contains(&ch) {
                        parsed_tok.push(format!("{ch}{suit}"));
                    } else {
                        ok = false;
                        break;
                    }
                } else if ('1'..='7').contains(&ch) {
                    parsed_tok.push(honor_z[(ch as u8 - b'1') as usize].to_string());
                } else {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            bail!("无法解析牌张: {tok}");
        }
        tiles.extend(parsed_tok);
    }

    validate_copy_limits([tiles.as_slice()])?;
    Ok(tiles)
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolMeldIn {
    #[serde(rename = "type")]
    pub kind: String,
    pub tiles: Vec<String>,
}

fn parse_melds(melds: Option<&[ToolMeldIn]>) -> Result<Vec<ToolMeldIn>> {
    let Some(melds) = melds else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for m in melds {
        let kind = m.kind.trim().to_string();
        if !matches!(kind.as_str(), "chi" | "pon" | "minkan" | "ankan") {
            bail!(
                "无效的副露类型: {}",
                if kind.is_empty() { "空" } else { &kind }
            );
        }
        let mut tiles = parse_tiles_input(&TilesInput::List(m.tiles.clone()))?;
        let expected = if matches!(kind.as_str(), "minkan" | "ankan") {
            4
        } else {
            3
        };
        if tiles.len() != expected {
            bail!("{kind} 副露需要 {expected} 张牌，实际 {} 张", tiles.len());
        }
        if kind == "chi" {
            let mut suits = HashSet::new();
            let mut nums = Vec::with_capacity(3);
            for t in &tiles {
                let b = base_tile(t);
                let bs = b.as_bytes();
                if bs.len() != 2 || !matches!(bs[1] as char, 'm' | 'p' | 's') {
                    bail!("吃副露必须是数牌顺子");
                }
                suits.insert(bs[1] as char);
                nums.push((bs[0] - b'0') as i32);
            }
            if suits.len() != 1 {
                bail!("吃副露必须是同花色顺子");
            }
            nums.sort_unstable();
            if nums[1] != nums[0] + 1 || nums[2] != nums[1] + 1 {
                bail!("吃副露必须是连续的顺子");
            }
        } else {
            let first = base_tile(&tiles[0]);
            if tiles.iter().any(|t| base_tile(t) != first) {
                bail!("{kind} 副露必须是相同的牌");
            }
        }
        tiles.sort_by(|a, b| tile_sort_key(a).cmp(&tile_sort_key(b)));
        out.push(ToolMeldIn { kind, tiles });
    }
    Ok(out)
}

// ============================================================================
// 1. Tenpai Calculator
// ============================================================================

#[derive(Debug, Deserialize)]
struct TenpaiRequest {
    tiles: TilesInput,
    melds: Option<Vec<ToolMeldIn>>,
    visible: Option<TilesInput>,
}

pub fn calculate_tenpai_json(req_json: &str) -> Result<String> {
    let req: TenpaiRequest = serde_json::from_str(req_json)?;
    let standing = parse_tiles_input(&req.tiles)?;
    let parsed_melds = parse_melds(req.melds.as_deref())?;
    let visible_tiles = match &req.visible {
        Some(v) => parse_tiles_input(v)?,
        None => Vec::new(),
    };

    let mut groups: Vec<&[String]> = vec![standing.as_slice(), visible_tiles.as_slice()];
    for m in &parsed_melds {
        groups.push(m.tiles.as_slice());
    }
    validate_copy_limits(groups)?;

    let effective = standing.len() + 3 * parsed_melds.len();
    if effective != 13 && effective != 14 {
        bail!("手牌张数不正确：需要 13 或 14 张有效牌，实际 {effective} 张");
    }

    let mut hand_counts = [0u8; 34];
    for t in &standing {
        hand_counts[tile_to_34(t).unwrap()] += 1;
    }
    let mut meld_counts = [0u8; 34];
    for m in &parsed_melds {
        for t in &m.tiles {
            meld_counts[tile_to_34(t).unwrap()] += 1;
        }
    }
    let mut visible_counts = [0u8; 34];
    for t in &visible_tiles {
        visible_counts[tile_to_34(t).unwrap()] += 1;
    }
    let mut remaining = [0u8; 34];
    for i in 0..34 {
        let used = hand_counts[i] + meld_counts[i] + visible_counts[i];
        remaining[i] = 4u8.saturating_sub(used);
    }

    let allow_ck = parsed_melds.is_empty();
    let sh = calc_shanten(&hand_counts, allow_ck);

    let improving_tiles = |state: &[u8; 34], base_sh: i8| -> (Vec<Value>, u32) {
        let mut ukeire = Vec::new();
        let mut total = 0u32;
        for idx in 0..34 {
            if state[idx] + meld_counts[idx] >= 4 {
                continue;
            }
            let mut cand = *state;
            cand[idx] += 1;
            let nsh = calc_shanten(&cand, allow_ck);
            if nsh < base_sh {
                ukeire.push(json!({
                    "tile": TILE_NAMES[idx],
                    "remaining": remaining[idx],
                }));
                total += remaining[idx] as u32;
            }
        }
        (ukeire, total)
    };

    if effective == 13 {
        let (ukeire, ukeire_total) = improving_tiles(&hand_counts, sh);
        return Ok(json!({
            "mode": "13",
            "tile_count": effective,
            "standing_tiles": standing,
            "melds": parsed_melds,
            "shanten": sh,
            "is_tenpai": sh == 0,
            "is_agari": false,
            "shanten_label": shanten_label(sh),
            "ukeire_total": ukeire_total,
            "ukeire": ukeire,
            "discards": [],
        })
        .to_string());
    }

    if sh == -1 {
        return Ok(json!({
            "mode": "14",
            "tile_count": effective,
            "standing_tiles": standing,
            "melds": parsed_melds,
            "shanten": sh,
            "is_agari": true,
            "is_tenpai": false,
            "shanten_label": shanten_label(sh),
            "ukeire_total": 0,
            "ukeire": [],
            "discards": [],
        })
        .to_string());
    }

    let mut unique_standing: Vec<String> = standing.clone();
    unique_standing.sort_by(|a, b| tile_sort_key(a).cmp(&tile_sort_key(b)));
    unique_standing.dedup();

    struct DiscOpt {
        discard: String,
        shanten: i8,
        ukeire_total: u32,
        ukeire: Vec<Value>,
    }
    let mut discards: Vec<DiscOpt> = Vec::new();
    for disc in unique_standing {
        let idx = tile_to_34(&disc).unwrap();
        let mut after = hand_counts;
        after[idx] -= 1;
        let ash = calc_shanten(&after, allow_ck);
        let (uk, tot) = improving_tiles(&after, ash);
        discards.push(DiscOpt {
            discard: disc,
            shanten: ash,
            ukeire_total: tot,
            ukeire: uk,
        });
    }
    discards.sort_by(|a, b| {
        a.shanten
            .cmp(&b.shanten)
            .then_with(|| b.ukeire_total.cmp(&a.ukeire_total))
            .then_with(|| tile_sort_key(&a.discard).cmp(&tile_sort_key(&b.discard)))
    });
    if let Some(first) = discards.first() {
        let min_sh = first.shanten;
        discards.retain(|d| d.shanten == min_sh);
    }
    let min_after = discards.first().map(|d| d.shanten).unwrap_or(sh);
    let discards_json: Vec<Value> = discards
        .into_iter()
        .map(|d| {
            json!({
                "discard": d.discard,
                "shanten": d.shanten,
                "shanten_label": shanten_label(d.shanten),
                "ukeire_total": d.ukeire_total,
                "ukeire": d.ukeire,
            })
        })
        .collect();

    Ok(json!({
        "mode": "14",
        "tile_count": effective,
        "standing_tiles": standing,
        "melds": parsed_melds,
        "shanten": sh,
        "is_agari": false,
        "is_tenpai": min_after == 0,
        "shanten_label": shanten_label(sh),
        "ukeire_total": 0,
        "ukeire": [],
        "discards": discards_json,
    })
    .to_string())
}

// ============================================================================
// 2. Score Calculator (Tenhou Rules)
// ============================================================================

fn yaku_level_strings(han: u8, fu: u8, yakuman_count: u8) -> (&'static str, &'static str) {
    if yakuman_count > 0 {
        return match yakuman_count {
            1 => ("yakuman", "役满"),
            2 => ("2x yakuman", "两倍役满"),
            3 => ("3x yakuman", "三倍役满"),
            4 => ("4x yakuman", "四倍役满"),
            5 => ("5x yakuman", "五倍役满"),
            _ => ("6x yakuman", "六倍役满"),
        };
    }
    if han >= 13 {
        ("kazoe yakuman", "累计役满")
    } else if han >= 11 {
        ("sanbaiman", "三倍满")
    } else if han >= 8 {
        ("baiman", "倍满")
    } else if han >= 6 {
        ("haneman", "跳满")
    } else if han >= 5 || (han == 4 && fu >= 40) || (han == 3 && fu >= 70) {
        ("mangan", "满贯")
    } else {
        ("", "")
    }
}

fn wind_34(s: &str, label: &str) -> Result<u8> {
    match s.trim().to_uppercase().as_str() {
        "E" => Ok(27),
        "S" => Ok(28),
        "W" => Ok(29),
        "N" => Ok(30),
        other => bail!("无效的{label}: {other}"),
    }
}

#[derive(Debug)]
struct ScoreCoreParams {
    closed_with_win: Vec<String>,
    win_tile: String,
    melds: Vec<(String, Vec<String>)>, // (type, tiles)
    dora_indicators: Vec<String>,
    ura_indicators: Vec<String>,
    is_tsumo: bool,
    is_riichi: bool,
    is_daburu_riichi: bool,
    is_ippatsu: bool,
    is_rinshan: bool,
    is_chankan: bool,
    is_haitei: bool,
    is_houtei: bool,
    is_tenhou: bool,
    is_chiihou: bool,
    player_wind: u8,
    round_wind: u8,
    honba: i32,
    kyotaku: i32,
}

#[derive(Debug)]
struct ScoreCoreOutput {
    han: u8,
    fu: u8,
    yaku_level: String,
    level_cn: String,
    yaku: Vec<Value>,
    fu_details: Vec<Value>,
    points: Value,
}

fn score_core(p: &ScoreCoreParams) -> Result<ScoreCoreOutput, String> {
    let has_open = p.melds.iter().any(|(k, _)| k != "ankan");
    let has_kan = p
        .melds
        .iter()
        .any(|(k, _)| matches!(k.as_str(), "minkan" | "daiminkan" | "kakan" | "shouminkan" | "ankan"));
    let is_dealer = p.player_wind == 27;

    if has_open && p.is_daburu_riichi {
        return Err("副露后不能双立直".to_string());
    }
    if has_open && p.is_riichi {
        return Err("副露后不能立直".to_string());
    }
    if p.is_ippatsu && !(p.is_riichi || p.is_daburu_riichi) {
        return Err("一发必须先宣言立直".to_string());
    }
    if p.is_rinshan && p.is_ippatsu {
        return Err("岭上开花不能同时算一发".to_string());
    }
    if p.is_rinshan && !has_kan {
        return Err("岭上开花需要有杠副露".to_string());
    }
    if p.is_rinshan && !p.is_tsumo {
        return Err("岭上开花必须是自摸".to_string());
    }
    if p.is_chankan && p.is_tsumo {
        return Err("抢杠不能同时勾选自摸".to_string());
    }
    if p.is_haitei && !p.is_tsumo {
        return Err("海底摸月必须是自摸".to_string());
    }
    if p.is_haitei && p.is_rinshan {
        return Err("海底摸月不能与岭上开花共存".to_string());
    }
    if p.is_houtei && p.is_tsumo {
        return Err("河底捞鱼必须是荣和（取消自摸）".to_string());
    }
    if p.is_houtei && p.is_chankan {
        return Err("河底捞鱼不能与抢杠共存".to_string());
    }
    if p.is_tenhou {
        if !p.is_tsumo {
            return Err("天和必须是自摸".to_string());
        }
        if !is_dealer {
            return Err("天和必须是亲家（自风东）".to_string());
        }
        if !p.melds.is_empty() {
            return Err("天和不能有副露".to_string());
        }
    }
    if p.is_chiihou {
        if !p.is_tsumo {
            return Err("地和必须是自摸".to_string());
        }
        if is_dealer {
            return Err("地和必须是子家（非东家）".to_string());
        }
        if !p.melds.is_empty() {
            return Err("地和不能有副露".to_string());
        }
    }

    let mut tehai = [0u8; 34];
    for t in &p.closed_with_win {
        let idx = tile_to_34(t).ok_or_else(|| format!("无法解析牌张: {t}"))?;
        tehai[idx] += 1;
    }
    let win_idx = tile_to_34(&p.win_tile).ok_or_else(|| "找不到和牌张".to_string())? as u8;
    if tehai[win_idx as usize] == 0 {
        return Err("找不到和牌张".to_string());
    }

    let mut chis = Vec::new();
    let mut pons = Vec::new();
    let mut minkans = Vec::new();
    let mut ankans = Vec::new();
    for (kind, tiles) in &p.melds {
        let mut idxs: Vec<u8> = tiles
            .iter()
            .filter_map(|t| tile_to_34(t).map(|i| i as u8))
            .collect();
        idxs.sort_unstable();
        if idxs.is_empty() {
            continue;
        }
        match kind.as_str() {
            "chi" => chis.push(idxs[0]),
            "pon" => pons.push(idxs[0]),
            "ankan" => ankans.push(idxs[0]),
            "minkan" | "daiminkan" | "kakan" | "shouminkan" => minkans.push(idxs[0]),
            _ => {}
        }
    }

    // Count dora, aka, ura across ALL tiles (closed + melds).
    let mut all_counts = tehai;
    let mut aka_count: u8 = 0;
    for t in &p.closed_with_win {
        if is_red(t) {
            aka_count += 1;
        }
    }
    for (_, tiles) in &p.melds {
        for t in tiles {
            if let Some(idx) = tile_to_34(t) {
                all_counts[idx] += 1;
            }
            if is_red(t) {
                aka_count += 1;
            }
        }
    }
    let mut dora_count: u8 = 0;
    for ind in &p.dora_indicators {
        if let Some(idx) = tile_to_34(ind) {
            dora_count += all_counts[next_dora_index(idx)];
        }
    }
    let mut ura_count: u8 = 0;
    if p.is_riichi || p.is_daburu_riichi {
        for ind in &p.ura_indicators {
            if let Some(idx) = tile_to_34(ind) {
                ura_count += all_counts[next_dora_index(idx)];
            }
        }
    }

    let calc = AgariCalculator {
        tehai: &tehai,
        is_menzen: !has_open,
        chis: &chis,
        pons: &pons,
        minkans: &minkans,
        ankans: &ankans,
        bakaze: p.round_wind,
        jikaze: p.player_wind,
        winning_tile: win_idx,
        is_ron: !p.is_tsumo,
    };

    let flags = ExtraYakuFlags {
        is_riichi: p.is_riichi && !p.is_daburu_riichi,
        is_daburu_riichi: p.is_daburu_riichi,
        is_ippatsu: p.is_ippatsu,
        is_rinshan: p.is_rinshan,
        is_chankan: p.is_chankan,
        is_haitei: p.is_haitei,
        is_houtei: p.is_houtei,
        is_tenhou: p.is_tenhou,
        is_chiihou: p.is_chiihou,
        dora_count,
        aka_count,
        ura_count,
    };

    let detailed = calc.calc_detailed(&flags, is_dealer).map_err(|code| match code {
        "hand_not_winning" => "手牌未和牌".to_string(),
        "no_yaku" => "无役（不能和牌）".to_string(),
        other => other.to_string(),
    })?;

    let pt = if detailed.yakuman_count > 0 {
        Point::yakuman(is_dealer, detailed.yakuman_count as i32)
    } else {
        Point::calc(is_dealer, detailed.fu, detailed.han)
    };

    let (main, additional, main_bonus, additional_bonus) = if !p.is_tsumo {
        (pt.ron, 0, p.honba * 300, 0)
    } else if is_dealer {
        (pt.tsumo_ko, 0, p.honba * 100, 0)
    } else {
        (pt.tsumo_oya, pt.tsumo_ko, p.honba * 100, p.honba * 100)
    };
    let kyoutaku_bonus = p.kyotaku * 1000;
    let total = if !p.is_tsumo {
        main + main_bonus + kyoutaku_bonus
    } else if is_dealer {
        (main + main_bonus) * 3 + kyoutaku_bonus
    } else {
        (main + main_bonus) + (additional + additional_bonus) * 2 + kyoutaku_bonus
    };

    let (yaku_level, level_cn) = yaku_level_strings(detailed.han, detailed.fu, detailed.yakuman_count);

    Ok(ScoreCoreOutput {
        han: detailed.han,
        fu: detailed.fu,
        yaku_level: yaku_level.to_string(),
        level_cn: level_cn.to_string(),
        yaku: detailed
            .yaku
            .into_iter()
            .map(|y| json!({ "name": y.name, "han": y.han }))
            .collect(),
        fu_details: detailed
            .fu_details
            .into_iter()
            .map(|f| json!({ "name": f.name, "fu": f.fu }))
            .collect(),
        points: json!({
            "main": main,
            "additional": additional,
            "main_bonus": main_bonus,
            "additional_bonus": additional_bonus,
            "kyoutaku_bonus": kyoutaku_bonus,
            "total": total,
        }),
    })
}

#[derive(Debug, Deserialize)]
struct ScoreRequest {
    tiles: TilesInput,
    win_tile: String,
    #[serde(default)]
    tiles_include_win: bool,
    melds: Option<Vec<ToolMeldIn>>,
    dora_indicators: Option<TilesInput>,
    ura_indicators: Option<TilesInput>,
    #[serde(default)]
    is_tsumo: bool,
    #[serde(default)]
    is_riichi: bool,
    #[serde(default)]
    is_daburu_riichi: bool,
    #[serde(default)]
    is_ippatsu: bool,
    #[serde(default)]
    is_rinshan: bool,
    #[serde(default)]
    is_chankan: bool,
    #[serde(default)]
    is_haitei: bool,
    #[serde(default)]
    is_houtei: bool,
    #[serde(default)]
    is_tenhou: bool,
    #[serde(default)]
    is_chiihou: bool,
    #[serde(default = "default_wind")]
    player_wind: String,
    #[serde(default = "default_wind")]
    round_wind: String,
    #[serde(default)]
    honba: i32,
    #[serde(default)]
    kyotaku: i32,
}

fn default_wind() -> String {
    "E".to_string()
}

pub fn calculate_score_json(req_json: &str) -> Result<String> {
    let req: ScoreRequest = serde_json::from_str(req_json)?;
    let mut standing = parse_tiles_input(&req.tiles)?;
    let win_tiles = parse_tiles_input(&TilesInput::List(vec![req.win_tile.clone()]))?;
    if win_tiles.len() != 1 {
        bail!("和牌张必须恰好是一张牌");
    }
    let win = win_tiles[0].clone();

    let parsed_melds = parse_melds(req.melds.as_deref())?;
    let dora = match &req.dora_indicators {
        Some(v) => parse_tiles_input(v)?,
        None => Vec::new(),
    };
    let ura = match &req.ura_indicators {
        Some(v) => parse_tiles_input(v)?,
        None => Vec::new(),
    };
    if dora.len() > 5 {
        bail!("宝牌指示牌不能超过 5 张");
    }
    if ura.len() > 5 {
        bail!("里宝牌指示牌不能超过 5 张");
    }

    if req.tiles_include_win {
        if let Some(pos) = standing.iter().position(|t| t == &win) {
            standing.remove(pos);
        } else {
            bail!("和牌张不在手牌中");
        }
    }

    let effective = standing.len() + 3 * parsed_melds.len();
    if effective != 13 {
        bail!("和牌手牌张数不正确：需要 13 张有效牌，实际 {effective} 张");
    }

    let win_slice = [win.clone()];
    let mut groups: Vec<&[String]> = vec![standing.as_slice(), &win_slice, dora.as_slice(), ura.as_slice()];
    for m in &parsed_melds {
        groups.push(m.tiles.as_slice());
    }
    validate_copy_limits(groups)?;

    let pw = wind_34(&req.player_wind, "自风")?;
    let rw = wind_34(&req.round_wind, "场风")?;
    let is_dealer = pw == 27;

    let has_open = parsed_melds.iter().any(|m| m.kind != "ankan");
    if has_open && (req.is_riichi || req.is_daburu_riichi) {
        bail!("副露后不能立直");
    }
    if req.honba < 0 || req.kyotaku < 0 {
        bail!("本场和供托不能为负数");
    }

    let mut closed_with_win = standing.clone();
    closed_with_win.push(win.clone());

    let core_params = ScoreCoreParams {
        closed_with_win,
        win_tile: win.clone(),
        melds: parsed_melds
            .iter()
            .map(|m| (m.kind.clone(), m.tiles.clone()))
            .collect(),
        dora_indicators: dora.clone(),
        ura_indicators: ura.clone(),
        is_tsumo: req.is_tsumo,
        is_riichi: req.is_riichi && !req.is_daburu_riichi,
        is_daburu_riichi: req.is_daburu_riichi,
        is_ippatsu: req.is_ippatsu,
        is_rinshan: req.is_rinshan,
        is_chankan: req.is_chankan,
        is_haitei: req.is_haitei,
        is_houtei: req.is_houtei,
        is_tenhou: req.is_tenhou,
        is_chiihou: req.is_chiihou,
        player_wind: pw,
        round_wind: rw,
        honba: req.honba,
        kyotaku: req.kyotaku,
    };

    match score_core(&core_params) {
        Err(msg) => Ok(json!({
            "valid": false,
            "error": msg,
            "han": 0,
            "fu": 0,
            "yaku_level": "",
            "level_cn": "",
            "yaku": [],
            "points": null,
            "summary": msg,
            "is_dealer": is_dealer,
            "is_tsumo": req.is_tsumo,
            "closed": standing,
            "win_tile": win,
            "melds": parsed_melds,
            "dora_indicators": dora,
            "ura_indicators": ura,
        })
        .to_string()),
        Ok(res) => {
            let yaku_names: Vec<&str> = res
                .yaku
                .iter()
                .filter_map(|y| y.get("name").and_then(Value::as_str))
                .collect();
            let yaku_text = if yaku_names.is_empty() {
                "无役".to_string()
            } else {
                yaku_names.join("・")
            };
            let han_fu = if res.fu > 0 {
                format!("{}番{}符", res.han, res.fu)
            } else {
                format!("{}番", res.han)
            };
            let mut summary_parts = vec![yaku_text, han_fu];
            if !res.level_cn.is_empty() {
                summary_parts.push(res.level_cn.clone());
            }
            if let Some(total) = res.points.get("total").and_then(Value::as_i64) {
                summary_parts.push(format!("共 {total} 点"));
            }
            Ok(json!({
                "valid": true,
                "error": null,
                "han": res.han,
                "fu": res.fu,
                "yaku_level": res.yaku_level,
                "level_cn": res.level_cn,
                "yaku": res.yaku,
                "points": res.points,
                "summary": summary_parts.join(" "),
                "is_dealer": is_dealer,
                "is_tsumo": req.is_tsumo,
                "closed": standing,
                "win_tile": win,
                "melds": parsed_melds,
                "dora_indicators": dora,
                "ura_indicators": ura,
            })
            .to_string())
        }
    }
}

// ============================================================================
// 3. Kyoku Settlement Analyzer (matches `settlement.py::analyze_kyoku`)
// ============================================================================

#[derive(Debug, Clone)]
struct TrackedMeld {
    kind: String,
    tiles: Vec<String>,
    called: Option<String>,
    from_rel: Option<i64>,
}

fn take_tile(hand: &mut Vec<String>, tile: &str) {
    if let Some(pos) = hand.iter().position(|t| t == tile) {
        hand.remove(pos);
        return;
    }
    let base = base_tile(tile);
    if let Some(pos) = hand.iter().position(|t| base_tile(t) == base) {
        hand.remove(pos);
    }
}

pub fn analyze_kyoku_json(events_json: &str) -> Result<String> {
    let events: Vec<Value> = serde_json::from_str(events_json)?;
    let start = events
        .iter()
        .find(|e| e.get("type").and_then(Value::as_str) == Some("start_kyoku"))
        .ok_or_else(|| anyhow::anyhow!("event slice does not contain start_kyoku"))?;

    let mut hands: [Vec<String>; 4] = Default::default();
    if let Some(tehais) = start.get("tehais").and_then(Value::as_array) {
        for (i, h) in tehais.iter().take(4).enumerate() {
            if let Some(arr) = h.as_array() {
                hands[i] = arr
                    .iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect();
            }
        }
    }
    let mut melds: [Vec<TrackedMeld>; 4] = Default::default();
    let mut riichi = [false; 4];
    let mut double_riichi = [false; 4];
    let mut ippatsu = [false; 4];
    let mut can_w_riichi = [true; 4];
    let mut rinshan = [false; 4];
    let mut last_dahai: Option<(usize, String)> = None;
    let mut last_tsumo: [Option<String>; 4] = Default::default();
    let mut kakan_pending: Option<(usize, String)> = None;
    let mut draw_count: usize = 0;
    let mut dora_indicators: Vec<String> = start
        .get("dora_marker")
        .and_then(Value::as_str)
        .map(|s| vec![s.to_string()])
        .unwrap_or_default();

    let oya = start.get("oya").and_then(Value::as_u64).unwrap_or(0) as usize;
    let bakaze = start
        .get("bakaze")
        .and_then(Value::as_str)
        .unwrap_or("E")
        .to_string();
    let kyoku_1 = start.get("kyoku").and_then(Value::as_i64).unwrap_or(1);
    let honba = start.get("honba").and_then(Value::as_i64).unwrap_or(0);
    let kyotaku = start.get("kyotaku").and_then(Value::as_i64).unwrap_or(0);
    let scores_before: Vec<i64> = start
        .get("scores")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().map(|v| v.as_i64().unwrap_or(0)).collect())
        .filter(|v: &Vec<i64>| v.len() == 4)
        .unwrap_or_else(|| vec![0, 0, 0, 0]);

    let mut wins: Vec<Value> = Vec::new();
    let mut ryukyoku_deltas: Option<Vec<i64>> = None;
    let mut ryukyoku_actor: Option<usize> = None;
    let mut ryukyoku_reason = String::new();
    let mut prev_kind: Option<String> = None;
    let mut prev_tsumo_actor: Option<usize> = None;

    for ev in &events {
        let kind = ev.get("type").and_then(Value::as_str).unwrap_or("");
        match kind {
            "start_kyoku" => prev_kind = Some("start_kyoku".to_string()),
            "end_kyoku" => break,
            "tsumo" => {
                let actor = ev.get("actor").and_then(Value::as_u64).unwrap_or(0) as usize;
                let pai = ev.get("pai").and_then(Value::as_str).unwrap_or("").to_string();
                if actor < 4 {
                    hands[actor].push(pai.clone());
                    last_tsumo[actor] = Some(pai);
                    draw_count += 1;
                    kakan_pending = None;
                    prev_kind = Some("tsumo".to_string());
                    prev_tsumo_actor = Some(actor);
                }
            }
            "dahai" => {
                let actor = ev.get("actor").and_then(Value::as_u64).unwrap_or(0) as usize;
                let pai = ev.get("pai").and_then(Value::as_str).unwrap_or("").to_string();
                if actor < 4 {
                    take_tile(&mut hands[actor], &pai);
                    last_dahai = Some((actor, pai));
                    can_w_riichi[actor] = false;
                    ippatsu[actor] = false;
                    rinshan[actor] = false;
                    kakan_pending = None;
                    prev_kind = Some("dahai".to_string());
                }
            }
            "chi" | "pon" | "daiminkan" => {
                let actor = ev.get("actor").and_then(Value::as_u64).unwrap_or(0) as usize;
                let target = ev.get("target").and_then(Value::as_u64).unwrap_or(0) as usize;
                let pai = ev.get("pai").and_then(Value::as_str).unwrap_or("").to_string();
                let consumed: Vec<String> = ev
                    .get("consumed")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                if actor < 4 {
                    for t in &consumed {
                        take_tile(&mut hands[actor], t);
                    }
                    let mut tiles = consumed;
                    tiles.push(pai.clone());
                    melds[actor].push(TrackedMeld {
                        kind: kind.to_string(),
                        tiles,
                        called: Some(pai),
                        from_rel: Some(((target + 4 - actor) % 4) as i64),
                    });
                    can_w_riichi = [false; 4];
                    ippatsu = [false; 4];
                    kakan_pending = None;
                    if kind == "daiminkan" {
                        rinshan[actor] = true;
                    }
                    prev_kind = Some(kind.to_string());
                }
            }
            "kakan" => {
                let actor = ev.get("actor").and_then(Value::as_u64).unwrap_or(0) as usize;
                let pai = ev.get("pai").and_then(Value::as_str).unwrap_or("").to_string();
                let consumed: Vec<String> = ev
                    .get("consumed")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                if actor < 4 {
                    take_tile(&mut hands[actor], &pai);
                    let b = tile_to_34(&pai);
                    let mut upgraded = false;
                    for m in &mut melds[actor] {
                        if m.kind == "pon"
                            && m.tiles.first().and_then(|t| tile_to_34(t)) == b
                        {
                            m.kind = "shouminkan".to_string();
                            let mut tiles = consumed.clone();
                            tiles.push(pai.clone());
                            m.tiles = tiles;
                            upgraded = true;
                            break;
                        }
                    }
                    if !upgraded {
                        let called = consumed.first().cloned().unwrap_or_else(|| pai.clone());
                        let mut tiles = consumed;
                        tiles.push(pai.clone());
                        melds[actor].push(TrackedMeld {
                            kind: "shouminkan".to_string(),
                            tiles,
                            called: Some(called),
                            from_rel: None,
                        });
                    }
                    can_w_riichi = [false; 4];
                    ippatsu = [false; 4];
                    rinshan[actor] = true;
                    kakan_pending = Some((actor, pai));
                    prev_kind = Some("kakan".to_string());
                }
            }
            "ankan" => {
                let actor = ev.get("actor").and_then(Value::as_u64).unwrap_or(0) as usize;
                let consumed: Vec<String> = ev
                    .get("consumed")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                if actor < 4 {
                    for t in &consumed {
                        take_tile(&mut hands[actor], t);
                    }
                    melds[actor].push(TrackedMeld {
                        kind: "ankan".to_string(),
                        tiles: consumed,
                        called: None,
                        from_rel: None,
                    });
                    can_w_riichi = [false; 4];
                    ippatsu = [false; 4];
                    rinshan[actor] = true;
                    kakan_pending = None;
                    prev_kind = Some("ankan".to_string());
                }
            }
            "dora" => {
                if let Some(m) = ev.get("dora_marker").and_then(Value::as_str) {
                    dora_indicators.push(m.to_string());
                }
                kakan_pending = None;
            }
            "reach" => {
                let actor = ev.get("actor").and_then(Value::as_u64).unwrap_or(0) as usize;
                if actor < 4 {
                    if can_w_riichi[actor] {
                        double_riichi[actor] = true;
                    }
                    kakan_pending = None;
                    prev_kind = Some("reach".to_string());
                }
            }
            "reach_accepted" => {
                let actor = ev.get("actor").and_then(Value::as_u64).unwrap_or(0) as usize;
                if actor < 4 {
                    riichi[actor] = true;
                    ippatsu[actor] = true;
                }
            }
            "ryukyoku" => {
                let d: Vec<i64> = ev
                    .get("deltas")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().map(|v| v.as_i64().unwrap_or(0)).collect())
                    .filter(|v: &Vec<i64>| v.len() == 4)
                    .unwrap_or_else(|| vec![0, 0, 0, 0]);
                ryukyoku_reason = ev
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                if let Some(a) = ev.get("actor").and_then(Value::as_u64) {
                    ryukyoku_actor = Some(a as usize);
                } else if prev_kind.as_deref() == Some("tsumo")
                    && prev_tsumo_actor.is_some()
                    && melds.iter().all(Vec::is_empty)
                    && riichi.iter().all(|&r| !r)
                    && d.iter().all(|&v| v == 0)
                {
                    ryukyoku_actor = prev_tsumo_actor;
                    if ryukyoku_reason.is_empty() {
                        ryukyoku_reason = "kyuushu".to_string();
                    }
                }
                ryukyoku_deltas = Some(d);
                prev_kind = Some("ryukyoku".to_string());
            }
            "hora" => {
                let actor = ev.get("actor").and_then(Value::as_u64).unwrap_or(0) as usize;
                let target = ev.get("target").and_then(Value::as_u64).unwrap_or(0) as usize;
                let is_tsumo = actor == target;
                let mut is_chankan = false;
                let win_tile = if is_tsumo {
                    last_tsumo[actor].clone()
                } else if let Some((kp_actor, ref kp_tile)) = kakan_pending {
                    if kp_actor != actor {
                        is_chankan = true;
                        Some(kp_tile.clone())
                    } else {
                        last_dahai.as_ref().map(|(_, p)| p.clone())
                    }
                } else {
                    last_dahai.as_ref().map(|(_, p)| p.clone())
                }
                .unwrap_or_else(|| {
                    hands[actor]
                        .last()
                        .cloned()
                        .unwrap_or_else(|| "1m".to_string())
                });

                let mut closed = hands[actor].clone();
                if !is_tsumo {
                    closed.push(win_tile.clone());
                }
                let win_deltas: Vec<i64> = ev
                    .get("deltas")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().map(|v| v.as_i64().unwrap_or(0)).collect())
                    .filter(|v: &Vec<i64>| v.len() == 4)
                    .unwrap_or_else(|| vec![0, 0, 0, 0]);
                let ura_indicators: Vec<String> = ev
                    .get("ura_markers")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default();

                let is_dealer = actor == oya;
                let is_rinshan = is_tsumo && rinshan[actor];
                let is_haitei = is_tsumo && draw_count >= 70 && !is_rinshan;
                let is_houtei = !is_tsumo && draw_count >= 70 && !is_chankan;
                let first_turn = can_w_riichi[actor];
                let is_tenhou = is_tsumo && first_turn && actor == oya;
                let is_chiihou = is_tsumo && first_turn && actor != oya;
                let rw = wind_34(&bakaze, "场风").unwrap_or(27);
                let pw = 27 + ((actor + 4 - oya) % 4) as u8;

                let melds_json: Vec<Value> = melds[actor]
                    .iter()
                    .map(|m| {
                        json!({
                            "type": m.kind,
                            "tiles": m.tiles,
                            "called": m.called,
                            "from_rel": m.from_rel,
                        })
                    })
                    .collect();

                let core_params = ScoreCoreParams {
                    closed_with_win: closed.clone(),
                    win_tile: win_tile.clone(),
                    melds: melds[actor]
                        .iter()
                        .map(|m| (m.kind.clone(), m.tiles.clone()))
                        .collect(),
                    dora_indicators: dora_indicators.clone(),
                    ura_indicators: if riichi[actor] {
                        ura_indicators.clone()
                    } else {
                        Vec::new()
                    },
                    is_tsumo,
                    is_riichi: riichi[actor] && !double_riichi[actor],
                    is_daburu_riichi: riichi[actor] && double_riichi[actor],
                    is_ippatsu: riichi[actor] && ippatsu[actor],
                    is_rinshan,
                    is_chankan,
                    is_haitei,
                    is_houtei,
                    is_tenhou,
                    is_chiihou,
                    player_wind: pw,
                    round_wind: rw,
                    honba: 0,
                    kyotaku: 0,
                };

                let win_obj = match score_core(&core_params) {
                    Ok(scored) => json!({
                        "actor": actor,
                        "target": target,
                        "is_tsumo": is_tsumo,
                        "is_dealer": is_dealer,
                        "win_tile": win_tile,
                        "closed": closed,
                        "melds": melds_json,
                        "deltas": win_deltas,
                        "dora_indicators": dora_indicators,
                        "ura_indicators": ura_indicators,
                        "riichi": riichi[actor],
                        "double_riichi": double_riichi[actor],
                        "yaku": scored.yaku,
                        "fu_details": scored.fu_details,
                        "han": scored.han,
                        "fu": scored.fu,
                        "yaku_level": scored.yaku_level,
                        "level_cn": scored.level_cn,
                        "points": {
                            "main": scored.points["main"],
                            "additional": scored.points["additional"],
                            "total": scored.points["total"],
                        },
                        "error": null,
                    }),
                    Err(err) => json!({
                        "actor": actor,
                        "target": target,
                        "is_tsumo": is_tsumo,
                        "is_dealer": is_dealer,
                        "win_tile": win_tile,
                        "closed": closed,
                        "melds": melds_json,
                        "deltas": win_deltas,
                        "dora_indicators": dora_indicators,
                        "ura_indicators": ura_indicators,
                        "riichi": riichi[actor],
                        "double_riichi": double_riichi[actor],
                        "yaku": [],
                        "fu_details": [],
                        "han": null,
                        "fu": null,
                        "yaku_level": "",
                        "level_cn": "",
                        "points": null,
                        "error": err,
                    }),
                };
                wins.push(win_obj);
            }
            _ => {}
        }
    }

    let mut deltas = vec![0i64; 4];
    if !wins.is_empty() {
        for w in &wins {
            if let Some(wd) = w.get("deltas").and_then(Value::as_array) {
                for (i, v) in wd.iter().take(4).enumerate() {
                    deltas[i] += v.as_i64().unwrap_or(0);
                }
            }
        }
    } else if let Some(ref rd) = ryukyoku_deltas {
        deltas = rd.clone();
    }

    let riichi_deposits: Vec<i64> = (0..4).map(|i| if riichi[i] { 1000 } else { 0 }).collect();
    let scores_after: Vec<i64> = (0..4)
        .map(|i| scores_before[i] + deltas[i] - riichi_deposits[i])
        .collect();

    let mut transfers: Vec<Value> = Vec::new();
    let mut pot_collected: Option<(usize, i64)> = None;
    if !wins.is_empty() {
        for w in &wins {
            let actor = w["actor"].as_u64().unwrap_or(0) as usize;
            let target = w["target"].as_u64().unwrap_or(0) as usize;
            let is_tsumo = w["is_tsumo"].as_bool().unwrap_or(false);
            let wd: Vec<i64> = w["deltas"]
                .as_array()
                .map(|a| a.iter().map(|v| v.as_i64().unwrap_or(0)).collect())
                .unwrap_or_else(|| vec![0, 0, 0, 0]);
            let pot = if !is_tsumo {
                let paid = -wd[target];
                if paid > 0 {
                    transfers.push(json!({
                        "from": target,
                        "to": actor,
                        "amount": paid,
                        "kind": "ron",
                    }));
                }
                wd[actor] - paid
            } else {
                let mut paid_total = 0;
                for pid in 0..4 {
                    if pid != actor && wd[pid] < 0 {
                        let amt = -wd[pid];
                        paid_total += amt;
                        transfers.push(json!({
                            "from": pid,
                            "to": actor,
                            "amount": amt,
                            "kind": "tsumo",
                        }));
                    }
                }
                wd[actor] - paid_total
            };
            if pot > 0 {
                match pot_collected {
                    Some((pa, ref mut amt)) if pa == actor => *amt += pot,
                    _ => pot_collected = Some((actor, pot)),
                }
            }
        }
    } else if let Some(ref rd) = ryukyoku_deltas {
        let mut payers: Vec<(usize, i64)> = (0..4)
            .filter(|&p| rd[p] < 0)
            .map(|p| (p, -rd[p]))
            .collect();
        let mut receivers: Vec<(usize, i64)> = (0..4)
            .filter(|&p| rd[p] > 0)
            .map(|p| (p, rd[p]))
            .collect();
        let max_d = rd.iter().copied().max().unwrap_or(0);
        let t_kind = if max_d <= 3000 { "noten" } else { "nagashi" };
        let (mut pi, mut ri) = (0, 0);
        while pi < payers.len() && ri < receivers.len() {
            let amt = payers[pi].1.min(receivers[ri].1);
            if amt > 0 {
                transfers.push(json!({
                    "from": payers[pi].0,
                    "to": receivers[ri].0,
                    "amount": amt,
                    "kind": t_kind,
                }));
            }
            payers[pi].1 -= amt;
            receivers[ri].1 -= amt;
            if payers[pi].1 == 0 {
                pi += 1;
            }
            if receivers[ri].1 == 0 {
                ri += 1;
            }
        }
    }

    let mut ryukyoku_hands: Vec<Value> = Vec::new();
    if wins.is_empty() && ryukyoku_deltas.is_some() {
        if let Some(ra) = ryukyoku_actor {
            if ra < 4 && !hands[ra].is_empty() && !hands[ra].iter().any(|t| t == "?") {
                let m_json: Vec<Value> = melds[ra]
                    .iter()
                    .map(|m| {
                        json!({
                            "type": m.kind,
                            "tiles": m.tiles,
                            "called": m.called,
                            "from_rel": m.from_rel,
                        })
                    })
                    .collect();
                ryukyoku_hands.push(json!({
                    "player_id": ra,
                    "reason": "kyuushu",
                    "closed": hands[ra],
                    "melds": m_json,
                    "last_tsumo": last_tsumo[ra],
                }));
            }
        } else {
            for pid in 0..4 {
                if hands[pid].is_empty() || hands[pid].iter().any(|t| t == "?") {
                    continue;
                }
                let mut counts = [0u8; 34];
                let mut ok = true;
                for t in &hands[pid] {
                    if let Some(idx) = tile_to_34(t) {
                        counts[idx] += 1;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                let sh = calc_shanten(&counts, melds[pid].is_empty());
                if sh == 0 {
                    let m_json: Vec<Value> = melds[pid]
                        .iter()
                        .map(|m| {
                            json!({
                                "type": m.kind,
                                "tiles": m.tiles,
                                "called": m.called,
                                "from_rel": m.from_rel,
                            })
                        })
                        .collect();
                    ryukyoku_hands.push(json!({
                        "player_id": pid,
                        "reason": "tenpai",
                        "closed": hands[pid],
                        "melds": m_json,
                    }));
                }
            }
        }
    }

    let pot_json = pot_collected.map(|(a, amt)| json!({ "actor": a, "amount": amt }));
    let final_reason = if !ryukyoku_reason.is_empty() {
        ryukyoku_reason
    } else if ryukyoku_actor.is_some() {
        "kyuushu".to_string()
    } else {
        "exhaustive".to_string()
    };

    Ok(json!({
        "kind": if wins.is_empty() { "ryukyoku" } else { "hora" },
        "kyoku": kyoku_1,
        "honba": honba,
        "kyotaku": kyotaku,
        "bakaze": bakaze,
        "oya": oya,
        "scores_before": scores_before,
        "scores_after": scores_after,
        "deltas": deltas,
        "transfers": transfers,
        "riichi_deposits": riichi_deposits,
        "pot_collected": pot_json,
        "wins": wins,
        "ryukyoku_deltas": ryukyoku_deltas,
        "ryukyoku_reason": final_reason,
        "ryukyoku_hands": ryukyoku_hands,
    })
    .to_string())
}

// ============================================================================
// 4. Opening Hand Score (matches `calculator.py::score_opening_hand`)
// ============================================================================

pub fn score_opening_hand(
    hand: &[String],
    dora_indicator: Option<&str>,
    bakaze: &str,
    jikaze: &str,
) -> Option<f64> {
    if hand.len() != 13 || hand.iter().any(|t| t == "?") {
        return None;
    }
    let mut counts = [0u8; 34];
    let mut aka_count = 0usize;
    for t in hand {
        let idx = tile_to_34(t)?;
        counts[idx] += 1;
        if is_red(t) {
            aka_count += 1;
        }
    }

    let ind_idx = dora_indicator.and_then(tile_to_34);
    let dora_idx = ind_idx.map(next_dora_index);

    let sh = calc_shanten(&counts, true).clamp(0, 6);
    let shanten_pts = (76.0 - 12.0 * f64::from(sh)).max(0.0);

    let mut ukeire = 0usize;
    for i in 0..34 {
        let used = counts[i] as usize + usize::from(ind_idx == Some(i));
        if used >= 4 {
            continue;
        }
        let rem = 4 - used;
        counts[i] += 1;
        if calc_shanten(&counts, true) < sh {
            ukeire += rem;
        }
        counts[i] -= 1;
    }
    let ukeire_pts = ((ukeire as f64 / 56.0) * 14.0).min(14.0);

    let dora_total = aka_count + dora_idx.map(|d| counts[d] as usize).unwrap_or(0);
    let dora_pts = (dora_total as f64 * 4.5).min(18.0);

    let mut yakuhai_indices = vec![31usize, 32, 33];
    if let Some(b) = tile_to_34(bakaze) {
        yakuhai_indices.push(b);
    }
    if let Some(j) = tile_to_34(jikaze) {
        yakuhai_indices.push(j);
    }
    let mut yakuhai_pts = 0.0f64;
    for y_idx in yakuhai_indices {
        if counts[y_idx] >= 3 {
            yakuhai_pts += 5.0;
        } else if counts[y_idx] == 2 {
            yakuhai_pts += 3.0;
        }
    }
    yakuhai_pts = yakuhai_pts.min(10.0);
    let value_pts = (dora_pts + yakuhai_pts).min(22.0);

    let isolated_honors = (27..34)
        .filter(|&i| counts[i] == 1 && Some(i) != dora_idx)
        .count();
    let orphan_penalty = (isolated_honors as f64 * 1.2).min(6.0);

    let total = (shanten_pts + ukeire_pts + value_pts - orphan_penalty).clamp(0.0, 100.0);
    Some((total * 10.0).round() / 10.0)
}

// ============================================================================
// 5. Heuristic Policy Evaluator (matches `heuristic.py::HeuristicEngine`)
// ============================================================================

pub fn heuristic_evaluate(
    tehai: &[u8; 34],
    mask: &[bool; ACTION_SPACE],
    remaining: &[u8; 34],
    last_kawa_tile: Option<&str>,
) -> Vec<f64> {
    const TEMPERATURE: f64 = 1.5;

    let ukeire_of = |counts: &[u8; 34], sh: i8| -> usize {
        let mut total = 0usize;
        let allow_ck = counts.iter().sum::<u8>() >= 12;
        for tid in 0..34 {
            if counts[tid] >= 4 || remaining[tid] == 0 {
                continue;
            }
            let mut w = *counts;
            w[tid] += 1;
            if calc_shanten(&w, allow_ck) < sh {
                total += remaining[tid] as usize;
            }
        }
        total
    };

    let mut scores = [-1e9f64; ACTION_SPACE];
    let mut legal = Vec::new();
    for (a, &ok) in mask.iter().enumerate() {
        if ok {
            scores[a] = 0.0;
            legal.push(a);
        }
    }
    if legal.is_empty() {
        return vec![0.0; ACTION_SPACE];
    }

    if mask[43] {
        scores[43] = 100.0;
    }

    let action_tile = |a: usize| -> Option<usize> {
        match a {
            0..=33 => Some(a),
            34 => Some(4),
            35 => Some(13),
            36 => Some(22),
            _ => None,
        }
    };

    let discard_actions: Vec<usize> = legal.iter().copied().filter(|&a| a <= 36).collect();
    let mut best_discard = -1e9f64;
    let allow_ck_hand = tehai.iter().sum::<u8>() >= 13;

    if !discard_actions.is_empty() {
        for &a in &discard_actions {
            let Some(tid) = action_tile(a) else { continue };
            if tehai[tid] == 0 {
                continue;
            }
            let mut after = *tehai;
            after[tid] -= 1;
            let sh = calc_shanten(&after, allow_ck_hand);
            let uk = ukeire_of(&after, sh);
            let mut score = -f64::from(sh) * 12.0 + uk as f64 * 0.25;
            if a >= 34 {
                score -= 0.3;
            }
            scores[a] = score;
            if score > best_discard {
                best_discard = score;
            }
        }
    }

    if mask[37] {
        scores[37] = if best_discard > -1e8 {
            best_discard + 5.0
        } else {
            50.0
        };
    }

    if discard_actions.is_empty() {
        let cur_sh = calc_shanten(tehai, allow_ck_hand);
        if mask[45] {
            scores[45] = -f64::from(cur_sh) * 12.0;
        }
        if !mask[43] {
            if let Some(kid) = last_kawa_tile.and_then(tile_to_34) {
                let mut candidates: Vec<(usize, [isize; 2])> = Vec::new();
                let k = kid as isize;
                if mask[38] {
                    candidates.push((38, [k + 1, k + 2]));
                }
                if mask[39] {
                    candidates.push((39, [k - 1, k + 1]));
                }
                if mask[40] {
                    candidates.push((40, [k - 2, k - 1]));
                }
                if mask[41] {
                    candidates.push((41, [k, k]));
                }
                for (act, consumed) in candidates {
                    let mut counts = *tehai;
                    let mut possible = true;
                    for cid in consumed {
                        if !(0..34).contains(&cid) || counts[cid as usize] == 0 {
                            possible = false;
                            break;
                        }
                        counts[cid as usize] -= 1;
                    }
                    if possible {
                        let csh = calc_shanten(&counts, false);
                        scores[act] = -f64::from(csh) * 12.0 - 0.8;
                    }
                }
            }
        }
    }

    let max_val = legal
        .iter()
        .map(|&a| scores[a].clamp(-1e6, 1e6))
        .fold(f64::NEG_INFINITY, f64::max);
    let mut probs = vec![0.0f64; ACTION_SPACE];
    let mut sum = 0.0f64;
    for &a in &legal {
        let v = ((scores[a].clamp(-1e6, 1e6) - max_val) / TEMPERATURE).exp();
        probs[a] = v;
        sum += v;
    }
    if sum > 0.0 && sum.is_finite() {
        for &a in &legal {
            probs[a] /= sum;
        }
    } else {
        let p = 1.0 / legal.len() as f64;
        for &a in &legal {
            probs[a] = p;
        }
    }
    probs
}

/// Ensures Tile is referenced cleanly (prevents dead-code warnings if needed).
#[allow(dead_code)]
fn _parse_tile(s: &str) -> Option<Tile> {
    s.parse::<Tile>().ok()
}
