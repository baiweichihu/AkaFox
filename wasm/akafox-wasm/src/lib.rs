#![allow(clippy::manual_range_patterns)]

pub mod agent;
pub mod algo;
pub mod arena;
mod array;
pub mod chi_type;
pub mod consts;
pub mod hand;
mod macros;
pub mod mjai;
mod rankings;
pub mod state;
pub mod tile;
pub mod tools;
mod vec_ops;

use arena::InteractiveTable;
use js_sys::{Float32Array, Uint8Array};
use serde_json::json;
use state::PlayerState;
use wasm_bindgen::prelude::*;

fn to_js_err(err: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&err.to_string())
}

#[wasm_bindgen]
pub fn init_tables() {
    algo::shanten::ensure_init();
    algo::agari::ensure_init();
}

/// Pair of encoded observation (`1012 * 34` float32) and legal action mask (`46` uint8).
#[wasm_bindgen]
pub struct EncodedObs {
    obs: Vec<f32>,
    mask: Vec<u8>,
}

#[wasm_bindgen]
impl EncodedObs {
    #[wasm_bindgen(getter)]
    pub fn obs(&self) -> Float32Array {
        Float32Array::from(self.obs.as_slice())
    }

    #[wasm_bindgen(getter)]
    pub fn mask(&self) -> Uint8Array {
        Uint8Array::from(self.mask.as_slice())
    }
}

#[wasm_bindgen]
pub struct WasmInteractiveTable {
    inner: InteractiveTable,
}

#[wasm_bindgen]
impl WasmInteractiveTable {
    /// Creates a new interactive table.
    /// `seed_lo` and `seed_hi` are passed as JS `BigInt` (`u64`) or 32-bit pairs;
    /// using `u64` (`BigInt` in JS) preserves full 64-bit Tenhou seed fidelity.
    #[wasm_bindgen(constructor)]
    pub fn new(
        length: u8,
        seed_a: u64,
        seed_b: u64,
        init_scores_json: &str,
        negative_points_continue: bool,
        pause_on_kyoku_end: bool,
        aka_dora: bool,
    ) -> Result<WasmInteractiveTable, JsValue> {
        let scores: [i32; 4] = if init_scores_json.is_empty() {
            [25000; 4]
        } else {
            serde_json::from_str(init_scores_json).map_err(to_js_err)?
        };
        Ok(Self {
            inner: InteractiveTable::with_seed(
                length,
                (seed_a, seed_b),
                scores,
                negative_points_continue,
                pause_on_kyoku_end,
                aka_dora,
            ),
        })
    }

    #[wasm_bindgen(getter)]
    pub fn length(&self) -> u8 {
        self.inner.length()
    }
    #[wasm_bindgen(getter)]
    pub fn ended(&self) -> bool {
        self.inner.ended()
    }
    #[wasm_bindgen(getter)]
    pub fn paused_kyoku_end(&self) -> bool {
        self.inner.paused_kyoku_end()
    }
    #[wasm_bindgen(getter)]
    pub fn kyoku(&self) -> u8 {
        self.inner.kyoku()
    }
    #[wasm_bindgen(getter)]
    pub fn honba(&self) -> u8 {
        self.inner.honba()
    }
    #[wasm_bindgen(getter)]
    pub fn kyotaku(&self) -> u8 {
        self.inner.kyotaku()
    }
    #[wasm_bindgen(getter)]
    pub fn scores_json(&self) -> String {
        serde_json::to_string(&self.inner.scores()).unwrap_or_else(|_| "[25000,25000,25000,25000]".to_string())
    }

    pub fn poll(&mut self) -> Result<String, JsValue> {
        self.inner.poll_json().map_err(to_js_err)
    }

    pub fn step(&mut self, reactions_json: &str) -> Result<String, JsValue> {
        self.inner.step_json_str(reactions_json).map_err(to_js_err)
    }

    pub fn snapshot(&self, reveal_hidden: bool, viewer: u8) -> Result<String, JsValue> {
        self.inner
            .snapshot_json(reveal_hidden, viewer)
            .map_err(to_js_err)
    }

    pub fn action_to_mjai(
        &self,
        player_id: u8,
        action: usize,
        kan_tile: Option<String>,
    ) -> Result<String, JsValue> {
        self.inner
            .action_to_mjai_json(player_id, action, kan_tile.as_deref())
            .map_err(to_js_err)
    }

    pub fn export_mjai_log(&self) -> Result<String, JsValue> {
        self.inner.export_mjai_log_json().map_err(to_js_err)
    }

    pub fn encode_obs(
        &self,
        player_id: u8,
        version: u32,
        at_kan_select: bool,
    ) -> Result<EncodedObs, JsValue> {
        let state = self.inner.state_of(player_id).map_err(to_js_err)?;
        let (obs, mask) = state.encode_obs(version, at_kan_select);
        let obs_vec = obs.into_raw_vec_and_offset().0;
        let mask_vec: Vec<u8> = mask.iter().map(|&b| u8::from(b)).collect();
        Ok(EncodedObs {
            obs: obs_vec,
            mask: mask_vec,
        })
    }

    pub fn player_meta_json(&self, player_id: u8) -> Result<String, JsValue> {
        let state = self.inner.state_of(player_id).map_err(to_js_err)?;
        Ok(player_state_meta_json(state))
    }

    pub fn validate_reaction(&self, player_id: u8, mjai_json: &str) -> Result<(), JsValue> {
        let state = self.inner.state_of(player_id).map_err(to_js_err)?;
        state.validate_reaction_json(mjai_json).map_err(to_js_err)
    }
}

fn player_state_meta_json(state: &PlayerState) -> String {
    let cans = state.last_cans();
    let ankan: Vec<String> = state.ankan_candidates().iter().map(|t| t.to_string()).collect();
    let kakan: Vec<String> = state.kakan_candidates().iter().map(|t| t.to_string()).collect();
    let waits: Vec<usize> = state
        .waits()
        .iter()
        .enumerate()
        .filter_map(|(i, &w)| w.then_some(i))
        .collect();
    let v = json!({
        "player_id": state.player_id(),
        "tehai": state.tehai().to_vec(),
        "akas_in_hand": state.akas_in_hand().to_vec(),
        "shanten": state.shanten(),
        "waits": waits,
        "at_furiten": state.at_furiten(),
        "last_self_tsumo": state.last_self_tsumo().map(|t| t.to_string()),
        "last_kawa_tile": state.last_kawa_tile().map(|t| t.to_string()),
        "ankan_candidates": ankan,
        "kakan_candidates": kakan,
        "self_riichi_declared": state.self_riichi_declared(),
        "self_riichi_accepted": state.self_riichi_accepted(),
        "tiles_seen": state.tiles_seen().to_vec(),
        "last_cans": {
            "can_discard": cans.can_discard,
            "can_chi_low": cans.can_chi_low,
            "can_chi_mid": cans.can_chi_mid,
            "can_chi_high": cans.can_chi_high,
            "can_chi": cans.can_chi(),
            "can_pon": cans.can_pon,
            "can_daiminkan": cans.can_daiminkan,
            "can_kakan": cans.can_kakan,
            "can_ankan": cans.can_ankan,
            "can_kan": cans.can_kan(),
            "can_riichi": cans.can_riichi,
            "can_tsumo_agari": cans.can_tsumo_agari,
            "can_ron_agari": cans.can_ron_agari,
            "can_agari": cans.can_agari(),
            "can_ryukyoku": cans.can_ryukyoku,
            "can_pass": cans.can_pass(),
            "can_act": cans.can_act(),
            "target_actor": cans.target_actor,
        }
    });
    v.to_string()
}

/// Standalone `PlayerState` wrapper for replay frame stepping, validation, and AI review.
#[wasm_bindgen]
pub struct WasmPlayerState {
    inner: PlayerState,
}

#[wasm_bindgen]
impl WasmPlayerState {
    #[wasm_bindgen(constructor)]
    pub fn new(player_id: u8) -> Result<WasmPlayerState, JsValue> {
        if player_id >= 4 {
            return Err(to_js_err(format!("player_id out of range: {player_id}")));
        }
        Ok(Self {
            inner: PlayerState::new(player_id),
        })
    }

    pub fn update(&mut self, mjai_json: &str) -> Result<String, JsValue> {
        let cans = self.inner.update_json(mjai_json).map_err(to_js_err)?;
        serde_json::to_string(&cans).map_err(to_js_err)
    }

    pub fn validate_reaction(&self, mjai_json: &str) -> Result<(), JsValue> {
        self.inner.validate_reaction_json(mjai_json).map_err(to_js_err)
    }

    pub fn public_snapshot(&self) -> String {
        self.inner.public_snapshot().to_string()
    }

    pub fn meta_json(&self) -> String {
        player_state_meta_json(&self.inner)
    }

    pub fn encode_obs(&self, version: u32, at_kan_select: bool) -> EncodedObs {
        let (obs, mask) = self.inner.encode_obs(version, at_kan_select);
        let obs_vec = obs.into_raw_vec_and_offset().0;
        let mask_vec: Vec<u8> = mask.iter().map(|&b| u8::from(b)).collect();
        EncodedObs {
            obs: obs_vec,
            mask: mask_vec,
        }
    }
}

#[wasm_bindgen]
pub fn calculate_tenpai_json(req_json: &str) -> Result<String, JsValue> {
    tools::calculate_tenpai_json(req_json).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn calculate_score_json(req_json: &str) -> Result<String, JsValue> {
    tools::calculate_score_json(req_json).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn analyze_kyoku_json(events_json: &str) -> Result<String, JsValue> {
    tools::analyze_kyoku_json(events_json).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn score_opening_hand_wasm(
    hand_json: &str,
    dora_indicator: Option<String>,
    bakaze: &str,
    jikaze: &str,
) -> Result<JsValue, JsValue> {
    let hand: Vec<String> = serde_json::from_str(hand_json).map_err(to_js_err)?;
    match tools::score_opening_hand(&hand, dora_indicator.as_deref(), bakaze, jikaze) {
        Some(v) => Ok(JsValue::from_f64(v)),
        None => Ok(JsValue::NULL),
    }
}

#[wasm_bindgen]
pub fn heuristic_evaluate_json(
    tehai_json: &str,
    mask_json: &str,
    remaining_json: &str,
    last_kawa_tile: Option<String>,
) -> Result<String, JsValue> {
    let tehai_vec: Vec<u8> = serde_json::from_str(tehai_json).map_err(to_js_err)?;
    let mask_vec: Vec<bool> = serde_json::from_str(mask_json).map_err(to_js_err)?;
    let rem_vec: Vec<u8> = serde_json::from_str(remaining_json).map_err(to_js_err)?;
    let tehai: [u8; 34] = tehai_vec
        .try_into()
        .map_err(|_| to_js_err("tehai must have length 34"))?;
    let mask: [bool; consts::ACTION_SPACE] = mask_vec
        .try_into()
        .map_err(|_| to_js_err("mask must have length 46"))?;
    let remaining: [u8; 34] = rem_vec
        .try_into()
        .map_err(|_| to_js_err("remaining must have length 34"))?;
    let probs = tools::heuristic_evaluate(&tehai, &mask, &remaining, last_kawa_tile.as_deref());
    serde_json::to_string(&probs).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn calc_shanten_34(counts_json: &str, allow_chitoi_kokushi: bool) -> Result<i8, JsValue> {
    let vec: Vec<u8> = serde_json::from_str(counts_json).map_err(to_js_err)?;
    let counts: [u8; 34] = vec
        .try_into()
        .map_err(|_| to_js_err("counts must have length 34"))?;
    Ok(tools::calc_shanten(&counts, allow_chitoi_kokushi))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_interactive_table_and_obs() {
        algo::shanten::ensure_init();
        algo::agari::ensure_init();
        let mut table = InteractiveTable::with_seed(4, (1001, 7), [25000; 4], false, true, true);
        let polled: serde_json::Value = serde_json::from_str(&table.poll_json().unwrap()).unwrap();
        assert_eq!(polled["status"], "acting");
        let actor = polled["actors"][0].as_u64().unwrap() as u8;
        let state = table.state_of(actor).unwrap();
        let (obs, mask) = state.encode_obs(4, false);
        assert_eq!(obs.shape(), &[1012, 34]);
        assert_eq!(mask.len(), 46);
        assert!(mask.iter().any(|&b| b));
        let snap: serde_json::Value =
            serde_json::from_str(&table.snapshot_json(false, 0).unwrap()).unwrap();
        assert_eq!(snap["tiles_left"], 69);
    }

    #[test]
    fn test_detailed_scoring_and_tools() {
        algo::shanten::ensure_init();
        algo::agari::ensure_init();

        // 1. Pinfu Tsumo: 234m 456p 678s 23p 99m + 4p (non-dealer)
        let req = json!({
            "tiles": "234m456p678s23p99m",
            "win_tile": "4p",
            "is_tsumo": true,
            "player_wind": "S",
            "round_wind": "E",
        })
        .to_string();
        let out: serde_json::Value =
            serde_json::from_str(&tools::calculate_score_json(&req).unwrap()).unwrap();
        assert_eq!(out["valid"], true, "{out}");
        assert_eq!(out["han"], 2);
        assert_eq!(out["fu"], 20);
        assert_eq!(out["points"]["total"], 1500);

        // 2. Open Pinfu Ron (副露平和形): 234m 456p 23p 99m + open chi 678s, win 4p (Tanyao? No, 99m -> add 22m for Tanyao!)
        let req_open = json!({
            "tiles": "234m456p23p22m",
            "win_tile": "4p",
            "melds": [{"type": "chi", "tiles": ["6s", "7s", "8s"]}],
            "is_tsumo": false,
            "player_wind": "S",
            "round_wind": "E",
        })
        .to_string();
        let out_open: serde_json::Value =
            serde_json::from_str(&tools::calculate_score_json(&req_open).unwrap()).unwrap();
        assert_eq!(out_open["valid"], true, "{out_open}");
        assert_eq!(out_open["han"], 1);
        assert_eq!(out_open["fu"], 30);
        assert_eq!(out_open["points"]["total"], 1000);

        // 3. Kokushi Musou
        let req_kokushi = json!({
            "tiles": "19m19p19s1234567z",
            "win_tile": "1m",
            "is_tsumo": false,
            "player_wind": "S",
            "round_wind": "E",
        })
        .to_string();
        let out_k: serde_json::Value =
            serde_json::from_str(&tools::calculate_score_json(&req_kokushi).unwrap()).unwrap();
        assert_eq!(out_k["valid"], true, "{out_k}");
        assert_eq!(out_k["yaku_level"], "yakuman");
        assert_eq!(out_k["points"]["total"], 32000);

        // 4. Tenpai 13-tile check: 23456p waits on 1p (4) + 4p (3) + 7p (4) = 11
        let req_tp = json!({"tiles": "123m456p789s23p99m"}).to_string();
        let out_tp: serde_json::Value =
            serde_json::from_str(&tools::calculate_tenpai_json(&req_tp).unwrap()).unwrap();
        assert_eq!(out_tp["is_tenpai"], true);
        assert_eq!(out_tp["ukeire_total"], 11);

        // 5. Opening hand score
        let haipai: Vec<String> = vec![
            "1m","2m","3m","4p","5pr","6p","7s","8s","9s","E","E","P","C"
        ].into_iter().map(String::from).collect();
        let score = tools::score_opening_hand(&haipai, Some("4p"), "E", "E").unwrap();
        assert!(score > 70.0 && score <= 100.0, "opening score={score}");

        // 6. analyze_kyoku_json on a tsumo win
        let kyoku_events = json!([
            {
                "type": "start_kyoku",
                "bakaze": "E",
                "dora_marker": "1m",
                "kyoku": 1,
                "honba": 0,
                "kyotaku": 0,
                "oya": 0,
                "scores": [25000, 25000, 25000, 25000],
                "tehais": [
                    ["2m","3m","4m","4p","5p","6p","6s","7s","8s","2p","3p","9m","9m"],
                    ["1m","1m","1m","2m","3m","4m","5m","6m","7m","8m","9m","E","E"],
                    ["1p","1p","1p","2p","3p","4p","5p","6p","7p","8p","9p","S","S"],
                    ["1s","1s","1s","2s","3s","4s","5s","6s","7s","8s","9s","W","W"]
                ]
            },
            {"type": "tsumo", "actor": 0, "pai": "4p"},
            {"type": "hora", "actor": 0, "target": 0, "deltas": [2100, -700, -700, -700]},
            {"type": "end_kyoku"}
        ]).to_string();
        let settle: serde_json::Value =
            serde_json::from_str(&tools::analyze_kyoku_json(&kyoku_events).unwrap()).unwrap();
        assert_eq!(settle["kind"], "hora");
        assert_eq!(settle["wins"][0]["han"], 13);
        assert_eq!(settle["wins"][0]["fu"], 0);
        assert_eq!(settle["wins"][0]["yaku"][0]["name"], "天和");
    }
}
