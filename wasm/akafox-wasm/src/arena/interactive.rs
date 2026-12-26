use super::board::{Board, BoardState, Poll};
use super::result::KyokuResult;
use crate::agent::action_to_event;
use crate::mjai::{Event, EventExt};
use crate::state::PlayerState;
use crate::tile::Tile;

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::mem;

/// A single, fully observable Tenhou-rules game advanced one decision point at a time.
pub struct InteractiveTable {
    length: u8,
    seed: (u64, u64),

    kyoku: u8,
    honba: u8,
    kyotaku: u8,
    scores: [i32; 4],

    board: Option<BoardState>,
    kyoku_started: bool,
    ended: bool,
    in_renchan: bool,
    negative_points_continue: bool,
    pause_on_kyoku_end: bool,
    aka_dora: bool,
    paused_kyoku: Option<KyokuResult>,
    paused_ended: bool,

    pending: [EventExt; 4],
    game_log: Vec<EventExt>,
}

impl InteractiveTable {
    pub fn with_seed(
        length: u8,
        seed: (u64, u64),
        init_scores: [i32; 4],
        negative_points_continue: bool,
        pause_on_kyoku_end: bool,
        aka_dora: bool,
    ) -> Self {
        Self {
            length,
            seed,
            kyoku: 0,
            honba: 0,
            kyotaku: 0,
            scores: init_scores,
            board: None,
            kyoku_started: false,
            ended: false,
            in_renchan: false,
            negative_points_continue,
            pause_on_kyoku_end,
            aka_dora,
            paused_kyoku: None,
            paused_ended: false,
            pending: Default::default(),
            game_log: Vec::new(),
        }
    }

    pub const fn length(&self) -> u8 {
        self.length
    }
    pub const fn seed(&self) -> (u64, u64) {
        self.seed
    }
    pub const fn paused_kyoku_end(&self) -> bool {
        self.paused_kyoku.is_some()
    }
    pub const fn ended(&self) -> bool {
        self.ended || self.paused_ended
    }
    pub const fn kyoku(&self) -> u8 {
        self.kyoku
    }
    pub const fn honba(&self) -> u8 {
        self.honba
    }
    pub const fn kyotaku(&self) -> u8 {
        self.kyotaku
    }
    pub const fn scores(&self) -> [i32; 4] {
        self.scores
    }
    pub const fn negative_points_continue(&self) -> bool {
        self.negative_points_continue
    }
    pub const fn aka_dora(&self) -> bool {
        self.aka_dora
    }

    fn apply_kyoku_result(&mut self, kyoku_result: KyokuResult) -> bool {
        if !self.negative_points_continue && self.scores.iter().any(|&s| s < 0) {
            self.ended = true;
            return false;
        }

        if kyoku_result.has_abortive_ryukyoku {
            self.honba += 1;
            return true;
        }

        if !kyoku_result.can_renchan {
            self.kyoku += 1;
            if kyoku_result.has_hora {
                self.honba = 0;
            } else {
                self.honba += 1;
            }
            return true;
        }

        let oya = kyoku_result.kyoku as usize % 4;
        if kyoku_result.kyoku >= self.length - 1 && self.scores[oya] >= 30000 {
            let top = self
                .scores
                .iter()
                .enumerate()
                .min_by_key(|&(_, &s)| -s)
                .map(|(i, _)| i)
                .unwrap_or(0);
            if top == oya {
                self.ended = true;
                return false;
            }
        }

        self.in_renchan = true;
        self.honba += 1;
        true
    }

    fn would_end_after(&self, kyoku_result: &KyokuResult) -> bool {
        if !self.negative_points_continue && self.scores.iter().any(|&s| s < 0) {
            return true;
        }
        if kyoku_result.has_abortive_ryukyoku {
            return false;
        }
        if !kyoku_result.can_renchan {
            let next_kyoku = self.kyoku + 1;
            return next_kyoku >= self.length + 4
                || next_kyoku >= self.length && self.scores.iter().any(|&s| s >= 30000);
        }
        let oya = kyoku_result.kyoku as usize % 4;
        if kyoku_result.kyoku >= self.length - 1 && self.scores[oya] >= 30000 {
            let top = self
                .scores
                .iter()
                .enumerate()
                .min_by_key(|&(_, &s)| -s)
                .map(|(i, _)| i)
                .unwrap_or(0);
            return top == oya;
        }
        false
    }

    pub fn state_of(&self, player_id: u8) -> Result<&PlayerState> {
        ensure!(player_id < 4, "player_id must be in 0..=3, got {player_id}");
        let board = self.board.as_ref().context("no active board state")?;
        Ok(&board.player_states()[player_id as usize])
    }

    fn advance(&mut self) -> Result<Value> {
        let mut events: Vec<EventExt> = Vec::new();

        loop {
            if self.ended || self.paused_ended {
                break;
            }

            if let Some(kyoku_result) = self.paused_kyoku.take() {
                if !self.apply_kyoku_result(kyoku_result) {
                    break;
                }
            }

            if !self.kyoku_started {
                if self.kyoku >= self.length + 4
                    || self.kyoku >= self.length
                        && !self.in_renchan
                        && self.scores.iter().any(|&s| s >= 30000)
                {
                    self.ended = true;
                    break;
                }

                let mut next_board = Board {
                    kyoku: self.kyoku,
                    honba: self.honba,
                    kyotaku: self.kyotaku,
                    scores: self.scores,
                    disable_aka: !self.aka_dora,
                    ..Default::default()
                };
                next_board.init_from_seed(self.seed);
                self.board = Some(next_board.into_state());
                self.kyoku_started = true;
            }

            let reactions = mem::take(&mut self.pending);
            let board = self.board.as_mut().context("no active board state")?;
            let poll = board.poll(reactions)?;
            events.extend(board.take_log());

            match poll {
                Poll::InGame => {}
                Poll::End => {
                    self.kyoku_started = false;
                    self.in_renchan = false;

                    let kyoku_result = board.end();
                    self.kyotaku = kyoku_result.kyotaku_left;
                    self.scores = kyoku_result.scores;

                    if self.pause_on_kyoku_end {
                        self.paused_ended = self.would_end_after(&kyoku_result);
                        self.paused_kyoku = Some(kyoku_result);
                        self.game_log.extend(events.iter().cloned());
                        return Ok(json!({
                            "status": "kyoku_end",
                            "actors": Vec::<usize>::new(),
                            "events": events,
                            "scores": self.scores,
                        }));
                    }

                    if !self.apply_kyoku_result(kyoku_result) {
                        break;
                    }
                    continue;
                }
            }

            let board = self.board.as_ref().context("no active board state")?;
            let actors: Vec<usize> = board
                .player_states()
                .iter()
                .enumerate()
                .filter(|(_, s)| s.last_cans().can_act())
                .map(|(i, _)| i)
                .collect();
            ensure!(!actors.is_empty(), "board returned InGame with no actor");

            self.game_log.extend(events.iter().cloned());
            return Ok(json!({
                "status": "acting",
                "actors": actors,
                "events": events,
            }));
        }

        self.game_log.extend(events.iter().cloned());
        Ok(json!({
            "status": "ended",
            "actors": Vec::<usize>::new(),
            "events": events,
            "scores": self.scores,
        }))
    }

    pub fn poll_json(&mut self) -> Result<String> {
        let v = self.advance()?;
        Ok(serde_json::to_string(&v)?)
    }

    pub fn step_json_str(&mut self, reactions_json: &str) -> Result<String> {
        ensure!(!self.ended && !self.paused_ended, "the game has already ended");
        ensure!(
            self.paused_kyoku.is_none(),
            "the kyoku has ended; call poll() to advance to the next kyoku"
        );

        let raw_map: HashMap<String, Value> =
            serde_json::from_str(reactions_json).context("reactions must be a JSON object")?;

        let mut provided = [false; 4];
        for (key, value) in raw_map {
            let player_id: u8 = key.parse().context("reaction keys must be player ids 0..=3")?;
            ensure!(player_id < 4, "player_id must be in 0..=3, got {player_id}");
            provided[player_id as usize] = true;

            let event: Event = if value.is_null() {
                Event::None
            } else if let Some(s) = value.as_str() {
                serde_json::from_str(s).with_context(|| format!("invalid mjai action: {s}"))?
            } else {
                serde_json::from_value(value).context("invalid mjai action object")?
            };
            self.pending[player_id as usize] = EventExt::no_meta(event);
        }

        let mut missing = None;
        {
            let board = self.board.as_ref().context("no active board state")?;
            for (i, state) in board.player_states().iter().enumerate() {
                if provided[i] {
                    continue;
                }
                let cans = state.last_cans();
                if cans.can_act() && !cans.can_pass() {
                    missing = Some(format!(
                        "missing reaction for player {i} which must act: {cans:?}",
                    ));
                    break;
                }
            }
        }
        if let Some(msg) = missing {
            bail!("{msg}");
        }
        for (i, was_provided) in provided.iter().enumerate() {
            if !was_provided {
                self.pending[i] = EventExt::no_meta(Event::None);
            }
        }

        let v = self.advance()?;
        Ok(serde_json::to_string(&v)?)
    }

    pub fn snapshot_json(&self, reveal_hidden: bool, viewer: u8) -> Result<String> {
        ensure!(viewer < 4, "viewer must be in 0..=3, got {viewer}");
        let board = self.board.as_ref().context("no active board state")?;
        let states = board.player_states();

        let mut snap = states[viewer as usize].public_snapshot();
        snap["scores"] = json!(self.scores);
        snap["kyoku"] = json!(self.kyoku);
        snap["honba"] = json!(self.honba);
        snap["kyotaku"] = json!(self.kyotaku);
        snap["ended"] = json!(self.ended || self.paused_ended);
        snap["tsumo_actor"] = json!(board.tsumo_actor());
        snap["tiles_left"] = json!(board.tiles_left());
        snap["self_tsumo"] = json!(
            states[viewer as usize]
                .last_self_tsumo()
                .map(|tile| tile.to_string())
        );

        if let Some(players) = snap.get_mut("players").and_then(Value::as_array_mut) {
            for (i, player) in players.iter_mut().enumerate() {
                let count: u8 = states[i].tehai().iter().sum();
                player["tehai_count"] = json!(count);
                player["has_tsumo"] = json!(count % 3 == 2);
            }
        }

        if reveal_hidden {
            let raw = board.board();
            let players: Vec<Value> = (0..4)
                .map(|i| {
                    json!({
                        "player_id": i,
                        "tehai": states[i].tehai().to_vec(),
                        "akas": states[i].akas_in_hand().to_vec(),
                        "shanten": states[i].shanten(),
                        "waits": states[i]
                            .waits()
                            .iter()
                            .enumerate()
                            .filter(|&(_, &w)| w)
                            .map(|(t, _)| t)
                            .collect::<Vec<usize>>(),
                        "at_furiten": states[i].at_furiten(),
                    })
                })
                .collect();
            let to_strings = |tiles: &[Tile]| {
                tiles
                    .iter()
                    .map(std::string::ToString::to_string)
                    .collect::<Vec<_>>()
            };
            snap["hidden"] = json!({
                "players": players,
                "yama": to_strings(&raw.yama.iter().rev().copied().collect::<Vec<_>>()),
                "rinshan": to_strings(&raw.rinshan.iter().rev().copied().collect::<Vec<_>>()),
                "dora_indicators_remaining": to_strings(&raw.dora_indicators),
                "ura_indicators": to_strings(&raw.ura_indicators),
                "haipai": raw.haipai.iter().map(|hand| to_strings(hand)).collect::<Vec<_>>(),
            });
        }

        Ok(serde_json::to_string(&snap)?)
    }

    pub fn action_to_mjai_json(
        &self,
        player_id: u8,
        action: usize,
        kan_tile: Option<&str>,
    ) -> Result<String> {
        let state = self.state_of(player_id)?;
        let kan_tile = match kan_tile {
            Some(s) => Some(
                s.parse::<Tile>()
                    .map_err(|_| anyhow::anyhow!("invalid tile: {s}"))?,
            ),
            None => None,
        };
        let event = action_to_event(player_id, state, action, kan_tile)?;
        Ok(serde_json::to_string(&event)?)
    }

    pub fn export_mjai_log_json(&self) -> Result<String> {
        let mut log = self.game_log.clone();
        if let Some(board) = self.board.as_ref() {
            log.extend(board.log().iter().cloned());
        }
        Ok(serde_json::to_string(&log)?)
    }
}
