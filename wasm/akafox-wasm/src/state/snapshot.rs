use super::PlayerState;
use serde_json::{Value, json};

impl PlayerState {
    /// Builds a snapshot of everything this seat is allowed to see, with players
    /// ordered by absolute seat id.
    ///
    /// Hidden information (other players' hands, the wall) is intentionally not
    /// included here; `InteractiveTable::snapshot` adds it only when the caller
    /// explicitly asks for it.
    pub(crate) fn public_snapshot(&self) -> Value {
        let me = self.player_id as usize;
        let rel = |abs: usize| (abs + 4 - me) % 4;
        let abs = |r: usize| (r + me) % 4;

        let mut abs_scores = [0_i32; 4];
        for (r, &score) in self.scores.iter().enumerate() {
            abs_scores[abs(r)] = score;
        }

        let players: Vec<Value> = (0..4)
            .map(|a| {
                let r = rel(a);
                let kawa: Vec<Value> = self.kawa[r]
                    .iter()
                    .map(|item| match item {
                        None => Value::Null,
                        Some(item) => json!({
                            "tile": item.sutehai.tile.to_string(),
                            "is_tedashi": item.sutehai.is_tedashi,
                            "is_riichi": item.sutehai.is_riichi,
                            "is_dora": item.sutehai.is_dora,
                            "called": item.chi_pon.as_ref().map(|cp| json!({
                                "consumed": cp.consumed.iter().map(std::string::ToString::to_string).collect::<Vec<_>>(),
                                "target": cp.target_tile.to_string(),
                            })),
                            "kan": item.kan.iter().map(std::string::ToString::to_string).collect::<Vec<_>>(),
                        }),
                    })
                    .collect();

                let fuuro: Vec<Value> = self.fuuro_overview[r]
                    .iter()
                    .map(|set| json!(set.iter().map(std::string::ToString::to_string).collect::<Vec<_>>()))
                    .collect();

                json!({
                    "player_id": a,
                    "kawa": kawa,
                    "fuuro": fuuro,
                    "ankan": self.ankan_overview[r].iter().map(std::string::ToString::to_string).collect::<Vec<_>>(),
                    "riichi_declared": self.riichi_declared[r],
                    "riichi_accepted": self.riichi_accepted[r],
                    "last_tedashi": self.last_tedashis[r].map(|s| s.tile.to_string()),
                    "riichi_sutehai": self.riichi_sutehais[r].map(|s| s.tile.to_string()),
                })
            })
            .collect();

        json!({
            "viewer": me,
            "kyoku": self.kyoku,
            "honba": self.honba,
            "kyotaku": self.kyotaku,
            "bakaze": self.bakaze.to_string(),
            "jikaze": self.jikaze.to_string(),
            "is_all_last": self.is_all_last,
            "oya": abs(self.oya as usize),
            "scores": abs_scores,
            "tiles_left": self.tiles_left,
            "dora_indicators": self.dora_indicators.iter().map(std::string::ToString::to_string).collect::<Vec<_>>(),
            "self_tehai": self.tehai.to_vec(),
            "self_akas": self.akas_in_hand.to_vec(),
            "self_shanten": self.shanten,
            "self_waits": self.waits.iter().enumerate().filter(|&(_, &w)| w).map(|(i, _)| i).collect::<Vec<usize>>(),
            "self_at_furiten": self.at_furiten,
            "self_can_riichi": self.can_w_riichi,
            "players": players,
        })
    }
}
