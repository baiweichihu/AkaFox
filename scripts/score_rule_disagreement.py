#!/usr/bin/env python3
"""Score/re-tag existing MapleNet v2 shards with a RuleTreeEngine ruleset JSON.

Writes `rule_disagree.npy` (uint8, 1 where `rule_tree_action != expert_action`)
into each shard directory and updates `meta.json`, allowing MapleNet v2 to
immediately adopt any upgraded rule tree (e.g. `rule_tree_r2.json` -> `r3`)
without re-extracting `obs.npy`.

Usage:
  PYTHONPATH=src python scripts/score_rule_disagreement.py \
      --data-dir data/riichilab_v2_shards \
      --rule-tree runs/rule_distill/rule_tree_r2.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from akafox.dataset import discover_shards
from akafox.rule_tree import RuleTreeEngine


def main() -> None:
    ap = argparse.ArgumentParser(description="Tag shard decisions with RuleTreeEngine disagreement flags")
    ap.add_argument("--data-dir", required=True, help="Shards root containing train/ and val/")
    ap.add_argument("--rule-tree", required=True, help="Path to RuleTreeEngine JSON (e.g. runs/rule_distill/rule_tree_r2.json)")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    args = ap.parse_args()

    engine = RuleTreeEngine.from_json(args.rule_tree)
    t0 = time.perf_counter()

    for split in args.splits:
        shards = discover_shards(args.data_dir, split)
        tot = 0
        tot_dis = 0
        tot_disc = 0
        tot_disc_dis = 0
        tot_non = 0
        tot_non_dis = 0
        for sdir in shards:
            obs = np.load(sdir / "obs.npy", mmap_mode="r")
            masks = np.load(sdir / "masks.npy", mmap_mode="r")
            actions = np.load(sdir / "actions.npy", mmap_mode="r")
            n = int(actions.shape[0])
            dis = np.zeros(n, dtype=np.uint8)
            for i in range(n):
                pred = engine._decide_one(np.asarray(obs[i], dtype=np.float32), np.asarray(masks[i], dtype=bool))
                if pred != int(actions[i]):
                    dis[i] = 1
            np.save(sdir / "rule_disagree.npy", dis)

            meta_path = sdir / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["has_rule_disagree"] = True
            meta["rule_tree_source"] = str(args.rule_tree)
            meta["rule_disagree_rate"] = round(float(dis.mean()), 4)
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

            is_disc = actions < 37
            tot += n
            tot_dis += int(dis.sum())
            tot_disc += int(is_disc.sum())
            tot_disc_dis += int(dis[is_disc].sum())
            tot_non += int((~is_disc).sum())
            tot_non_dis += int(dis[~is_disc].sum())

        if tot > 0:
            print(
                f"[{split}] shards={len(shards)} n={tot:,} "
                f"disagree={tot_dis/tot:.2%} "
                f"(disc={tot_disc_dis/max(tot_disc,1):.2%}, non_disc={tot_non_dis/max(tot_non,1):.2%}) "
                f"elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
