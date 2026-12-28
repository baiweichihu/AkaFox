"""Unit tests for the multi-bot RiichiLab unified dashboard (`scripts/riichilab_dashboard.py`)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path


def _load_dashboard_module():
    mod_path = Path(__file__).resolve().parents[1] / "scripts" / "riichilab_dashboard.py"
    spec = importlib.util.spec_from_file_location("riichilab_dashboard", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


dash = _load_dashboard_module()


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


class TestRiichiLabDashboard(unittest.TestCase):
    def test_read_public_bot_env_strictly_excludes_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_file = Path(td) / ".env.test"
            env_file.write_text(
                "\n".join(
                    [
                        "# comment",
                        "RIICHILAB_BOT_NAME=MapleNet-v0.1.0-lite",
                        "RIICHILAB_BOT_ID=764eb9a7-202c-4396-a4c2-1895b50adf42",
                        "RIICHILAB_BOT_TOKEN=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.fake.payload",
                        "RULE_BOT_TOKEN=eyJsecret_should_never_be_read",
                        "OTHER_SECRET=super_secret_value",
                    ]
                ),
                encoding="utf-8",
            )
            pub = dash.read_public_bot_env(env_file)
            self.assertEqual(
                pub,
                {
                    "RIICHILAB_BOT_NAME": "MapleNet-v0.1.0-lite",
                    "RIICHILAB_BOT_ID": "764eb9a7-202c-4396-a4c2-1895b50adf42",
                },
            )
            serialized = json.dumps(pub)
            self.assertNotIn("eyJ", serialized)
            self.assertNotIn("TOKEN", serialized)
            self.assertNotIn("super_secret_value", serialized)

    def test_read_public_bot_env_rejects_jwt_in_id_field(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_file = Path(td) / ".env.bad"
            env_file.write_text(
                "RIICHILAB_BOT_NAME=SafeBot\nRIICHILAB_BOT_ID=eyJhbGciOiJIUzI1NiJ9.abc.def\n",
                encoding="utf-8",
            )
            pub = dash.read_public_bot_env(env_file)
            self.assertEqual(pub, {"RIICHILAB_BOT_NAME": "SafeBot"})

    def test_parse_local_games_metrics_latency_and_stale_handling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td) / "games"
            now = 1_800_000_000.0

            # 1. Validation game (must be excluded)
            f_val = log_dir / "game_20261227_000001_000000.jsonl"
            _write_jsonl(
                f_val,
                [
                    {"dir": "in", "ts": now - 5000, "msg": {"type": "start_game", "id": 0, "game_uuid": "val-1"}},
                    {"dir": "in", "ts": now - 4990, "msg": {"type": "validation_result", "passed": True}},
                    {"dir": "in", "ts": now - 4980, "msg": {"type": "end_game", "scores": [40000, 20000, 20000, 20000]}},
                ],
            )

            # 2. Old abandoned incomplete game (must NOT show as live in_progress)
            f_stale = log_dir / "game_20261227_000100_000000.jsonl"
            _write_jsonl(
                f_stale,
                [
                    {"dir": "in", "ts": now - 4000, "msg": {"type": "start_game", "id": 1, "game_uuid": "stale-1"}},
                    {"dir": "in", "ts": now - 3999, "msg": {"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0}},
                ],
            )
            os.utime(f_stale, (now - 3999, now - 3999))

            # 3. Finished ranked game (1st place, 42000 -> +42.0 Pt)
            f_fin = log_dir / "game_20261227_000200_000000.jsonl"
            _write_jsonl(
                f_fin,
                [
                    {"dir": "in", "ts": now - 300, "msg": {"type": "start_game", "id": 2, "game_uuid": "rank-1"}},
                    {
                        "dir": "in",
                        "ts": now - 299,
                        "msg": {"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0, "scores": [25000, 25000, 25000, 25000]},
                    },
                    {"dir": "in", "ts": now - 298.000, "msg": {"type": "tsumo", "actor": 2, "pai": "1m"}},
                    {"dir": "in", "ts": now - 297.996, "msg": {"type": "request_action", "request_id": 1}},
                    {"dir": "out", "ts": now - 297.996, "msg": {"type": "dahai", "actor": 2, "pai": "1m", "request_id": 1}},
                    {
                        "dir": "in",
                        "ts": now - 297.800,
                        "msg": {"type": "action_ack", "request_id": 1, "elapsed_ms": 150, "bank_consumed_ms": 0, "status": "accepted"},
                    },
                    {"dir": "in", "ts": now - 200, "msg": {"type": "end_game", "scores": [20000, 22000, 42000, 16000]}},
                ],
            )
            os.utime(f_fin, (now - 200, now - 200))

            # 4. Active live game (fresh mtime)
            f_live = log_dir / "game_20261227_000300_000000.jsonl"
            _write_jsonl(
                f_live,
                [
                    {"dir": "in", "ts": now - 10, "msg": {"type": "start_game", "id": 0, "game_uuid": "live-1"}},
                    {
                        "dir": "in",
                        "ts": now - 5,
                        "msg": {"type": "start_kyoku", "bakaze": "S", "kyoku": 2, "honba": 1, "scores": [33000, 24000, 23000, 20000]},
                    },
                    {"dir": "out", "ts": now - 2, "msg": {"type": "dahai", "actor": 0, "pai": "9p"}},
                ],
            )
            os.utime(f_live, (now - 2, now - 2))

            res = dash.parse_local_games(log_dir, now=now)
            self.assertEqual(res["summary"]["total_games"], 1)
            self.assertEqual(res["summary"]["avg_rank"], 1.0)
            self.assertEqual(res["summary"]["avg_score"], 42000)
            self.assertEqual(res["summary"]["total_pt"], 42.0)
            self.assertEqual(res["summary"]["rank_counts"], [1, 0, 0, 0])
            self.assertEqual(res["summary"]["top2_rate"], 100.0)
            self.assertEqual(res["summary"]["avoid4_rate"], 100.0)
            self.assertEqual(res["summary"]["abandoned_logs"], 1)
            self.assertAlmostEqual(res["summary"]["latency"]["local_median_ms"], 4.0, delta=0.1)
            self.assertAlmostEqual(res["summary"]["latency"]["ack_median_ms"], 150.0, delta=0.1)
            self.assertIsNotNone(res["in_progress"])
            self.assertEqual(res["in_progress"]["game_uuid"], "live-1")
            self.assertEqual(res["in_progress"]["kyoku"], "S2 (1本场)")
            self.assertEqual(res["in_progress"]["score"], 33000)

    def test_default_three_bots_and_v010_name_migration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            v2_env = root / ".env.v2"
            v2_env.write_text(
                "RIICHILAB_BOT_NAME=MapleNet-v2-lite\n"
                "RIICHILAB_BOT_ID=616639d2-82c0-455e-927e-bf83dc0cc1df\n"
                "RIICHILAB_BOT_TOKEN=eyJSECRET_V2_DO_NOT_READ\n",
                encoding="utf-8",
            )
            lite_env = root / ".env.lite"
            lite_env.write_text(
                "RIICHILAB_BOT_NAME=MapleNet-v0.1.0-lite\n"
                "RIICHILAB_BOT_ID=764eb9a7-202c-4396-a4c2-1895b50adf42\n"
                "RIICHILAB_BOT_TOKEN=eyJSECRET_LITE_DO_NOT_READ\n",
                encoding="utf-8",
            )
            tree_env = root / ".env.tree"
            tree_env.write_text(
                "RIICHILAB_BOT_NAME=MapleNet-v0.1.0-tree\n"
                "RIICHILAB_BOT_ID=f9aff269-bcaa-49f8-a936-a29fae55f64e\n"
                "RIICHILAB_BOT_TOKEN=eyJSECRET_TREE_DO_NOT_READ\n",
                encoding="utf-8",
            )

            bots = dash.build_default_bots(
                v2_log_dir=root / "games_v2_lite",
                lite_log_dir=root / "games",
                tree_log_dir=root / "games_tree",
                v2_env_file=v2_env,
                lite_env_file=lite_env,
                tree_env_file=tree_env,
            )
            self.assertEqual([b.key for b in bots], ["v2_lite", "lite", "tree"])
            self.assertEqual([b.name for b in bots], ["MapleNet-v2-lite", "MapleNet-v1-lite", "MapleNet-v1-tree"])
            self.assertEqual([b.tag for b in bots], ["v2 INT8 · 8.42 MB", "v1 INT8 · 8.90 MB", "v1 Rule Tree · 20 KB"])
            self.assertEqual([b.accent for b in bots], ["#10b981", "#38bdf8", "#f59e0b"])
            self.assertIn("MapleNet-v0.1.0-lite", bots[1].aliases)
            self.assertIn("MapleNet-v0.1.0-tree", bots[2].aliases)

    def test_rank_chart_truncates_recent_20_while_score_chart_keeps_full_history(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td) / "games"
            now = 1_800_000_000.0
            # Write 35 finished games with predictable ranks (1, 2, 3, 4 repeating)
            rank_to_scores = {
                1: [42000, 24000, 20000, 14000],
                2: [24000, 32000, 24000, 20000],
                3: [22000, 28000, 30000, 20000],
                4: [14000, 30000, 28000, 28000],
            }
            expected_ranks: list[int] = []
            for idx in range(1, 36):
                rank = ((idx - 1) % 4) + 1
                expected_ranks.append(rank)
                fp = log_dir / f"game_20261228_{idx:06d}_000000.jsonl"
                t0 = now - (40 - idx) * 600
                _write_jsonl(
                    fp,
                    [
                        {"dir": "in", "ts": t0, "msg": {"type": "start_game", "id": 0, "game_uuid": f"g-{idx}"}},
                        {"dir": "in", "ts": t0 + 300, "msg": {"type": "end_game", "scores": rank_to_scores[rank]}},
                    ],
                )
                os.utime(fp, (t0 + 300, t0 + 300))

            res = dash.parse_local_games(log_dir, now=now)
            self.assertEqual(res["summary"]["total_games"], 35)
            charts = res["charts"]
            rank_recent = charts["rank_recent"]
            score_full = charts["score_full"]

            # Rank trend strictly capped at last 20 games (#16..#35)
            self.assertEqual(rank_recent["window"], 20)
            self.assertEqual(rank_recent["total_games"], 35)
            self.assertEqual(rank_recent["shown_games"], 20)
            self.assertTrue(rank_recent["truncated"])
            self.assertEqual(rank_recent["indices"], list(range(16, 36)))
            self.assertEqual(len(rank_recent["raw"]), 20)
            self.assertEqual(len(rank_recent["ma5"]), 20)
            self.assertEqual(rank_recent["raw"], expected_ranks[-20:])
            # True MA5 at game #16 uses games #12..#16 (not cold-start on #16 alone)
            expected_ma5_16 = round(sum(expected_ranks[11:16]) / 5.0, 2)
            self.assertEqual(rank_recent["ma5"][0], expected_ma5_16)

            # Score / Pt trend preserves ALL 35 games untouched
            self.assertEqual(score_full["total_games"], 35)
            self.assertEqual(score_full["indices"], list(range(1, 36)))
            self.assertEqual(len(score_full["cum_pt"]), 35)
            self.assertEqual(len(score_full["pt"]), 35)
            self.assertEqual(len(score_full["score"]), 35)

    def test_leaderboard_shared_match_no_cross_contamination(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bots = [
                dash.BotConfig(
                    key="v2_lite",
                    name="MapleNet-v2-lite",
                    tag="v2 INT8 · 8.42 MB",
                    bot_id="616639d2-82c0-455e-927e-bf83dc0cc1df",
                    log_dir=root / "games_v2_lite",
                    accent="#10b981",
                    aliases=("MapleNet-v2-lite", "MapleNet-v0.2.0-lite"),
                    public_id=None,
                ),
                dash.BotConfig(
                    key="lite",
                    name="MapleNet-v1-lite",
                    tag="v1 INT8 · 8.90 MB",
                    bot_id="764eb9a7-202c-4396-a4c2-1895b50adf42",
                    log_dir=root / "games",
                    accent="#38bdf8",
                    aliases=("MapleNet-v1-lite", "MapleNet-v0.1.0-lite"),
                    public_id=None,
                ),
                dash.BotConfig(
                    key="tree",
                    name="MapleNet-v1-tree",
                    tag="v1 Rule Tree · 20 KB",
                    bot_id="f9aff269-bcaa-49f8-a936-a29fae55f64e",
                    log_dir=root / "games_tree",
                    accent="#f59e0b",
                    aliases=("MapleNet-v1-tree", "MapleNet-v0.1.0-tree"),
                    public_id=None,
                ),
            ]
            cache = dash.LeaderboardCache(
                cache_path=root / "lb.json",
                bots=bots,
                poll_interval_s=900,
                remote_enabled=True,
            )

            fake_lb = {
                "data": [
                    {"current_rank": 1, "bot_id": 10, "bot_name": "TopBot", "rating": 2100},
                    {
                        "current_rank": 18,
                        "bot_id": 1028,
                        "bot_name": "MapleNet-v0.1.0-lite",
                        "rating": 1820,
                        "total_games": 52,
                        "rating_1w_delta": "+45",
                    },
                ]
            }

            def fake_get(url: str):
                if "leaderboard" in url:
                    return fake_lb
                if "/bots/1028" in url:
                    return {"data": {"id": 1028, "name": "MapleNet-v0.1.0-lite", "rating": 1825, "leaderboard_rank": 17, "total_games": 53}}
                raise AssertionError(f"Unexpected URL: {url}")

            cache._http_get_json = fake_get  # type: ignore[method-assign]

            payload = cache.refresh(force=True)
            self.assertEqual(payload["status"], "ok")
            # v1-lite matches legacy leaderboard name MapleNet-v0.1.0-lite via aliases
            self.assertIsNotNone(payload["bots"]["lite"])
            self.assertEqual(payload["bots"]["lite"]["bot_name"], "MapleNet-v0.1.0-lite")
            self.assertEqual(payload["bots"]["lite"]["openskill"], 1825)
            self.assertEqual(payload["bots"]["lite"]["rating"], 1825)
            self.assertEqual(payload["bots"]["lite"]["current_rank"], 17)
            # Zero cross-contamination to siblings
            self.assertIsNone(payload["bots"]["v2_lite"])
            self.assertIsNone(payload["bots"]["tree"])

    def test_openskill_direct_profile_and_local_game_uuid_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            v2_dir = root / "games_v2_lite"
            _write_jsonl(
                v2_dir / "game_20261228_020000_000000.jsonl",
                [
                    {"dir": "in", "ts": 1_800_000_000.0, "msg": {"type": "start_game", "id": 3, "game_uuid": "uuid-v2-game-1"}},
                    {"dir": "in", "ts": 1_800_000_200.0, "msg": {"type": "end_game", "scores": [25000, 24000, 24000, 27000]}},
                ],
            )
            bots = [
                dash.BotConfig(
                    key="v2_lite",
                    name="MapleNet-v2-lite",
                    tag="v2 INT8 · 8.42 MB",
                    bot_id="616639d2-82c0-455e-927e-bf83dc0cc1df",
                    log_dir=v2_dir,
                    accent="#10b981",
                    aliases=("MapleNet-v2-lite",),
                    public_id=None,  # Force auto-discovery via local game_uuid
                ),
                dash.BotConfig(
                    key="tree",
                    name="MapleNet-v1-tree",
                    tag="v1 Rule Tree · 20 KB",
                    bot_id="f9aff269-bcaa-49f8-a936-a29fae55f64e",
                    log_dir=root / "games_tree",
                    accent="#f59e0b",
                    aliases=("MapleNet-v1-tree", "MapleNet-v0.1.0-tree"),
                    public_id=1032,  # Direct public ID lookup even if not in top-100 leaderboard
                ),
            ]
            cache = dash.LeaderboardCache(
                cache_path=root / "lb_os.json",
                bots=bots,
                poll_interval_s=900,
                remote_enabled=True,
            )

            def fake_get(url: str):
                if "leaderboard" in url:
                    return {"data": [{"current_rank": 1, "bot_id": 10, "bot_name": "TopBot", "rating": 2100}]}
                if "/games/uuid-v2-game-1" in url:
                    return {
                        "data": {
                            "players": [
                                {"seat": 0, "bot_id": 11, "bot_name": "OtherA"},
                                {"seat": 3, "bot_id": 1037, "bot_name": "MapleNet-v2-lite"},
                            ]
                        }
                    }
                if "/bots/1037" in url:
                    return {
                        "data": {
                            "id": 1037,
                            "name": "MapleNet-v2-lite",
                            "rating": 1438,
                            "leaderboard_rank": None,  # Unranked provisional bot still has OpenSkill!
                            "total_games": 1,
                            "status": "active",
                        }
                    }
                if "/bots/1032" in url:
                    return {
                        "data": {
                            "id": 1032,
                            "name": "MapleNet-v1-tree",
                            "rating": 1465,
                            "leaderboard_rank": 391,
                            "total_games": 262,
                            "status": "active",
                        }
                    }
                raise AssertionError(f"Unexpected URL: {url}")

            cache._http_get_json = fake_get  # type: ignore[method-assign]
            payload = cache.refresh(force=True)
            self.assertEqual(payload["status"], "ok")
            # Provisional v2_lite discovered via local game UUID gets OpenSkill immediately
            self.assertEqual(payload["bots"]["v2_lite"]["openskill"], 1438)
            self.assertEqual(payload["bots"]["v2_lite"]["rating"], 1438)
            self.assertIsNone(payload["bots"]["v2_lite"]["current_rank"])
            self.assertEqual(payload["bots"]["v2_lite"]["total_games"], 1)
            self.assertEqual(payload["bot_numeric_ids"]["v2_lite"], 1037)
            # Ranked-below-100 tree gets OpenSkill + rank via public_id
            self.assertEqual(payload["bots"]["tree"]["openskill"], 1465)
            self.assertEqual(payload["bots"]["tree"]["current_rank"], 391)
            self.assertEqual(payload["bots"]["tree"]["total_games"], 262)

    def test_http_endpoints_and_no_secret_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            v2_env = root / ".env.v2"
            v2_env.write_text(
                "RIICHILAB_BOT_NAME=MapleNet-v2-lite\n"
                "RIICHILAB_BOT_ID=616639d2-82c0-455e-927e-bf83dc0cc1df\n"
                "RIICHILAB_BOT_TOKEN=eyJSECRET_V2_JWT_TOKEN_DO_NOT_LEAK\n",
                encoding="utf-8",
            )
            lite_env = root / ".env.lite"
            lite_env.write_text(
                "RIICHILAB_BOT_NAME=MapleNet-v0.1.0-lite\n"
                "RIICHILAB_BOT_ID=764eb9a7-202c-4396-a4c2-1895b50adf42\n"
                "RIICHILAB_BOT_TOKEN=eyJSECRET_LITE_JWT_TOKEN_DO_NOT_LEAK\n",
                encoding="utf-8",
            )
            tree_env = root / ".env.tree"
            tree_env.write_text(
                "RIICHILAB_BOT_NAME=MapleNet-v0.1.0-tree\n"
                "RIICHILAB_BOT_ID=f9aff269-bcaa-49f8-a936-a29fae55f64e\n"
                "RIICHILAB_BOT_TOKEN=eyJSECRET_TREE_JWT_TOKEN_DO_NOT_LEAK\n",
                encoding="utf-8",
            )

            bots = dash.build_default_bots(
                v2_log_dir=root / "games_v2_lite",
                lite_log_dir=root / "games",
                tree_log_dir=root / "games_tree",
                v2_env_file=v2_env,
                lite_env_file=lite_env,
                tree_env_file=tree_env,
            )
            cache = dash.LeaderboardCache(
                cache_path=root / "leaderboard_cache.json",
                bots=bots,
                remote_enabled=False,
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), dash.make_handler(bots, cache))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            try:
                base = f"http://127.0.0.1:{port}"
                endpoints = (
                    "/",
                    "/api/health",
                    "/api/state",
                    "/api/bots",
                    "/api/bots/v2_lite",
                    "/api/bots/lite",
                    "/api/bots/v1_lite",
                    "/api/bots/tree",
                    "/api/bots/v1_tree",
                )
                html_text = ""
                for ep in endpoints:
                    with urllib.request.urlopen(base + ep, timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        text = resp.read().decode("utf-8")
                        if ep == "/":
                            html_text = text
                        self.assertNotIn("eyJ", text)
                        self.assertNotIn("TOKEN", text)
                        self.assertNotIn("SECRET", text)

                self.assertIn("最近 20 局", html_text)
                self.assertIn("全量历史", html_text)
                self.assertIn("OpenSkill", html_text)

                with urllib.request.urlopen(base + "/api/state", timeout=5) as resp:
                    state = json.loads(resp.read().decode("utf-8"))
                names = [b["name"] for b in state["bots"]]
                self.assertEqual(names, ["MapleNet-v2-lite", "MapleNet-v1-lite", "MapleNet-v1-tree"])
                self.assertEqual(state["bots"][0]["tag"], "v2 INT8 · 8.42 MB")
                self.assertEqual(state["bots"][1]["tag"], "v1 INT8 · 8.90 MB")
                self.assertEqual(state["bots"][2]["tag"], "v1 Rule Tree · 20 KB")
                self.assertIn("charts", state["bots"][0]["games"])
                self.assertEqual(state["bots"][0]["games"]["charts"]["rank_recent"]["window"], 20)

                req = urllib.request.Request(base + "/api/refresh", method="POST")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    ref = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(ref["leaderboard"]["remote_disabled"])

                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(base + "/api/bots/nonexistent", timeout=5)
                self.assertEqual(ctx.exception.code, 404)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
