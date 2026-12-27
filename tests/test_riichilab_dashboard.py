"""Unit tests for the dual-bot RiichiLab unified dashboard (`scripts/riichilab_dashboard.py`)."""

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

    def test_leaderboard_shared_match_no_cross_contamination(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bots = dash.build_default_bots(
                lite_log_dir=root / "games",
                tree_log_dir=root / "games_tree",
                lite_env_file=root / "missing_lite.env",
                tree_env_file=root / "missing_tree.env",
            )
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
                        "bot_id": 99,
                        "bot_name": "MapleNet-v0.1.0-lite",
                        "rating": 1820,
                        "total_games": 52,
                        "rating_1w_delta": "+45",
                    },
                ]
            }
            cache._http_get_json = lambda url: (  # type: ignore[method-assign]
                fake_lb if "leaderboard" in url else {"data": {"rating": 1825, "current_rank": 17}}
            )

            payload = cache.refresh(force=True)
            self.assertEqual(payload["status"], "ok")
            self.assertIsNotNone(payload["bots"]["lite"])
            self.assertEqual(payload["bots"]["lite"]["bot_name"], "MapleNet-v0.1.0-lite")
            self.assertEqual(payload["bots"]["lite"]["rating"], 1825)
            self.assertEqual(payload["bots"]["lite"]["current_rank"], 17)
            self.assertIsNone(payload["bots"]["tree"])

    def test_http_endpoints_and_no_secret_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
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
                lite_log_dir=root / "games",
                tree_log_dir=root / "games_tree",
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
                for ep in ("/", "/api/health", "/api/state", "/api/bots", "/api/bots/lite", "/api/bots/tree"):
                    with urllib.request.urlopen(base + ep, timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        text = resp.read().decode("utf-8")
                        self.assertNotIn("eyJ", text)
                        self.assertNotIn("TOKEN", text)
                        self.assertNotIn("SECRET", text)

                with urllib.request.urlopen(base + "/api/state", timeout=5) as resp:
                    state = json.loads(resp.read().decode("utf-8"))
                names = [b["name"] for b in state["bots"]]
                self.assertEqual(names, ["MapleNet-v0.1.0-lite", "MapleNet-v0.1.0-tree"])
                self.assertEqual(state["bots"][0]["tag"], "INT8 ONNX · 8.9 MB")
                self.assertEqual(state["bots"][1]["tag"], "Pure Rule Tree · 20 KB")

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
