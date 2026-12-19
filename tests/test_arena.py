import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.arena import play_game, run_matches
from src.board import BLACK, Board

ROOT = Path(__file__).resolve().parent.parent


class TestPlayGame(unittest.TestCase):
    def test_scripted_strategies_play_until_win(self):
        black_moves = iter([(1, c) for c in range(5)])
        white_moves = iter([(0, c) for c in range(4)])
        board = play_game(lambda _: next(black_moves),
                          lambda _: next(white_moves), size=5)
        self.assertEqual(board.winner, BLACK)
        self.assertEqual(len(board.moves), 9)
        self.assertEqual(Board.from_moves(board.moves, size=5).grid, board.grid)


class TestMatches(unittest.TestCase):
    def test_alternates_colors_and_is_reproducible(self):
        first = run_matches(2, ai="random", opponent="random", seed=7)
        second = run_matches(2, ai="random", opponent="random", seed=7)
        self.assertEqual([r["ai_color"] for r in first["records"]],
                         ["black", "white"])
        self.assertEqual([r["moves"] for r in first["records"]],
                         [r["moves"] for r in second["records"]])
        self.assertEqual([r["outcome"] for r in first["records"]],
                         [r["outcome"] for r in second["records"]])
        self.assertEqual(first["ai_wins"] + first["ai_losses"] + first["draws"], 2)

    def test_random_opening_produces_distinct_replayable_games(self):
        result = run_matches(2, ai="random", opponent="random", seed=7, opening=2)
        records = result["records"]
        self.assertNotEqual(records[0]["moves"], records[1]["moves"])
        for record in records:
            self.assertTrue(Board.from_moves(record["moves"]).game_over)
        self.assertEqual(result["config"]["opening"], 2)

    def test_greedy_vs_random_completes_game(self):
        result = run_matches(1, ai="greedy", opponent="random", seed=11)
        record = result["records"][0]
        self.assertGreater(record["ai_moves"], 0)
        restored = Board.from_moves(record["moves"])
        self.assertTrue(restored.game_over)

    def test_invalid_game_count(self):
        with self.assertRaises(ValueError):
            run_matches(0)


class TestArenaCli(unittest.TestCase):
    def test_writes_replayable_json_record(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "match.json"
            env = dict(os.environ, PYTHONIOENCODING="utf-8")
            process = subprocess.run(
                [sys.executable, "-m", "src.arena", "--games", "1",
                 "--ai", "random", "--opponent", "random", "--seed", "5",
                 "--output", str(output)],
                capture_output=True, text=True, encoding="utf-8", env=env,
                cwd=ROOT, timeout=60,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["config"]["seed"], 5)
            record = result["records"][0]
            restored = Board.from_moves(record["moves"])
            self.assertTrue(restored.game_over)
            self.assertEqual(len(restored.moves), record["plies"])


if __name__ == "__main__":
    unittest.main()
