import os
import random
import subprocess
import sys
import unittest
from pathlib import Path

from src.board import BLACK, Board, format_move, parse_move

ROOT = Path(__file__).resolve().parent.parent


def run_cli(stdin, *args):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    return subprocess.run(
        [sys.executable, "-m", "src.cli", *args],
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=ROOT,
        timeout=60,
    )


class TestNotation(unittest.TestCase):
    def test_parse_valid(self):
        self.assertEqual(parse_move("H8"), (7, 7))
        self.assertEqual(parse_move("h8"), (7, 7))
        self.assertEqual(parse_move("a1"), (0, 0))
        self.assertEqual(parse_move("O15"), (14, 14))
        self.assertEqual(parse_move("  H8  "), (7, 7))

    def test_parse_invalid(self):
        for text in ["", "H", "Q99", "zzz", "H0", "H16", "8H", "H 8", "H-1"]:
            with self.assertRaises(ValueError):
                parse_move(text)

    def test_format_and_roundtrip(self):
        self.assertEqual(format_move(7, 7), "H8")
        for r, c in [(0, 0), (14, 14), (7, 7), (0, 14), (14, 0)]:
            self.assertEqual(parse_move(format_move(r, c)), (r, c))


class TestReplay(unittest.TestCase):
    def test_from_moves_reproduces_random_game(self):
        rng = random.Random(7)
        board = Board()
        while not board.game_over:
            empties = [(r, c) for r in range(board.size) for c in range(board.size)
                       if board.grid[r][c] == 0]
            board.place(*rng.choice(empties))
        restored = Board.from_moves(board.moves)
        self.assertEqual(restored.grid, board.grid)
        self.assertEqual(restored.moves, board.moves)
        self.assertEqual(restored.winner, board.winner)
        self.assertEqual(restored.current_player, board.current_player)
        self.assertTrue(board.game_over)


class TestInteraction(unittest.TestCase):
    def test_invalid_input_does_not_crash(self):
        p = run_cli("zzz\nQ99\nH8\nquit\n", "--seed", "1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("输入无效", p.stdout)
        self.assertNotIn("Traceback", p.stdout + p.stderr)

    def test_occupied_cell_message(self):
        p = run_cli("H8\nH8\nquit\n", "--seed", "1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("该位置已有棋子", p.stdout)

    def test_undo_removes_two_moves(self):
        p = run_cli("H8\nundo\nquit\n", "--seed", "1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("已撤销 2 手", p.stdout)
        self.assertIn("已下 0 手", p.stdout)

    def test_undo_without_moves(self):
        p = run_cli("undo\nquit\n", "--seed", "1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("还没有落子", p.stdout)

    def test_replay_command(self):
        p = run_cli("H8\nreplay\nquit\n", "--seed", "1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("复盘后的棋盘", p.stdout)
        self.assertIn("1. 黑 H8", p.stdout)

    def test_forbidden_move_is_rejected_and_replay_preserves_rules(self):
        p = run_cli("G8\nI8\nH7\nH9\nH8\nreplay\nquit\n",
                    "--forbidden", "--ai", "random", "--seed", "1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("黑棋三三禁手：H8", p.stdout)
        self.assertIn("复盘后的棋盘", p.stdout)
        self.assertNotIn("Traceback", p.stdout + p.stderr)

    def test_white_player_ai_opens_and_undo_preserves_first_black_move(self):
        p = run_cli("undo\nH7\nundo\nquit\n", "--forbidden",
                    "--human-color", "white", "--ai", "random", "--seed", "1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("你执白后手，AI 执黑先行", p.stdout)
        self.assertIn("AI（黑）落在", p.stdout)
        self.assertIn("你（白）落在 H7", p.stdout)
        self.assertIn("还没有可撤销的完整回合", p.stdout)
        self.assertIn("已撤销 2 手", p.stdout)
        self.assertIn("已下 1 手", p.stdout)
        self.assertNotIn("Traceback", p.stdout + p.stderr)

    def test_quit(self):
        p = run_cli("quit\n", "--seed", "1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("已退出", p.stdout)

    def test_demo_plays_full_game(self):
        p = run_cli("", "--demo", "--seed", "0")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(
            "黑棋获胜" in p.stdout or "白棋获胜" in p.stdout or "平局" in p.stdout,
            p.stdout[-500:],
        )
        self.assertIn("已下", p.stdout)
        self.assertNotIn("Traceback", p.stdout + p.stderr)

    def test_hint_suggests_without_placing(self):
        p = run_cli("hint\nH8\nquit\n", "--seed", "1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("建议落点 H8", p.stdout)
        self.assertIn("你（黑）落在 H8", p.stdout)
        self.assertIn("已下 2 手", p.stdout)

    def test_iterative_deepening_cli(self):
        p = run_cli("H8\nquit\n", "--ai", "alphabeta", "--depth", "3",
                    "--time-limit", "0.2")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("迭代加深完成深度", p.stdout)
        self.assertIn("AI（白）落在", p.stdout)
        self.assertNotIn("Traceback", p.stdout + p.stderr)

    def test_invalid_time_limit(self):
        p = run_cli("", "--time-limit", "0")
        self.assertEqual(p.returncode, 2)
        self.assertIn("--time-limit 必须大于 0", p.stderr)

    def test_configurable_vct_budget(self):
        p = run_cli("H8\nquit\n", "--ai", "alphabeta", "--depth", "1",
                    "--vct-budget", "1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("VCT 2 手/预算 1", p.stdout)
        self.assertIn("AI（白）落在", p.stdout)
        invalid = run_cli("", "--vct-budget", "0")
        self.assertEqual(invalid.returncode, 2)
        self.assertIn("--vct-budget 必须是正整数", invalid.stderr)

    def test_advanced_search_and_real_nn_options(self):
        p = run_cli("H8\nquit\n", "--ai", "alphabeta", "--depth", "2",
                    "--pvs", "--killers", "--qsearch-depth", "1",
                    "--nn-prior", "--nn-eval", "--nn-eval-calls", "2")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("PVS=1", p.stdout)
        self.assertIn("NN调用=1/", p.stdout)
        self.assertIn("AI（白）落在", p.stdout)

    def test_missing_nn_model_falls_back(self):
        p = run_cli("H8\nquit\n", "--ai", "alphabeta", "--depth", "1",
                    "--nn-prior", "--nn-model", "models/does_not_exist.npz")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("NN 加载失败，回退手工算法", p.stdout)
        self.assertIn("AI（白）落在", p.stdout)


if __name__ == "__main__":
    unittest.main()
