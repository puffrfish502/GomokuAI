import random
import tkinter as tk
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.board import BLACK, WHITE, Board
from src.gui import DIFFICULTIES, DIFFICULTY_PRESETS, GomokuApp, choose_move


def direct_win_position():
    board = Board()
    black = [(7, 3), (7, 4), (7, 5), (7, 6)]
    white = [(0, 0), (0, 2), (0, 4), (0, 6)]
    for black_move, white_move in zip(black, white):
        board.place(*black_move)
        board.place(*white_move)
    return board


class TestDifficultyPresets(unittest.TestCase):
    def test_three_difficulties_and_search_parameters(self):
        self.assertEqual(DIFFICULTIES, ("新手", "普通", "困难"))
        self.assertEqual(DIFFICULTY_PRESETS["普通"], (2, 1.0, 3, 2, 2500))
        self.assertEqual(DIFFICULTY_PRESETS["困难"], (5, 3.0, 6, 3, 15000))

    def test_normal_and_hard_take_direct_win(self):
        for difficulty in ("普通", "困难"):
            with self.subTest(difficulty=difficulty):
                board = direct_win_position()
                move, detail = choose_move(board, difficulty)
                board.place(*move)
                self.assertEqual(board.winner, BLACK)
                self.assertTrue(detail.startswith(difficulty))

    def test_newbie_is_reproducible_with_seed(self):
        board = Board(size=5)
        board.place(2, 2)
        first, first_detail = choose_move(board, "新手", random.Random(7))
        second, second_detail = choose_move(board, "新手", random.Random(7))
        self.assertEqual(first, second)
        self.assertEqual(first_detail, second_detail)
        self.assertEqual(board.moves, [(2, 2)])

    def test_unknown_difficulty_is_rejected(self):
        with self.assertRaises(ValueError):
            choose_move(Board(), "自定义")

    def test_new_game_applies_forbidden_and_white_color_settings(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"无法创建 Tk 窗口：{exc}")
        app = GomokuApp(root)
        try:
            self.assertFalse(app.board.forbidden)
            self.assertEqual(app.human_color, BLACK)
            app.forbidden.set(True)
            app.color_choice.set("执白后手")
            with patch.object(app, "start_worker") as start:
                app.new_game()
            self.assertTrue(app.board.forbidden)
            self.assertEqual(app.human_color, WHITE)
            self.assertEqual(app.ai_color, BLACK)
            self.assertEqual(app.board.current_player, BLACK)
            start.assert_called_once_with("ai")
            self.assertIn("你执白", app.rule_summary.get())
        finally:
            app.close()

    def test_forbidden_click_shows_reason_without_mutating_board(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"无法创建 Tk 窗口：{exc}")
        app = GomokuApp(root)
        try:
            app.board = Board.from_moves([
                (7, 6), (0, 14), (7, 8), (2, 14),
                (6, 7), (4, 14), (8, 7), (6, 14),
            ], forbidden=True)
            before = app.board.moves[:]
            x, y = app._xy(7, 7)
            with patch.object(app, "start_worker") as start:
                app.on_canvas_click(SimpleNamespace(x=x, y=y))
            self.assertEqual(app.board.moves, before)
            self.assertIn("黑棋三三禁手", app.status.get())
            start.assert_not_called()
        finally:
            app.close()

    def test_white_undo_returns_to_white_turn_and_keeps_ai_opening(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"无法创建 Tk 窗口：{exc}")
        app = GomokuApp(root)
        try:
            app.human_color, app.ai_color = WHITE, BLACK
            app.board = Board.from_moves([(7, 7), (7, 6), (8, 8)])
            app.undo()
            self.assertEqual(app.board.moves, [(7, 7)])
            self.assertEqual(app.board.current_player, WHITE)
            self.assertIn("轮到你执白", app.status.get())
            app.undo()
            self.assertEqual(app.board.moves, [(7, 7)])
            self.assertIn("你尚未落子", app.status.get())
        finally:
            app.close()

    def test_white_win_and_undo_only_remove_last_human_move(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"无法创建 Tk 窗口：{exc}")
        app = GomokuApp(root)
        try:
            app.human_color, app.ai_color = WHITE, BLACK
            app.board = Board.from_moves([
                (0, 14), (7, 3), (2, 14), (7, 4), (4, 14),
                (7, 5), (6, 14), (7, 6), (8, 14), (7, 7),
            ])
            self.assertEqual(app.board.winner, WHITE)
            app.finish_game()
            self.assertIn("你获胜", app.status.get())
            app.undo()
            self.assertEqual(len(app.board.moves), 9)
            self.assertEqual(app.board.current_player, WHITE)
            self.assertEqual(app.board.winner, 0)
            self.assertIn("已撤销 1 手", app.status.get())
        finally:
            app.close()

    def test_worker_snapshot_preserves_forbidden_rule(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"无法创建 Tk 窗口：{exc}")
        app = GomokuApp(root)
        try:
            app.board = Board(forbidden=True)
            with patch("src.gui.threading.Thread") as thread:
                app.start_worker("ai")
            snapshot = thread.call_args.kwargs["args"][2]
            self.assertTrue(snapshot.forbidden)
        finally:
            app.close()

    def test_window_and_board_stay_fixed_when_result_arrives(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"无法创建 Tk 窗口：{exc}")
        root.geometry("+40+40")
        app = GomokuApp(root)
        try:
            root.update()
            app.board.place(7, 7)
            app.busy = True
            app.draw_board()
            before = (root.geometry(), root.winfo_rootx(), root.winfo_rooty(),
                      app.canvas.winfo_rootx(), app.canvas.winfo_rooty())
            detail = ("普通 · 完成深度 1/2 · VCF 3 手 · VCT 2 手/2500 节点 · "
                      "防守 VCF 2 手 · PVS/Killer · 静态 0 层 · 2714 节点 · "
                      "剪枝 14 次 · 1.000 秒 · 评分 -120")
            app.worker_done(app.token, "ai", ((6, 7), detail, ""))
            root.update()
            after = (root.geometry(), root.winfo_rootx(), root.winfo_rooty(),
                     app.canvas.winfo_rootx(), app.canvas.winfo_rooty())
            self.assertEqual(after, before)
            self.assertEqual(app.canvas.pack_info()["anchor"], "n")
        finally:
            app.close()

    def test_vct_budget_is_configurable_and_validated(self):
        board = direct_win_position()
        move, detail = choose_move(board, "普通", vct_budget=1)
        board.place(*move)
        self.assertEqual(board.winner, BLACK)
        self.assertIn("VCT 2 手/1 节点", detail)
        for invalid in (0, -1, 1.5, "2500", True):
            with self.subTest(vct_budget=invalid):
                with self.assertRaises(ValueError):
                    choose_move(Board(), "普通", vct_budget=invalid)


if __name__ == "__main__":
    unittest.main()
