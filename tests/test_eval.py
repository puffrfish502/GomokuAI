import random
import unittest

from src.board import BLACK, WHITE, Board
from src.evaluate import SCORES, evaluate, evaluate_fresh, extract_lines, score_line
from src.evaluators import HandEval, MixedEval, NNEval


def L(text, player=BLACK):
    return score_line([int(ch) for ch in text], player)


class TestLinePatterns(unittest.TestCase):
    def test_threat_scores_are_strictly_ordered(self):
        self.assertGreater(SCORES["open_four"], SCORES["four"])
        self.assertGreaterEqual(SCORES["four"], 5 * SCORES["open_three"])
        self.assertGreaterEqual(SCORES["open_three"], 10 * SCORES["three"])

    def test_five(self):
        self.assertEqual(L("11111"), SCORES["five"])
        self.assertEqual(L("0111110"), SCORES["five"])
        self.assertEqual(L("111111"), SCORES["five"])  # 长连也算胜

    def test_open_four(self):
        self.assertEqual(L("011110"), SCORES["open_four"])
        self.assertEqual(L("00111100"), SCORES["open_four"])

    def test_blocked_four(self):
        self.assertEqual(L("011112"), SCORES["four"])
        self.assertEqual(L("211110"), SCORES["four"])
        self.assertEqual(L("11110"), SCORES["four"])   # 左端是棋盘边缘
        self.assertEqual(L("01111"), SCORES["four"])   # 右端是棋盘边缘

    def test_broken_four_counts_as_blocked_four(self):
        self.assertEqual(L("11011"), SCORES["four"])
        self.assertEqual(L("10111"), SCORES["four"])
        self.assertEqual(L("11101"), SCORES["four"])
        self.assertEqual(L("0110110"), SCORES["four"])

    def test_dead_four_scores_zero(self):
        self.assertEqual(L("211112"), 0)

    def test_two_independent_fours_in_one_line(self):
        # 两个互不相干的断点四，不应被误判成活四
        self.assertEqual(L("110110011011"), 2 * SCORES["four"])

    def test_solid_open_four_inside_longer_line(self):
        # 其中 3–6 位恰为实心四连且两端皆空，本身就是一个活四
        self.assertEqual(L("1101111011"), SCORES["open_four"])

    def test_open_four_plus_blocked_four(self):
        self.assertEqual(L("0111102011112"), SCORES["open_four"] + SCORES["four"])

    def test_open_three(self):
        self.assertEqual(L("01110"), SCORES["open_three"])
        self.assertEqual(L("0011100"), SCORES["open_three"])

    def test_blocked_three(self):
        self.assertEqual(L("21110"), SCORES["three"])
        self.assertEqual(L("01112"), SCORES["three"])
        self.assertEqual(L("1110"), SCORES["three"])   # 左端是边缘
        self.assertEqual(L("0111"), SCORES["three"])   # 右端是边缘

    def test_open_two_and_blocked_two(self):
        self.assertEqual(L("0110"), SCORES["open_two"])
        self.assertEqual(L("2110"), SCORES["two"])
        self.assertEqual(L("0112"), SCORES["two"])

    def test_empty_and_mixed(self):
        self.assertEqual(L("00000"), 0)
        self.assertEqual(L("01210"), 0)
        self.assertEqual(L("1"), 0)

    def test_two_open_threes_in_one_line(self):
        self.assertEqual(L("0111001110"), 2 * SCORES["open_three"])

    def test_white_perspective(self):
        self.assertEqual(L("022220", WHITE), SCORES["open_four"])
        self.assertEqual(L("022221", WHITE), SCORES["four"])


class TestExtractLines(unittest.TestCase):
    def test_line_count_on_standard_board(self):
        lines = extract_lines(Board().grid)
        # 15 行 + 15 列 + 两个斜向各 21 条（长度 ≥ 5）
        self.assertEqual(len(lines), 72)
        self.assertTrue(all(len(line) >= 5 for line in lines))


class TestEvaluateBoard(unittest.TestCase):
    def setUp(self):
        self.board = Board()

    def put(self, player, cells):
        for r, c in cells:
            self.board.grid[r][c] = player

    def test_empty_board_is_zero(self):
        self.assertEqual(evaluate(self.board, BLACK), 0)

    def test_single_open_three(self):
        self.put(BLACK, [(7, 5), (7, 6), (7, 7)])
        self.assertEqual(evaluate(self.board, BLACK), SCORES["open_three"])
        self.assertEqual(evaluate(self.board, WHITE), -SCORES["open_three"])

    def test_open_four(self):
        self.put(BLACK, [(7, 4), (7, 5), (7, 6), (7, 7)])
        self.assertEqual(evaluate(self.board, BLACK), SCORES["open_four"])

    def test_five(self):
        self.put(BLACK, [(7, 3), (7, 4), (7, 5), (7, 6), (7, 7)])
        self.assertEqual(evaluate(self.board, BLACK), SCORES["five"])

    def test_open_three_minus_opponent_blocked_three(self):
        self.put(BLACK, [(7, 5), (7, 6), (7, 7)])
        self.put(WHITE, [(0, 0), (0, 1), (0, 2)])  # 左端为边缘，属眠三
        self.assertEqual(evaluate(self.board, BLACK), SCORES["open_three"] - SCORES["three"])

    def test_vertical_open_three(self):
        self.put(BLACK, [(5, 5), (6, 5), (7, 5)])
        self.assertEqual(evaluate(self.board, BLACK), SCORES["open_three"])

    def test_diagonal_open_three(self):
        self.put(BLACK, [(5, 5), (6, 6), (7, 7)])
        self.assertEqual(evaluate(self.board, BLACK), SCORES["open_three"])


class TestIncrementalEvaluation(unittest.TestCase):
    def test_random_place_and_undo_always_match_full_evaluation(self):
        rng = random.Random(20261218)
        for trial in range(3):
            board = Board()
            for ply in range(18):
                if board.game_over:
                    break
                empties = [(r, c) for r in range(board.size) for c in range(board.size)
                           if board.is_empty(r, c)]
                board.place(*rng.choice(empties))
                if ply == 4:
                    evaluate(board, BLACK)
                for player in (BLACK, WHITE):
                    self.assertEqual(evaluate(board, player),
                                     evaluate_fresh(board, player),
                                     (trial, ply, player))
            while board.moves:
                board.undo()
                for player in (BLACK, WHITE):
                    self.assertEqual(evaluate(board, player),
                                     evaluate_fresh(board, player),
                                     (trial, "undo", player))
            self.assertEqual(board._evaluation_cache.totals, {BLACK: 0, WHITE: 0})


class TestEvaluators(unittest.TestCase):
    def test_hand_and_missing_nn_match_existing_evaluation(self):
        board = Board.from_moves([(7, 7), (7, 8), (8, 8)])
        expected = evaluate(board, BLACK)
        self.assertEqual(HandEval().score(board, BLACK), expected)
        self.assertEqual(MixedEval().score(board, BLACK), expected)

    def test_mixed_eval_scales_nn_value(self):
        class Model:
            def value(self, board, player):
                return 0.5

        board = Board.from_moves([(7, 7), (7, 8), (8, 8)])
        hand = evaluate(board, WHITE)
        evaluator = MixedEval(Model(), weight=0.25)
        self.assertEqual(evaluator.score(board, WHITE), hand + 125)
        self.assertEqual((evaluator.nn_calls, evaluator.nn_failures), (1, 0))

    def test_invalid_or_failed_nn_falls_back_to_hand(self):
        class Model:
            def __init__(self, value):
                self.value_result = value

            def value(self, board, player):
                if self.value_result == "error":
                    raise RuntimeError("unavailable")
                return self.value_result

        board = Board.from_moves([(7, 7), (7, 8), (8, 8)])
        expected = evaluate(board, BLACK)
        for value in (float("nan"), 2.0, "error", "not-a-number"):
            evaluator = MixedEval(Model(value))
            self.assertEqual(evaluator.score(board, BLACK), expected)
            self.assertEqual((evaluator.nn_calls, evaluator.nn_failures), (1, 1))

    def test_nn_eval_uses_requested_player(self):
        class Model:
            def value(self, board, player):
                return -1.0 if player == WHITE else 1.0

        board = Board()
        self.assertEqual(NNEval(Model()).score(board, WHITE), -1000)
        with self.assertRaises(ValueError):
            MixedEval(Model(), weight=-1)


if __name__ == "__main__":
    unittest.main()
