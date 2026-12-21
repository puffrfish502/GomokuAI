import unittest

from src.board import BLACK, EMPTY, WHITE, Board, compute_zobrist_hash

# 白棋/黑棋的填充落点：同列、行号间隔为 2，自身不可能连五
FILLERS = [(0, 14), (2, 14), (4, 14), (6, 14), (8, 14), (10, 14), (12, 14)]


def finish_with_black(board, black_moves):
    for i, (r, c) in enumerate(black_moves):
        board.place(r, c)
        if i < len(black_moves) - 1:
            board.place(*FILLERS[i])
    return board


def finish_with_white(board, white_moves):
    for i, (r, c) in enumerate(white_moves):
        board.place(*FILLERS[i])
        board.place(r, c)
    return board


def prepare_black(board, black_moves):
    for move, filler in zip(black_moves, FILLERS):
        board.place(*move)
        board.place(*filler)
    return board


class TestBasicRules(unittest.TestCase):
    def test_initial_state(self):
        b = Board()
        self.assertEqual(b.size, 15)
        self.assertEqual(b.moves, [])
        self.assertEqual(b.winner, EMPTY)
        self.assertEqual(b.current_player, BLACK)
        self.assertFalse(b.game_over)
        self.assertTrue(all(v == EMPTY for row in b.grid for v in row))

    def test_turns_alternate(self):
        b = Board()
        self.assertEqual(b.place(7, 7), BLACK)
        self.assertEqual(b.current_player, WHITE)
        self.assertEqual(b.place(7, 8), WHITE)
        self.assertEqual(b.current_player, BLACK)
        self.assertEqual(b.moves, [(7, 7), (7, 8)])

    def test_out_of_range(self):
        b = Board()
        for r, c in [(-1, 0), (0, -1), (15, 0), (0, 15), (100, 100)]:
            with self.assertRaises(ValueError):
                b.place(r, c)
        self.assertEqual(b.moves, [])

    def test_occupied_cell(self):
        b = Board()
        b.place(7, 7)
        with self.assertRaises(ValueError):
            b.place(7, 7)
        self.assertEqual(len(b.moves), 1)
        self.assertEqual(b.current_player, WHITE)


class TestWinDetection(unittest.TestCase):
    def test_horizontal(self):
        b = finish_with_black(Board(), [(7, 3), (7, 4), (7, 5), (7, 6), (7, 7)])
        self.assertEqual(b.winner, BLACK)

    def test_vertical(self):
        b = finish_with_black(Board(), [(3, 7), (4, 7), (5, 7), (6, 7), (7, 7)])
        self.assertEqual(b.winner, BLACK)

    def test_diagonal_down_right(self):
        b = finish_with_black(Board(), [(3, 3), (4, 4), (5, 5), (6, 6), (7, 7)])
        self.assertEqual(b.winner, BLACK)

    def test_diagonal_up_right(self):
        b = finish_with_black(Board(), [(7, 3), (6, 4), (5, 5), (4, 6), (3, 7)])
        self.assertEqual(b.winner, BLACK)

    def test_corner(self):
        b = finish_with_black(Board(), [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)])
        self.assertEqual(b.winner, BLACK)

    def test_last_row_right_edge(self):
        b = finish_with_black(Board(), [(14, 10), (14, 11), (14, 12), (14, 13), (14, 14)])
        self.assertEqual(b.winner, BLACK)

    def test_white_wins(self):
        b = finish_with_white(Board(), [(3, 7), (4, 7), (5, 7), (6, 7), (7, 7)])
        self.assertEqual(b.winner, WHITE)

    def test_win_by_filling_gap(self):
        b = finish_with_black(Board(), [(7, 3), (7, 4), (7, 6), (7, 7), (7, 5)])
        self.assertEqual(b.winner, BLACK)

    def test_four_in_a_row_is_not_win(self):
        b = finish_with_black(Board(), [(7, 3), (7, 4), (7, 5), (7, 6)])
        self.assertEqual(b.winner, EMPTY)
        self.assertFalse(b.game_over)

    def test_opponent_stone_breaks_line(self):
        b = Board()
        b.place(7, 3)
        b.place(7, 5)  # 白棋卡在中间
        b.place(7, 4)
        b.place(*FILLERS[1])
        b.place(7, 6)
        b.place(*FILLERS[2])
        b.place(7, 7)
        b.place(*FILLERS[3])
        b.place(7, 8)
        self.assertEqual(b.winner, EMPTY)

    def test_no_move_after_win(self):
        b = finish_with_black(Board(), [(7, 3), (7, 4), (7, 5), (7, 6), (7, 7)])
        with self.assertRaises(ValueError):
            b.place(9, 9)


class TestForbiddenMoves(unittest.TestCase):
    THREE_MOVES = [(7, 6), (7, 8), (6, 7), (8, 7)]

    def test_disabled_by_default(self):
        board = prepare_black(Board(), self.THREE_MOVES)
        self.assertIsNone(board.forbidden_reason(7, 7))
        self.assertEqual(board.place(7, 7), BLACK)

    def test_double_three_is_rejected(self):
        board = prepare_black(Board(forbidden=True), self.THREE_MOVES)
        self.assertEqual(board.current_player, BLACK)
        self.assertEqual(board.forbidden_reason(7, 7), "黑棋三三禁手")
        with self.assertRaisesRegex(ValueError, "黑棋三三禁手"):
            board.place(7, 7)

    def test_single_open_three_is_legal(self):
        board = prepare_black(Board(forbidden=True), [(7, 6), (7, 8)])
        self.assertIsNone(board.forbidden_reason(7, 7))
        board.place(7, 7)
        self.assertEqual(board.winner, EMPTY)

    def test_double_four_is_rejected(self):
        moves = [(7, 5), (7, 6), (7, 8), (5, 7), (6, 7), (8, 7)]
        board = prepare_black(Board(forbidden=True), moves)
        self.assertEqual(board.forbidden_reason(7, 7), "黑棋四四禁手")
        with self.assertRaisesRegex(ValueError, "黑棋四四禁手"):
            board.place(7, 7)

    def test_four_that_can_only_become_overline_is_not_a_four(self):
        # 横向 A8 B8 C8 _ [E8] F8：补 D8 会连成六子，只是长连点，不是四；
        # 竖向 E5-E7 加 E8 才是真正的四，所以 E8 不是四四禁手
        black = [(7, 0), (7, 1), (7, 2), (7, 5), (4, 4), (5, 4), (6, 4)]
        board = prepare_black(Board(forbidden=True), black)
        self.assertIsNone(board.forbidden_reason(7, 4))
        board.place(7, 4)
        self.assertEqual(board.winner, EMPTY)

    def test_three_whose_four_ends_in_overline_is_not_a_three(self):
        # 横向 A8 _ _ D8 E8 [F8] _ H8(白)：延伸成 C8-F8 后补 B8 是长连，
        # 延伸成 D8-G8 后 H8 被白子挡住，都成不了活四，因此不算三
        moves = [(7, 0), (7, 7), (7, 3), (0, 14), (7, 4), (2, 14),
                 (5, 5), (4, 14), (6, 5), (6, 14)]
        board = Board.from_moves(moves, forbidden=True)
        self.assertIsNone(board.forbidden_reason(7, 5))
        control = Board.from_moves(moves[2:], forbidden=True)
        # 对照：去掉 A8 后横向是真活三，与竖向活三构成三三
        self.assertEqual(control.current_player, BLACK)
        self.assertEqual(control.forbidden_reason(7, 5), "黑棋三三禁手")

    def test_three_whose_only_extension_is_forbidden_is_not_a_three(self):
        # 横向 D7 [E7] F7 是活三；竖向 E7-E9 往下延伸会被 E12 逼成长连，
        # 往上延伸的 E6 又与两条斜线构成三三禁手，所以竖向是假三，E7 可以落
        black = [(4, 3), (4, 5), (6, 3), (6, 5), (7, 4), (8, 4), (11, 4)]
        board = prepare_black(Board(forbidden=True), black)
        self.assertEqual(board.forbidden_reason(5, 4), "黑棋三三禁手")
        self.assertIsNone(board.forbidden_reason(6, 4))
        board.place(6, 4)

    def test_overline_is_rejected_instead_of_winning(self):
        moves = [(7, 3), (7, 4), (7, 5), (7, 7), (7, 8), (7, 9)]
        board = prepare_black(Board(forbidden=True), moves)
        self.assertEqual(board.forbidden_reason(7, 6), "黑棋长连禁手")
        self.assertFalse(board.would_win(7, 6, BLACK))
        with self.assertRaisesRegex(ValueError, "黑棋长连禁手"):
            board.place(7, 6)
        self.assertEqual(board.winner, EMPTY)

    def test_exact_five_is_legal_and_wins(self):
        board = prepare_black(
            Board(forbidden=True), [(7, 3), (7, 4), (7, 5), (7, 6)])
        self.assertIsNone(board.forbidden_reason(7, 7))
        self.assertTrue(board.would_win(7, 7, BLACK))
        board.place(7, 7)
        self.assertEqual(board.winner, BLACK)

    def test_white_overline_is_legal_and_wins(self):
        moves = [(7, 3), (7, 4), (7, 5), (7, 7), (7, 8), (7, 9), (7, 6)]
        board = finish_with_white(Board(forbidden=True), moves)
        self.assertEqual(board.winner, WHITE)

    def test_rejection_preserves_all_board_state(self):
        from src.evaluate import evaluate

        board = prepare_black(Board(forbidden=True), self.THREE_MOVES)
        evaluate(board, BLACK)
        before = ([row[:] for row in board.grid], board.moves[:],
                  board.current_player, board.winner, board.zobrist_hash,
                  dict(board._evaluation_cache.totals))
        with self.assertRaises(ValueError):
            board.place(7, 7)
        after = (board.grid, board.moves, board.current_player, board.winner,
                 board.zobrist_hash, board._evaluation_cache.totals)
        self.assertEqual(after, before)
        self.assertEqual(board.zobrist_hash, compute_zobrist_hash(board))

    def test_from_moves_preserves_forbidden_rule(self):
        board = prepare_black(Board(forbidden=True), self.THREE_MOVES)
        restored = Board.from_moves(board.moves, forbidden=True)
        self.assertTrue(restored.forbidden)
        self.assertEqual(restored.zobrist_hash, board.zobrist_hash)
        with self.assertRaisesRegex(ValueError, "黑棋三三禁手"):
            Board.from_moves(board.moves + [(7, 7)], forbidden=True)

    def test_white_is_not_subject_to_black_forbidden_query(self):
        board = prepare_black(Board(forbidden=True), self.THREE_MOVES)
        self.assertIsNone(board.forbidden_reason(7, 7, WHITE))


class TestUndo(unittest.TestCase):
    def test_undo_restores_cell_and_turn(self):
        b = Board()
        b.place(7, 7)
        b.place(7, 8)
        b.place(8, 8)
        removed = b.undo()
        self.assertEqual(removed, [(8, 8)])
        self.assertEqual(len(b.moves), 2)
        self.assertTrue(b.is_empty(8, 8))
        self.assertEqual(b.current_player, BLACK)

    def test_undo_two_moves(self):
        b = Board()
        b.place(7, 7)
        b.place(7, 8)
        b.undo(2)
        self.assertEqual(b.moves, [])
        self.assertEqual(b.current_player, BLACK)
        self.assertTrue(b.is_empty(7, 7) and b.is_empty(7, 8))

    def test_undo_after_win_clears_winner(self):
        b = finish_with_black(Board(), [(7, 3), (7, 4), (7, 5), (7, 6), (7, 7)])
        self.assertEqual(b.winner, BLACK)
        b.undo()
        self.assertEqual(b.winner, EMPTY)
        self.assertFalse(b.game_over)
        self.assertEqual(len(b.moves), 8)

    def test_invalid_undo(self):
        b = Board()
        with self.assertRaises(ValueError):
            b.undo()
        b.place(7, 7)
        with self.assertRaises(ValueError):
            b.undo(0)
        with self.assertRaises(ValueError):
            b.undo(5)


class TestZobrist(unittest.TestCase):
    def test_place_and_undo_match_full_recomputation(self):
        board = Board()
        self.assertEqual(board.zobrist_hash, compute_zobrist_hash(board))
        for move in [(7, 7), (0, 0), (7, 8), (0, 1), (8, 8)]:
            board.place(*move)
            self.assertEqual(board.zobrist_hash, compute_zobrist_hash(board))
        board.undo(2)
        self.assertEqual(board.zobrist_hash, compute_zobrist_hash(board))
        board.undo(3)
        self.assertEqual(board.zobrist_hash, 0)

    def test_transposition_has_same_hash_regardless_of_move_order(self):
        first = Board.from_moves([(7, 7), (0, 0), (7, 8), (0, 1)])
        second = Board.from_moves([(7, 8), (0, 1), (7, 7), (0, 0)])
        self.assertEqual(first.grid, second.grid)
        self.assertEqual(first.current_player, second.current_player)
        self.assertEqual(first.zobrist_hash, second.zobrist_hash)
        self.assertEqual(first.zobrist_hash, compute_zobrist_hash(first))

    def test_different_positions_have_different_hashes(self):
        first = Board.from_moves([(7, 7), (0, 0)])
        second = Board.from_moves([(7, 7), (0, 1)])
        self.assertNotEqual(first.zobrist_hash, second.zobrist_hash)
        second.undo()
        self.assertNotEqual(first.zobrist_hash, second.zobrist_hash)


class TestDraw(unittest.TestCase):
    def test_full_board_without_five_is_draw(self):
        b = Board(size=3)  # 3x3 棋盘不可能连五
        for r in range(3):
            for c in range(3):
                b.place(r, c)
        self.assertTrue(b.is_full)
        self.assertTrue(b.is_draw)
        self.assertTrue(b.game_over)
        self.assertEqual(b.winner, EMPTY)

    def test_no_move_after_draw(self):
        b = Board(size=3)
        for r in range(3):
            for c in range(3):
                b.place(r, c)
        with self.assertRaises(ValueError):
            b.place(0, 0)

    def test_not_draw_when_winner_exists(self):
        b = finish_with_black(Board(), [(7, 3), (7, 4), (7, 5), (7, 6), (7, 7)])
        self.assertFalse(b.is_draw)
        self.assertFalse(b.is_full)


if __name__ == "__main__":
    unittest.main()
