import random
import unittest

from src.board import BLACK, WHITE, Board
from src.greedy import greedy_move, novice_move


def make_position(black_cells, white_cells):
    board = Board()
    for i in range(max(len(black_cells), len(white_cells))):
        if i < len(black_cells):
            board.place(*black_cells[i])
        if i < len(white_cells):
            board.place(*white_cells[i])
    return board


class TestGreedyMove(unittest.TestCase):
    def test_empty_board_chooses_center(self):
        self.assertEqual(greedy_move(Board()), (7, 7))

    def test_full_board_returns_none(self):
        board = Board(size=1)
        board.place(0, 0)
        self.assertIsNone(greedy_move(board))

    def test_black_takes_immediate_win(self):
        board = make_position(
            [(7, 3), (7, 4), (7, 5), (7, 6)],
            [(0, 0), (0, 2), (0, 4), (0, 6)],
        )
        self.assertEqual(board.current_player, BLACK)
        move = greedy_move(board)
        board.place(*move)
        self.assertEqual(board.winner, BLACK)

    def test_white_takes_immediate_win(self):
        board = make_position(
            [(0, 0), (0, 2), (0, 4), (0, 6), (0, 8)],
            [(7, 3), (7, 4), (7, 5), (7, 6)],
        )
        self.assertEqual(board.current_player, WHITE)
        move = greedy_move(board)
        board.place(*move)
        self.assertEqual(board.winner, WHITE)

    def test_blocks_only_winning_cell(self):
        board = make_position(
            [(7, 8), (0, 0), (0, 14), (14, 0)],
            [(7, 4), (7, 5), (7, 6), (7, 7)],
        )
        self.assertEqual(greedy_move(board), (7, 3))

    def test_blocks_open_three_at_either_end(self):
        board = make_position(
            [(0, 0), (0, 14), (14, 0)],
            [(7, 5), (7, 6), (7, 7)],
        )
        self.assertIn(greedy_move(board), {(7, 4), (7, 8)})

    def test_extends_open_three_to_open_four(self):
        board = make_position(
            [(7, 5), (7, 6), (7, 7)],
            [(0, 0), (0, 14), (14, 0)],
        )
        self.assertIn(greedy_move(board), {(7, 4), (7, 8)})

    def test_forbidden_black_move_is_skipped(self):
        board = Board.from_moves([
            (7, 6), (0, 14), (7, 8), (2, 14),
            (6, 7), (4, 14), (8, 7), (6, 14),
        ], forbidden=True)
        before = board.moves[:]
        for strategy in (greedy_move, novice_move):
            move = strategy(board)
            self.assertNotEqual(move, (7, 7))
            self.assertIsNone(board.forbidden_reason(*move))
            board.place(*move)
            board.undo()
        self.assertEqual(board.moves, before)

    def test_does_not_mutate_board(self):
        board = make_position(
            [(7, 5), (7, 6), (8, 8)],
            [(6, 5), (6, 6), (9, 9)],
        )
        grid = [row[:] for row in board.grid]
        moves = board.moves[:]
        player = board.current_player
        greedy_move(board)
        self.assertEqual(board.grid, grid)
        self.assertEqual(board.moves, moves)
        self.assertEqual(board.current_player, player)


class FixedRandom:
    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value


class TestNoviceMove(unittest.TestCase):
    def test_probability_branches_choose_distinct_top_candidates(self):
        board = Board(size=5)
        board.place(2, 2)
        best = novice_move(board, FixedRandom(0.0))
        second = novice_move(board, FixedRandom(0.80))
        third = novice_move(board, FixedRandom(0.95))
        self.assertEqual(best, greedy_move(board))
        self.assertEqual(len({best, second, third}), 3)

    def test_always_takes_direct_win(self):
        board = make_position(
            [(7, 3), (7, 4), (7, 5), (7, 6)],
            [(0, 0), (0, 2), (0, 4), (0, 6)],
        )
        for roll in (0.0, 0.80, 0.95):
            with self.subTest(roll=roll):
                candidate = Board.from_moves(board.moves)
                move = novice_move(candidate, FixedRandom(roll))
                candidate.place(*move)
                self.assertEqual(candidate.winner, BLACK)

    def test_seeded_and_fixed_rolls_are_reproducible_without_mutation(self):
        board = Board(size=5)
        board.place(2, 2)
        grid = [row[:] for row in board.grid]
        first = novice_move(board, random.Random(2026))
        second = novice_move(board, random.Random(2026))
        self.assertEqual(first, second)
        self.assertEqual(board.grid, grid)
        self.assertEqual(board.moves, [(2, 2)])
        self.assertEqual(board.current_player, WHITE)

    def test_empty_and_finished_boards(self):
        self.assertEqual(novice_move(Board(), FixedRandom(0.95)), (7, 7))
        board = Board(size=1)
        board.place(0, 0)
        self.assertIsNone(novice_move(board, FixedRandom(0.95)))


if __name__ == "__main__":
    unittest.main()
