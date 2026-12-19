import random
import unittest
from time import perf_counter

from src.board import BLACK, WHITE, Board
from src.evaluate import WIN_SCORE
from src.search import (SearchOptions, SearchTimeout, _SearchContext,
                        _ordered_move_entries, alpha_beta, alpha_beta_move,
                        generate_moves, immediate_winning_moves,
                        iterative_deepening_move, mandatory_blocks, minimax_move,
                        ordered_moves, vcf_move, vct_move)
from src.tactical import defensive_tactic


def make_position(black_cells, white_cells):
    board = Board()
    for i in range(max(len(black_cells), len(white_cells))):
        if i < len(black_cells):
            board.place(*black_cells[i])
        if i < len(white_cells):
            board.place(*white_cells[i])
    return board


def forbidden_double_three_position():
    return Board.from_moves([
        (7, 6), (0, 14), (7, 8), (2, 14),
        (6, 7), (4, 14), (8, 7), (6, 14),
    ], forbidden=True)


def forced_vcf_position():
    return make_position(
        [(7, 4), (7, 5), (7, 6), (5, 5), (6, 6)],
        [(7, 3), (0, 14), (2, 14), (4, 14), (6, 14)],
    )


def forced_double_three_position(counter_four=False):
    white = ([(0, 0), (0, 2), (0, 4), (0, 6)] if counter_four else
             [(0, 0), (0, 14), (14, 0), (14, 14)])
    return make_position(
        [(7, 5), (7, 6), (5, 7), (6, 7)],
        white,
    )


class TestGenerateMoves(unittest.TestCase):
    def test_empty_board_has_only_center(self):
        self.assertEqual(generate_moves(Board()), [(7, 7)])

    def test_neighborhood_radius_two(self):
        board = Board()
        board.place(7, 7)
        moves = generate_moves(board)
        self.assertEqual(len(moves), 24)
        self.assertIn((5, 5), moves)
        self.assertIn((9, 9), moves)
        self.assertNotIn((7, 7), moves)
        self.assertNotIn((4, 7), moves)
        self.assertNotIn((0, 0), moves)

    def test_all_search_paths_exclude_forbidden_black_moves(self):
        board = forbidden_double_three_position()
        forbidden = (7, 7)
        self.assertNotIn(forbidden, generate_moves(board))
        self.assertIn(forbidden, generate_moves(board, player=WHITE))
        self.assertNotIn(forbidden, ordered_moves(board))
        self.assertNotEqual(minimax_move(board, 1)[0], forbidden)
        self.assertNotEqual(alpha_beta_move(board, 1)[0], forbidden)
        self.assertNotEqual(iterative_deepening_move(board, 1, 0.2)[0], forbidden)
        self.assertNotEqual(vcf_move(board, 1)[0], forbidden)
        self.assertNotEqual(vct_move(board, 1, node_budget=50)[0], forbidden)
        self.assertEqual(board.current_player, BLACK)
        self.assertEqual(len(board.moves), 8)
        self.assertEqual(board.forbidden_reason(*forbidden), "黑棋三三禁手")


class TestMinimax(unittest.TestCase):
    def test_takes_immediate_win(self):
        board = make_position(
            [(7, 3), (7, 4), (7, 5), (7, 6)],
            [(0, 0), (0, 14), (14, 0), (14, 14)],
        )
        move, score, nodes = minimax_move(board, 2)
        board.place(*move)
        self.assertEqual(board.winner, BLACK)
        self.assertGreaterEqual(score, WIN_SCORE)
        self.assertGreater(nodes, 1)

    def test_blocks_opponent_immediate_win(self):
        board = make_position(
            [(7, 8), (0, 0), (0, 14), (14, 0)],
            [(7, 4), (7, 5), (7, 6), (7, 7)],
        )
        move, score, _ = minimax_move(board, 2)
        self.assertEqual(move, (7, 3))

    def test_finds_forced_win_in_three_plies(self):
        board = make_position(
            [(7, 5), (7, 6), (7, 7)],
            [(0, 0), (0, 2), (0, 4)],
        )
        move, score, _ = minimax_move(board, 3, radius=1)
        self.assertIn(move, {(7, 4), (7, 8)})
        self.assertEqual(score, WIN_SCORE)

    def test_white_can_find_immediate_win(self):
        board = make_position(
            [(0, 0), (0, 14), (14, 0), (14, 14), (1, 0)],
            [(7, 3), (7, 4), (7, 5), (7, 6)],
        )
        self.assertEqual(board.current_player, WHITE)
        move, _, _ = minimax_move(board, 1)
        board.place(*move)
        self.assertEqual(board.winner, WHITE)

    def test_does_not_mutate_board(self):
        board = make_position(
            [(7, 5), (7, 6), (8, 8)],
            [(6, 5), (6, 6), (9, 9)],
        )
        grid = [row[:] for row in board.grid]
        moves = board.moves[:]
        player = board.current_player
        minimax_move(board, 2)
        self.assertEqual(board.grid, grid)
        self.assertEqual(board.moves, moves)
        self.assertEqual(board.current_player, player)

    def test_deterministic_result_and_node_count(self):
        board = make_position([(7, 7), (8, 8)], [(7, 8)])
        first = minimax_move(board, 2)
        second = minimax_move(board, 2)
        self.assertEqual(first, second)
        self.assertGreater(first[2], 1)

    def test_game_over_returns_no_move(self):
        board = Board(size=1)
        board.place(0, 0)
        self.assertEqual(minimax_move(board, 2), (None, 0, 0))

    def test_invalid_depth(self):
        with self.assertRaises(ValueError):
            minimax_move(Board(), 0)


class TestMoveOrdering(unittest.TestCase):
    def test_immediate_winning_moves_come_first(self):
        board = make_position(
            [(7, 3), (7, 4), (7, 5), (7, 6)],
            [(0, 0), (0, 14), (14, 0), (14, 14)],
        )
        moves = ordered_moves(board)
        self.assertIn(moves[0], {(7, 2), (7, 7)})
        board.place(*moves[0])
        self.assertEqual(board.winner, BLACK)

    def test_prefers_extending_open_three(self):
        board = make_position(
            [(7, 5), (7, 6), (7, 7)],
            [(0, 0), (0, 14), (14, 0)],
        )
        moves = ordered_moves(board)
        self.assertIn(moves[0], {(7, 4), (7, 8)})

    def test_double_open_three_has_priority(self):
        board = forced_double_three_position()
        self.assertEqual(ordered_moves(board, radius=1)[0], (7, 7))

    def test_own_four_outranks_open_three_blocks(self):
        board = make_position(
            [(9, 5), (9, 6), (9, 7)],
            [(7, 5), (7, 6), (7, 7)],
        )
        self.assertEqual(set(mandatory_blocks(board)), {(7, 4), (7, 8)})
        moves = ordered_moves(board, preferred=(7, 8))
        self.assertEqual(set(moves[:4]), {(9, 3), (9, 4), (9, 8), (9, 9)})
        self.assertEqual(set(moves[4:6]), {(7, 4), (7, 8)})

    def test_does_not_mutate_board(self):
        board = make_position([(7, 7), (8, 8)], [(7, 8)])
        grid = [row[:] for row in board.grid]
        ordered_moves(board)
        self.assertEqual(board.grid, grid)


class TestMandatoryBlocks(unittest.TestCase):
    def test_finds_open_four_blocks_in_all_directions(self):
        cases = [
            ([(7, 4), (7, 5), (7, 6), (7, 7)], {(7, 3), (7, 8)}),
            ([(3, 7), (4, 7), (5, 7), (6, 7)], {(2, 7), (7, 7)}),
            ([(3, 3), (4, 4), (5, 5), (6, 6)], {(2, 2), (7, 7)}),
            ([(7, 3), (6, 4), (5, 5), (4, 6)], {(8, 2), (3, 7)}),
        ]
        for white, expected in cases:
            with self.subTest(white=white):
                board = make_position([(0, 0), (0, 2), (0, 4), (0, 6)], white)
                self.assertEqual(set(mandatory_blocks(board)), expected)

    def test_broken_four_has_one_gap_block(self):
        board = make_position([(0, 0), (0, 2), (0, 4), (0, 6)],
                              [(7, 4), (7, 5), (7, 7), (7, 8)])
        self.assertEqual(mandatory_blocks(board), [(7, 6)])

    def test_occupied_end_is_not_a_legal_block(self):
        board = make_position([(7, 8), (0, 0), (0, 2), (0, 4)],
                              [(7, 4), (7, 5), (7, 6), (7, 7)])
        self.assertEqual(mandatory_blocks(board), [(7, 3)])
        self.assertEqual(ordered_moves(board), [(7, 3)])

    def test_open_three_ends_are_mandatory_blocks(self):
        board = make_position([(0, 0), (0, 14), (14, 0)],
                              [(7, 5), (7, 6), (7, 7)])
        self.assertEqual(set(mandatory_blocks(board)), {(7, 4), (7, 8)})
        self.assertEqual(set(ordered_moves(board)[:2]), {(7, 4), (7, 8)})

    def test_closed_three_is_not_a_mandatory_block(self):
        board = make_position([(7, 4), (0, 0), (0, 14)],
                              [(7, 5), (7, 6), (7, 7)])
        self.assertEqual(mandatory_blocks(board), [])

    def test_double_open_three_returns_all_four_blocks(self):
        board = make_position(
            [(0, 0), (0, 14), (14, 0), (14, 14), (1, 0), (1, 14)],
            [(7, 5), (7, 6), (7, 7), (9, 5), (9, 6), (9, 7)],
        )
        self.assertEqual(set(mandatory_blocks(board)), {
            (7, 4), (7, 8), (9, 4), (9, 8),
        })

    def test_does_not_mutate_board(self):
        board = make_position([(0, 0), (0, 2), (0, 4), (0, 6)],
                              [(7, 4), (7, 5), (7, 7), (7, 8)])
        grid = [row[:] for row in board.grid]
        moves = board.moves[:]
        mandatory_blocks(board)
        self.assertEqual(board.grid, grid)
        self.assertEqual(board.moves, moves)
        self.assertEqual(board.current_player, BLACK)
        self.assertEqual(board.winner, 0)


class TestVCF(unittest.TestCase):
    def test_takes_direct_win_for_both_players_and_at_edge(self):
        black = make_position(
            [(0, 0), (0, 1), (0, 2), (0, 3)],
            [(2, 0), (2, 2), (2, 4), (2, 6)],
        )
        self.assertEqual(vcf_move(black, 2)[0], (0, 4))
        white = make_position(
            [(2, 0), (2, 2), (2, 4), (2, 6), (4, 0)],
            [(7, 3), (7, 4), (7, 5), (7, 6)],
        )
        self.assertEqual(white.current_player, WHITE)
        self.assertIn(vcf_move(white, 2)[0], {(7, 2), (7, 7)})

    def test_open_three_wins_by_making_open_four(self):
        board = make_position(
            [(7, 5), (7, 6), (7, 7)],
            [(0, 0), (0, 2), (0, 4)],
        )
        move, nodes = vcf_move(board, 2)
        self.assertIn(move, {(7, 4), (7, 8)})
        self.assertGreater(nodes, 0)
        board.place(*move)
        self.assertEqual(len(immediate_winning_moves(board, BLACK)), 2)

    def test_forced_block_leads_to_second_four_and_double_threat(self):
        board = forced_vcf_position()
        move, _ = vcf_move(board, 2)
        self.assertEqual(move, (7, 7))
        board.place(*move)
        self.assertEqual(immediate_winning_moves(board, BLACK), [(7, 8)])
        board.place(7, 8)
        self.assertEqual(vcf_move(board, 2)[0], (8, 8))
        board.place(8, 8)
        self.assertEqual(set(immediate_winning_moves(board, BLACK)),
                         {(4, 4), (9, 9)})

    def test_depth_limit_rejects_incomplete_line(self):
        self.assertEqual(vcf_move(forced_vcf_position(), 1)[0], None)
        self.assertEqual(vcf_move(forced_vcf_position(), 2)[0], (7, 7))

    def test_closed_three_is_not_reported_as_vcf_win(self):
        board = make_position(
            [(7, 5), (7, 6), (7, 7)],
            [(7, 4), (7, 8), (0, 0)],
        )
        self.assertEqual(vcf_move(board, 3)[0], None)

    def test_opponent_immediate_win_refutes_attacking_line(self):
        board = make_position(
            [(9, 5), (9, 6), (9, 7), (7, 8)],
            [(7, 4), (7, 5), (7, 6), (7, 7)],
        )
        self.assertEqual(mandatory_blocks(board), [(7, 3)])
        self.assertEqual(vcf_move(board, 3)[0], None)

    def test_deterministic_and_restores_complete_board_state(self):
        board = forced_vcf_position()
        grid = [row[:] for row in board.grid]
        moves = board.moves[:]
        first = vcf_move(board, 2)
        second = vcf_move(board, 2)
        self.assertEqual(first, second)
        self.assertEqual(board.grid, grid)
        self.assertEqual(board.moves, moves)
        self.assertEqual(board.current_player, BLACK)
        self.assertEqual(board.winner, 0)

    def test_timeout_restores_board(self):
        board = forced_vcf_position()
        grid = [row[:] for row in board.grid]
        moves = board.moves[:]
        with self.assertRaises(SearchTimeout):
            vcf_move(board, 3, deadline=perf_counter() - 1)
        self.assertEqual(board.grid, grid)
        self.assertEqual(board.moves, moves)

    def test_game_over_and_invalid_depth(self):
        board = Board(size=1)
        board.place(0, 0)
        self.assertEqual(vcf_move(board, 2), (None, 0))
        with self.assertRaises(ValueError):
            vcf_move(Board(), 0)

    def test_alpha_beta_root_can_use_vcf(self):
        move, score, _, _ = alpha_beta_move(
            forced_vcf_position(), 1, vcf_depth=2)
        self.assertEqual(move, (7, 7))
        self.assertEqual(score, WIN_SCORE)

    def test_iterative_deepening_shares_vcf_deadline(self):
        move, score, completed, _, _, _ = iterative_deepening_move(
            forced_vcf_position(), 3, 2.0, vcf_depth=2)
        self.assertEqual(move, (7, 7))
        self.assertEqual(score, WIN_SCORE)
        self.assertEqual(completed, 1)


class TestVCT(unittest.TestCase):
    def test_includes_vcf_forcing_line(self):
        move, nodes = vct_move(forced_vcf_position(), 2, 5000)
        self.assertEqual(move, (7, 7))
        self.assertGreater(nodes, 0)

    def test_double_open_three_is_forced_win_but_not_vcf(self):
        board = forced_double_three_position()
        self.assertEqual(vcf_move(board, 3, radius=1)[0], None)
        stats = {}
        move, nodes = vct_move(board, 2, 2000, radius=1, stats=stats)
        self.assertEqual(move, (7, 7))
        self.assertGreater(nodes, 0)
        self.assertEqual(stats["vct_hits"], 1)
        self.assertFalse(stats["vct_budget_exhausted"])
        board.place(*move)
        board.place(7, 4)
        board.place(8, 7)
        self.assertEqual(set(immediate_winning_moves(board, BLACK, radius=1)),
                         {(4, 7), (9, 7)})

    def test_depth_limit_rejects_double_open_three(self):
        self.assertEqual(
            vct_move(forced_double_three_position(), 1, 2000, radius=1)[0], None)

    def test_single_open_three_is_not_forced_win(self):
        board = make_position([(7, 6), (7, 7)], [(0, 0), (0, 14)])
        self.assertEqual(vct_move(board, 2, 5000, radius=1)[0], None)

    def test_defender_counter_four_refutes_double_open_three(self):
        board = forced_double_three_position(counter_four=True)
        self.assertEqual(vct_move(board, 2, 10000, radius=1)[0], None)

    def test_node_budget_returns_no_partial_result_and_restores_board(self):
        board = forced_double_three_position()
        grid = [row[:] for row in board.grid]
        moves = board.moves[:]
        initial_hash = board.zobrist_hash
        stats = {}
        move, nodes = vct_move(board, 2, 1, radius=1, stats=stats)
        self.assertEqual(move, None)
        self.assertEqual(nodes, 1)
        self.assertTrue(stats["vct_budget_exhausted"])
        self.assertEqual(board.grid, grid)
        self.assertEqual(board.moves, moves)
        self.assertEqual(board.zobrist_hash, initial_hash)
        fallback_stats = {"nodes": 0, "cutoffs": 0}
        fallback, _, _, _ = alpha_beta_move(
            board, 1, radius=1, stats=fallback_stats,
            vct_depth=2, vct_budget=1)
        self.assertTrue(board.is_empty(*fallback))
        self.assertTrue(fallback_stats["vct_budget_exhausted"])
        self.assertEqual(board.grid, grid)
        self.assertEqual(board.moves, moves)

    def test_timeout_restores_board(self):
        board = forced_double_three_position()
        grid = [row[:] for row in board.grid]
        moves = board.moves[:]
        with self.assertRaises(SearchTimeout):
            vct_move(board, 2, 2000, radius=1, deadline=perf_counter() - 1)
        self.assertEqual(board.grid, grid)
        self.assertEqual(board.moves, moves)

    def test_deterministic_and_restores_complete_state(self):
        board = forced_double_three_position()
        grid = [row[:] for row in board.grid]
        moves = board.moves[:]
        initial_hash = board.zobrist_hash
        first = vct_move(board, 2, 2000, radius=1)
        second = vct_move(board, 2, 2000, radius=1)
        self.assertEqual(first, second)
        self.assertEqual(board.grid, grid)
        self.assertEqual(board.moves, moves)
        self.assertEqual(board.current_player, BLACK)
        self.assertEqual(board.zobrist_hash, initial_hash)

    def test_alpha_beta_and_iterative_roots_can_use_vct(self):
        first = forced_double_three_position()
        stats = {"nodes": 0, "cutoffs": 0}
        move, score, _, _ = alpha_beta_move(
            first, 2, radius=1, stats=stats, vct_depth=2, vct_budget=2000)
        self.assertEqual(move, (7, 7))
        self.assertEqual(score, WIN_SCORE)
        self.assertEqual(stats["vct_hits"], 1)

        second = forced_double_three_position()
        move, score, completed, _, _, _ = iterative_deepening_move(
            second, 3, 2.0, radius=1, vct_depth=2, vct_budget=2000)
        self.assertEqual(move, (7, 7))
        self.assertEqual(score, WIN_SCORE)
        self.assertEqual(completed, 1)

    def test_game_over_and_invalid_parameters(self):
        board = Board(size=1)
        board.place(0, 0)
        self.assertEqual(vct_move(board, 2, 100), (None, 0))
        with self.assertRaises(ValueError):
            vct_move(Board(), 0, 100)
        with self.assertRaises(ValueError):
            vct_move(Board(), 2, 0)
        with self.assertRaises(ValueError):
            alpha_beta_move(Board(), 2, vct_depth=-1)
        with self.assertRaises(ValueError):
            iterative_deepening_move(Board(), 2, 1.0, vct_budget=0)


class TestDefensiveTactics(unittest.TestCase):
    def test_vct_defense_blocks_double_three_before_it_happens(self):
        board = make_position(
            [(7, 5), (7, 6), (5, 7), (6, 7)],
            [(0, 0), (0, 14), (14, 0)],
        )
        grid = [row[:] for row in board.grid]
        initial_hash = board.zobrist_hash
        result = defensive_tactic(board, "vct", 2, 10000, radius=1)
        self.assertEqual(result.status, "forced_defense")
        self.assertEqual(result.player, WHITE)
        self.assertEqual(result.move, (7, 7))
        self.assertEqual(result.defense_moves, ((7, 7),))
        self.assertEqual(board.grid, grid)
        self.assertEqual(board.zobrist_hash, initial_hash)
        board.place(*result.move)
        self.assertEqual(vct_move(board, 2, 10000, radius=1)[0], None)

    def test_vcf_defense_accepts_counter_threat(self):
        board = make_position(
            [(7, 4), (7, 5), (7, 6), (5, 5), (6, 6)],
            [(7, 3), (0, 14), (2, 14), (4, 14)],
        )
        result = defensive_tactic(board, "vcf", 2, radius=1)
        self.assertEqual(result.status, "forced_defense")
        self.assertEqual(result.player, WHITE)
        board.place(*result.move)
        self.assertEqual(vcf_move(board, 2, radius=1)[0], None)

    def test_no_bounded_opponent_threat_is_unknown(self):
        board = Board.from_moves([(7, 7)])
        result = defensive_tactic(board, "vct", 2, 2000, radius=1)
        self.assertEqual(result.status, "unknown")
        self.assertIsNone(result.move)

    def test_exhausted_budget_does_not_claim_safe_defense(self):
        board = make_position(
            [(7, 5), (7, 6), (5, 7), (6, 7)],
            [(0, 0), (0, 14), (14, 0)],
        )
        initial_hash = board.zobrist_hash
        result = defensive_tactic(board, "vct", 2, 1, radius=1)
        self.assertEqual(result.status, "unknown")
        self.assertEqual(result.nodes, 1)
        self.assertEqual(board.zobrist_hash, initial_hash)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            defensive_tactic(Board(), "bad")
        with self.assertRaises(ValueError):
            defensive_tactic(Board(), "vcf", 0)
        with self.assertRaises(ValueError):
            defensive_tactic(Board(), "vct", 2, 0)


class TestAlphaBeta(unittest.TestCase):
    def test_takes_immediate_win(self):
        board = make_position(
            [(7, 3), (7, 4), (7, 5), (7, 6)],
            [(0, 0), (0, 14), (14, 0), (14, 14)],
        )
        move, score, nodes, cutoffs = alpha_beta_move(board, 2)
        board.place(*move)
        self.assertEqual(board.winner, BLACK)
        self.assertGreaterEqual(score, WIN_SCORE)
        self.assertGreater(nodes, 1)
        self.assertGreaterEqual(cutoffs, 0)

    def test_blocks_opponent_immediate_win(self):
        board = make_position(
            [(7, 8), (0, 0), (0, 14), (14, 0)],
            [(7, 4), (7, 5), (7, 6), (7, 7)],
        )
        move, score, _, _ = alpha_beta_move(board, 2)
        self.assertEqual(move, (7, 3))
        self.assertEqual(score, minimax_move(board, 2)[1])

    def test_blocks_open_three_instead_of_extending_open_two(self):
        board = make_position(
            [(9, 6), (9, 7), (0, 0)],
            [(7, 5), (7, 6), (7, 7)],
        )
        move, _, _, _ = alpha_beta_move(board, 1)
        self.assertIn(move, {(7, 4), (7, 8)})
        self.assertNotIn(move, {(9, 5), (9, 8)})

    def test_finds_forced_win_in_three_plies(self):
        board = make_position(
            [(7, 5), (7, 6), (7, 7)],
            [(0, 0), (0, 2), (0, 4)],
        )
        move, score, _, _ = alpha_beta_move(board, 3, radius=1)
        self.assertIn(move, {(7, 4), (7, 8)})
        self.assertEqual(score, minimax_move(board, 3, radius=1)[1])
        self.assertEqual(score, WIN_SCORE)

    def test_matches_minimax_scores_on_small_random_positions(self):
        rng = random.Random(2026)
        for _ in range(6):
            board = Board()
            for _ in range(6):
                moves = generate_moves(board, radius=1)
                board.place(*rng.choice(moves))
            for depth in (1, 2):
                plain = minimax_move(board, depth, radius=1)
                pruned = alpha_beta_move(board, depth, radius=1)
                self.assertEqual(pruned[1], plain[1])

    def test_does_not_mutate_board(self):
        board = make_position(
            [(7, 5), (7, 6), (8, 8)],
            [(6, 5), (6, 6), (9, 9)],
        )
        grid = [row[:] for row in board.grid]
        moves = board.moves[:]
        player = board.current_player
        initial_hash = board.zobrist_hash
        alpha_beta_move(board, 2, radius=1)
        self.assertEqual(board.grid, grid)
        self.assertEqual(board.moves, moves)
        self.assertEqual(board.current_player, player)
        self.assertEqual(board.zobrist_hash, initial_hash)

    def test_deterministic_result_and_node_count(self):
        board = make_position([(7, 7), (8, 8)], [(7, 8)])
        first = alpha_beta_move(board, 2, radius=1)
        second = alpha_beta_move(board, 2, radius=1)
        self.assertEqual(first, second)
        self.assertGreater(first[2], 1)

    def test_pruning_reduces_nodes(self):
        board = make_position(
            [(7, 7), (7, 9), (8, 8), (8, 10)],
            [(6, 8), (9, 9)],
        )
        plain = minimax_move(board, 2, radius=1)
        pruned = alpha_beta_move(board, 2, radius=1)
        self.assertEqual(pruned[1], plain[1])
        self.assertLess(pruned[2], plain[2])
        self.assertGreater(pruned[3], 0)

    def test_game_over_returns_no_move(self):
        board = Board(size=1)
        board.place(0, 0)
        self.assertEqual(alpha_beta_move(board, 2), (None, 0, 0, 0))

    def test_invalid_depth(self):
        with self.assertRaises(ValueError):
            alpha_beta_move(Board(), 0)

    def test_tactical_timeout_preserves_regular_search(self):
        board = Board.from_moves([
            (5, 7), (6, 7), (6, 6), (7, 5), (6, 8),
            (7, 10), (7, 7), (8, 6), (8, 8),
        ])
        grid = [row[:] for row in board.grid]
        initial_hash = board.zobrist_hash
        move, _, _, _ = alpha_beta_move(
            board, 1, deadline=perf_counter() + 2,
            tactical_deadline=perf_counter() - 1,
            vcf_depth=6, vct_depth=3, vct_budget=15000)
        self.assertIn(move, {(5, 5), (9, 9)})
        self.assertEqual(board.grid, grid)
        self.assertEqual(board.zobrist_hash, initial_hash)


class TestTranspositionTable(unittest.TestCase):
    def test_scores_match_disabled_table_on_random_positions(self):
        rng = random.Random(9182)
        for _ in range(3):
            board = Board()
            for _ in range(6):
                board.place(*rng.choice(generate_moves(board, radius=1)))
            for depth in (1, 2, 3):
                without = alpha_beta_move(board, depth, radius=1, use_tt=False)
                with_table = alpha_beta_move(board, depth, radius=1, use_tt=True)
                self.assertEqual(with_table[1], without[1], (board.moves, depth))

    def test_iterative_deepening_reuses_table_across_depths(self):
        board = make_position([(7, 7), (8, 8)], [(7, 8)])
        stats = {"nodes": 0, "cutoffs": 0}
        result = iterative_deepening_move(
            board, 4, 5.0, radius=1, stats=stats)
        self.assertEqual(result[2], 4)
        self.assertGreater(stats["tt_hits"], 0)
        self.assertGreater(stats["tt_stores"], 0)
        self.assertGreater(stats["tt_ordering"], 0)

    def test_exact_lower_and_upper_entries_are_respected(self):
        cases = [
            ("exact", -float("inf"), float("inf"), False),
            ("lower", 0, 40, True),
            ("upper", 50, 100, True),
        ]
        for flag, alpha, beta, cuts_off in cases:
            with self.subTest(flag=flag):
                board = Board()
                board.place(7, 7)
                table = {board.zobrist_hash: (2, 50, flag, (6, 7))}
                stats = {"nodes": 0, "cutoffs": 0}
                score = alpha_beta(board, 2, alpha, beta, stats=stats,
                                   radius=1, table=table)
                self.assertEqual(score, 50)
                self.assertEqual(stats["tt_hits"], 1)
                self.assertEqual(stats["tt_cutoffs"], int(cuts_off))
                self.assertEqual(len(board.moves), 1)

    def test_preferred_move_order_and_root_entry(self):
        board = make_position([(7, 7), (8, 8)], [(7, 8)])
        moves = ordered_moves(board, radius=1)
        preferred = moves[-1]
        self.assertEqual(ordered_moves(board, radius=1, preferred=preferred)[0],
                         preferred)
        initial_hash = board.zobrist_hash
        table = {}
        move, _, _, _ = alpha_beta_move(board, 2, radius=1, table=table)
        self.assertEqual(table[initial_hash], (2, table[initial_hash][1],
                                               "exact", move))
        self.assertEqual(board.zobrist_hash, initial_hash)
        self.assertEqual(len(board.moves), 3)


class TestAdvancedSearch(unittest.TestCase):
    def test_pvs_and_killers_match_original_scores(self):
        rng = random.Random(712)
        positions = [Board.from_moves([(7, 7), (7, 8), (8, 8)])]
        for _ in range(3):
            board = Board()
            for _ in range(6):
                board.place(*rng.choice(generate_moves(board, radius=1)))
            positions.append(board)
        for board in positions:
            for depth in (1, 2, 3):
                baseline = alpha_beta_move(board, depth, radius=1, use_tt=False)
                for options in (SearchOptions(use_pvs=True),
                                SearchOptions(use_pvs=True, use_killers=True)):
                    with self.subTest(moves=board.moves, depth=depth,
                                      pvs=options.use_pvs, killers=options.use_killers):
                        result = alpha_beta_move(
                            board, depth, radius=1, use_tt=False, options=options)
                        self.assertEqual(result[1], baseline[1])

    def test_root_defense_is_ordering_not_a_forced_draw_claim(self):
        board = make_position(
            [(7, 5), (7, 6), (5, 7), (6, 7)],
            [(0, 0), (0, 14), (14, 0)],
        )
        stats = {"nodes": 0, "cutoffs": 0}
        options = SearchOptions(defense_vct_depth=2, defense_vct_budget=10000)
        move, score, _, _ = alpha_beta_move(
            board, 1, radius=1, stats=stats, options=options)
        self.assertEqual(move, (7, 7))
        self.assertLess(score, WIN_SCORE)
        self.assertEqual(stats["defense_status"], "forced_defense")
        self.assertEqual(stats["defense_hits"], 1)

    def test_quiescence_resolves_leaf_win_without_calling_nn(self):
        board = make_position(
            [(7, 3), (7, 4), (7, 5), (7, 6)],
            [(0, 0), (0, 14), (14, 0), (14, 14)],
        )

        class Model:
            def value(self, board, player):
                raise AssertionError("非安静叶子不应调用 NN")

        stats = {"nodes": 0, "cutoffs": 0}
        score = alpha_beta(
            board, 0, stats=stats, radius=1,
            context=_SearchContext(
                SearchOptions(qsearch_depth=1, use_nn_eval=True, nn_model=Model()), stats))
        self.assertGreaterEqual(score, WIN_SCORE)
        self.assertEqual(stats.get("nn_eval_attempts", 0), 0)
        self.assertEqual(len(board.moves), 8)

    def test_lmr_is_optional_and_restores_state(self):
        board = Board.from_moves([(7, 7), (7, 8), (8, 8), (6, 7), (8, 9), (9, 7)])
        initial_hash = board.zobrist_hash
        stats = {"nodes": 0, "cutoffs": 0}
        score = alpha_beta(
            board, 3, stats=stats, radius=1, pv_node=False,
            context=_SearchContext(
                SearchOptions(use_pvs=True, use_killers=True, use_lmr=True), stats))
        self.assertNotEqual(score, -float("inf"))
        self.assertGreater(stats.get("lmr_reductions", 0), 0)
        self.assertEqual(board.zobrist_hash, initial_hash)
        self.assertEqual(len(board.moves), 6)

    def test_quiescence_budget_has_complete_fallbacks(self):
        board = Board.from_moves([(7, 7), (7, 8), (8, 8)])
        stats = {"nodes": 0, "cutoffs": 0}
        move, _, _, _ = alpha_beta_move(
            board, 2, radius=1, stats=stats,
            options=SearchOptions(qsearch_depth=1, qsearch_budget=1))
        self.assertTrue(board.is_empty(*move))
        self.assertEqual(stats["qsearch_fallbacks"], 1)
        stats = {"nodes": 0, "cutoffs": 0}
        move, _, completed, _, _, _ = iterative_deepening_move(
            board, 2, 2.0, radius=1, stats=stats,
            options=SearchOptions(qsearch_depth=1, qsearch_budget=1))
        self.assertTrue(board.is_empty(*move))
        self.assertEqual(completed, 0)
        self.assertEqual(len(board.moves), 3)

    def test_invalid_advanced_options(self):
        with self.assertRaises(ValueError):
            alpha_beta_move(Board(), 1, options=SearchOptions(qsearch_depth=-1))
        with self.assertRaises(ValueError):
            iterative_deepening_move(Board(), 1, 1, options=SearchOptions(nn_eval_calls=-1))


class TestRootPolicy(unittest.TestCase):
    class Model:
        def __init__(self, result=None):
            self.calls = 0
            self.result = result

        def policy(self, board, moves):
            self.calls += 1
            if isinstance(self.result, Exception):
                raise self.result
            if self.result is not None:
                return self.result
            return {move: float(i) for i, move in enumerate(moves)}

    def test_policy_preserves_candidates_and_only_runs_at_root(self):
        board = Board.from_moves([(7, 7), (7, 8), (8, 8)])
        baseline = ordered_moves(board, radius=1)
        model = self.Model()
        stats = {"nodes": 0, "cutoffs": 0}
        options = SearchOptions(nn_model=model, use_nn_prior=True)
        context = _SearchContext(options, stats)
        ranked = ordered_moves(board, radius=1, context=context, root=True)
        self.assertEqual(set(ranked), set(baseline))
        quiet = [move for move, level in _ordered_move_entries(board, radius=1)
                 if level == 0]
        expected = max(quiet, key=generate_moves(board, radius=1).index)
        self.assertEqual(next(move for move in ranked if move in quiet), expected)
        self.assertEqual(model.calls, 1)
        model.calls = 0
        stats = {"nodes": 0, "cutoffs": 0}
        alpha_beta_move(board, 2, radius=1, options=options, stats=stats)
        self.assertEqual(model.calls, 1)
        self.assertEqual(stats["nn_policy_calls"], 1)

    def test_iterative_deepening_caches_root_policy(self):
        board = Board.from_moves([(7, 7), (7, 8), (8, 8)])
        model = self.Model()
        stats = {"nodes": 0, "cutoffs": 0}
        move, _, completed, _, _, _ = iterative_deepening_move(
            board, 3, 5.0, radius=1, stats=stats,
            options=SearchOptions(nn_model=model, use_nn_prior=True))
        self.assertEqual(completed, 3)
        self.assertTrue(board.is_empty(*move))
        self.assertEqual(model.calls, 1)
        self.assertGreaterEqual(stats["nn_policy_cache_hits"], 2)

    def test_direct_win_and_mandatory_block_bypass_policy(self):
        positions = [
            make_position([(7, 3), (7, 4), (7, 5), (7, 6)],
                          [(0, 0), (0, 14), (14, 0), (14, 14)]),
            make_position([(7, 8), (0, 0), (0, 14), (14, 0)],
                          [(7, 4), (7, 5), (7, 6), (7, 7)]),
        ]
        for board in positions:
            model = self.Model()
            ordered_moves(board, radius=1, root=True, context=_SearchContext(
                SearchOptions(nn_model=model, use_nn_prior=True)))
            self.assertEqual(model.calls, 0)

    def test_invalid_policy_falls_back_without_mutation(self):
        board = Board.from_moves([(7, 7), (7, 8), (8, 8)])
        initial_hash = board.zobrist_hash
        for result in (RuntimeError("missing"), {move: float("nan")
                                               for move in generate_moves(board, 1)}):
            model = self.Model(result)
            stats = {"nodes": 0, "cutoffs": 0}
            move, _, _, _ = alpha_beta_move(
                board, 1, radius=1, stats=stats,
                options=SearchOptions(nn_model=model, use_nn_prior=True))
            self.assertTrue(board.is_empty(*move))
            self.assertEqual(stats["nn_policy_failures"], 1)
            self.assertEqual(board.zobrist_hash, initial_hash)


class TestIterativeDeepening(unittest.TestCase):
    def test_completes_all_depths_with_generous_limit(self):
        board = make_position([(7, 7), (8, 8)], [(7, 8)])
        expected = alpha_beta_move(board, 2, radius=1)
        move, score, completed, nodes, cutoffs, elapsed = iterative_deepening_move(
            board, 2, 10.0, radius=1)
        self.assertEqual((move, score), expected[:2])
        self.assertEqual(completed, 2)
        self.assertGreaterEqual(nodes, expected[2])
        self.assertGreaterEqual(cutoffs, expected[3])
        self.assertGreater(elapsed, 0)

    def test_timeout_returns_legal_move_and_restores_board(self):
        board = Board()
        board.place(7, 7)
        grid = [row[:] for row in board.grid]
        moves = board.moves[:]
        initial_hash = board.zobrist_hash
        move, _, completed, _, _, elapsed = iterative_deepening_move(
            board, 4, 0.05)
        self.assertTrue(board.is_empty(*move))
        self.assertLess(completed, 4)
        self.assertLess(elapsed, 1.0)
        self.assertEqual(board.grid, grid)
        self.assertEqual(board.moves, moves)
        self.assertEqual(board.current_player, WHITE)
        self.assertEqual(board.zobrist_hash, initial_hash)

    def test_timeout_fallback_blocks_open_three(self):
        board = Board.from_moves([
            (5, 7), (6, 7), (6, 6), (7, 5), (6, 8),
            (7, 10), (7, 7), (8, 6), (8, 8),
        ])
        grid = [row[:] for row in board.grid]
        initial_hash = board.zobrist_hash
        move, _, completed, _, _, _ = iterative_deepening_move(
            board, 5, 0.000001, vcf_depth=6, vct_depth=3, vct_budget=15000)
        self.assertIn(move, {(5, 5), (9, 9)})
        self.assertEqual(completed, 0)
        self.assertNotEqual(move, (7, 6))
        self.assertEqual(board.grid, grid)
        self.assertEqual(board.zobrist_hash, initial_hash)

    def test_immediate_win_stops_after_first_depth(self):
        board = make_position(
            [(7, 3), (7, 4), (7, 5), (7, 6)],
            [(0, 0), (0, 14), (14, 0), (14, 14)],
        )
        move, score, completed, _, _, _ = iterative_deepening_move(board, 4, 10.0)
        self.assertEqual(completed, 1)
        self.assertGreaterEqual(score, WIN_SCORE)
        board.place(*move)
        self.assertEqual(board.winner, BLACK)

    def test_game_over_returns_no_move(self):
        board = Board(size=1)
        board.place(0, 0)
        self.assertEqual(iterative_deepening_move(board, 2, 1.0),
                         (None, 0, 0, 0, 0, 0.0))

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            iterative_deepening_move(Board(), 0, 1.0)
        with self.assertRaises(ValueError):
            iterative_deepening_move(Board(), 2, 0)


if __name__ == "__main__":
    unittest.main()
