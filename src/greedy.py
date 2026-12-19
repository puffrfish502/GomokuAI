import random

from src.evaluate import evaluate


def _ranked_greedy_moves(board, stop_at_win):
    if board.game_over:
        return []
    center = board.size // 2
    if not board.moves:
        return [(center, center)]

    player = board.current_player
    winning = []
    scored = []
    for r in range(board.size):
        for c in range(board.size):
            if (not board.is_empty(r, c) or
                    board.forbidden_reason(r, c, player)):
                continue
            board.place(r, c)
            try:
                distance = abs(r - center) + abs(c - center)
                if board.winner == player:
                    if stop_at_win:
                        return [(r, c)]
                    key = (float("inf"), -distance, -r, -c)
                    winning.append((key, (r, c)))
                else:
                    key = (evaluate(board, player), -distance, -r, -c)
                    scored.append((key, (r, c)))
            finally:
                board.undo()
    ranked = winning if winning else scored
    ranked.sort(reverse=True)
    return [move for _, move in ranked]


def greedy_move(board):
    moves = _ranked_greedy_moves(board, stop_at_win=True)
    return moves[0] if moves else None


def novice_move(board, rng=None):
    moves = _ranked_greedy_moves(board, stop_at_win=False)
    if not moves:
        return None
    if len(moves) == 1:
        return moves[0]
    rng = rng or random.Random()
    roll = rng.random()
    index = 0 if roll < 0.70 else 1 if roll < 0.90 else 2
    return moves[min(index, len(moves) - 1)]
