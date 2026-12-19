from dataclasses import dataclass

from src.board import Board, compute_zobrist_hash, opponent


@dataclass(frozen=True)
class TacticalResult:
    status: str
    player: int
    move: tuple | None = None
    nodes: int = 0
    defense_moves: tuple = ()


class _TurnBoard(Board):
    def __init__(self, board, player):
        self.size = board.size
        self.forbidden = board.forbidden
        self.grid = [row[:] for row in board.grid]
        self.moves = board.moves[:]
        self.winner = board.winner
        self._evaluation_cache = None
        self._zobrist = board._zobrist
        self._initial_ply = len(self.moves)
        self._initial_player = player
        self.zobrist_hash = compute_zobrist_hash(self)

    @property
    def current_player(self):
        if (len(self.moves) - self._initial_ply) % 2 == 0:
            return self._initial_player
        return opponent(self._initial_player)


def _attack(board, kind, depth, budget, radius, deadline):
    from src.search import vcf_move, vct_move

    if kind == "vcf":
        move, nodes = vcf_move(board, depth, radius, deadline)
        return move, nodes, False
    stats = {}
    move, nodes = vct_move(board, depth, budget, radius, deadline, stats)
    return move, nodes, stats.get("vct_budget_exhausted", False)


def defensive_tactic(board, kind="vct", depth=3, budget=15000,
                     radius=2, deadline=None):
    from src.search import _check_timeout, ordered_moves

    if kind not in ("vcf", "vct"):
        raise ValueError("战术类型必须是 vcf 或 vct")
    if depth < 1:
        raise ValueError("防守算杀深度必须至少为 1")
    if budget < 1:
        raise ValueError("防守算杀节点预算必须至少为 1")
    defender = board.current_player
    attacker = opponent(defender)
    if board.game_over:
        return TacticalResult("unknown", defender)
    _check_timeout(deadline)

    attack_board = _TurnBoard(board, attacker)
    threat, used, exhausted = _attack(
        attack_board, kind, depth, budget, radius, deadline)
    total_nodes = used
    remaining = budget - used
    if exhausted:
        return TacticalResult("unknown", defender, nodes=total_nodes)
    if threat is None:
        return TacticalResult("unknown", defender, nodes=total_nodes)

    for move in ordered_moves(board, radius, deadline):
        _check_timeout(deadline)
        if kind == "vct" and remaining < 1:
            return TacticalResult("unknown", defender, move=threat, nodes=total_nodes)
        board.place(*move)
        try:
            reply, used, exhausted = _attack(
                board, kind, depth, remaining, radius, deadline)
        finally:
            board.undo()
        total_nodes += used
        remaining -= used
        if exhausted:
            return TacticalResult("unknown", defender, move=threat, nodes=total_nodes)
        if reply is None:
            return TacticalResult(
                "forced_defense", defender, move=move, nodes=total_nodes,
                defense_moves=(move,))
    return TacticalResult("forced_win", attacker, move=threat, nodes=total_nodes)
