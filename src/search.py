from dataclasses import dataclass, field, replace
from time import perf_counter

from src.board import DIRECTIONS, EMPTY, opponent
from src.evaluate import SCORES, WIN_SCORE, evaluate
from src.evaluators import HandEval, MixedEval


@dataclass
class SearchOptions:
    evaluator: object = field(default_factory=HandEval)
    defense_vcf_depth: int = 0
    defense_vct_depth: int = 0
    defense_vct_budget: int = 15000
    use_pvs: bool = False
    use_killers: bool = False
    use_lmr: bool = False
    qsearch_depth: int = 0
    qsearch_budget: int = 2000
    nn_model: object = None
    use_nn_prior: bool = False
    use_nn_eval: bool = False
    nn_weight: float = 0.25
    nn_eval_calls: int = 64


class _SearchContext:
    def __init__(self, options=None, stats=None, in_iterative=False):
        self.options = options or SearchOptions()
        self.stats = stats
        self.in_iterative = in_iterative
        self.killers = {}
        self.history = {}
        self.root_policy = None
        self.root_policy_key = None
        self.defense_checked = False
        self.leaf_evaluator = None
        if self.options.use_nn_eval:
            self.leaf_evaluator = MixedEval(
                self.options.nn_model, self.options.nn_weight)

    def count(self, key, amount=1):
        if self.stats is not None:
            self.stats[key] = self.stats.get(key, 0) + amount


def _validate_options(options):
    if options.defense_vcf_depth < 0 or options.defense_vct_depth < 0:
        raise ValueError("防守算杀深度不能小于 0")
    if options.defense_vct_budget < 1 or options.qsearch_budget < 1:
        raise ValueError("搜索节点预算必须至少为 1")
    if options.qsearch_depth < 0:
        raise ValueError("静态搜索深度不能小于 0")
    if options.nn_eval_calls < 0:
        raise ValueError("NN 评估调用上限不能小于 0")


class SearchTimeout(Exception):
    pass


class QuiescenceBudgetExhausted(SearchTimeout):
    pass


def _check_timeout(deadline):
    if deadline is not None and perf_counter() >= deadline:
        raise SearchTimeout


def generate_moves(board, radius=2, player=None):
    player = board.current_player if player is None else player
    if not board.moves:
        center = board.size // 2
        return [(center, center)]

    moves = set()
    for sr, sc in board.moves:
        for r in range(max(0, sr - radius), min(board.size, sr + radius + 1)):
            for c in range(max(0, sc - radius), min(board.size, sc + radius + 1)):
                if (board.is_empty(r, c) and
                        not board.forbidden_reason(r, c, player)):
                    moves.add((r, c))
    center = board.size // 2
    return sorted(moves, key=lambda move: (
        abs(move[0] - center) + abs(move[1] - center), move[0], move[1]))


def immediate_winning_moves(board, player, radius=2):
    return [move for move in generate_moves(board, radius, player)
            if board.would_win(*move, player)]


def open_three_blocks(board, radius=2, deadline=None):
    defender = board.current_player
    attacker = opponent(defender)
    blocks = []
    for r, c in generate_moves(board, radius, attacker):
        _check_timeout(deadline)
        if board.forbidden_reason(r, c, defender):
            continue
        board.grid[r][c] = attacker
        try:
            if board._is_winning_move(r, c, attacker):
                continue
            wins = sum(board.would_win(rr, cc, attacker)
                       for rr, cc in _line_neighbors(board, (r, c)))
            if wins >= 2:
                blocks.append((r, c))
        finally:
            board.grid[r][c] = EMPTY
    return blocks


def mandatory_blocks(board, radius=2, deadline=None):
    player = board.current_player
    blocks = [move for move in immediate_winning_moves(
        board, opponent(player), radius)
        if not board.forbidden_reason(*move, player)]
    direct = set(blocks)
    return blocks + [move for move in open_three_blocks(board, radius, deadline)
                     if move not in direct]


def vcf_move(board, max_depth=6, radius=2, deadline=None):
    if max_depth < 1:
        raise ValueError("VCF 深度必须至少为 1")
    if board.game_over:
        return None, 0
    _check_timeout(deadline)
    stats = {"nodes": 0}
    attacker = board.current_player
    direct_wins = immediate_winning_moves(board, attacker, radius)
    if direct_wins:
        return direct_wins[0], 0
    for move in generate_moves(board, radius):
        _check_timeout(deadline)
        board.place(*move)
        stats["nodes"] += 1
        try:
            if _vcf_defender_turn(board, attacker, max_depth, radius, deadline, stats):
                return move, stats["nodes"]
        finally:
            board.undo()
    return None, stats["nodes"]


def _vcf_attacker_turn(board, attacker, remaining, radius, deadline, stats):
    _check_timeout(deadline)
    if remaining < 1 or board.game_over:
        return False
    direct_wins = immediate_winning_moves(board, attacker, radius)
    if direct_wins:
        return True
    defender = opponent(attacker)
    if immediate_winning_moves(board, defender, radius):
        return False

    for move in generate_moves(board, radius):
        _check_timeout(deadline)
        board.place(*move)
        stats["nodes"] += 1
        try:
            if _vcf_defender_turn(board, attacker, remaining, radius, deadline, stats):
                return True
        finally:
            board.undo()
    return False


def _vcf_defender_turn(board, attacker, remaining, radius, deadline, stats):
    if board.winner == attacker:
        return True
    if board.game_over or remaining < 1:
        return False
    _check_timeout(deadline)
    defender = opponent(attacker)
    if immediate_winning_moves(board, defender, radius):
        return False
    threats = immediate_winning_moves(board, attacker, radius)
    if len(threats) >= 2:
        return True
    if not threats or remaining == 1:
        return False

    block = threats[0]
    if board.forbidden_reason(*block, defender):
        return True
    board.place(*block)
    stats["nodes"] += 1
    try:
        return _vcf_attacker_turn(
            board, attacker, remaining - 1, radius, deadline, stats)
    finally:
        board.undo()


class _VCTBudgetExhausted(Exception):
    pass


def _vct_simulate(state):
    if state["nodes"] >= state["budget"]:
        raise _VCTBudgetExhausted
    state["nodes"] += 1


def _vct_place(board, move, state):
    _vct_simulate(state)
    board.place(*move)


def _vct_threat_moves(board, attacker, radius, deadline, state):
    fours = []
    threes = []
    for move in generate_moves(board, radius):
        _check_timeout(deadline)
        _vct_place(board, move, state)
        try:
            if board.winner == attacker or immediate_winning_moves(board, attacker, radius):
                fours.append(move)
            elif _can_make_double_threat(
                    board, attacker, move, radius, deadline,
                    lambda: _vct_simulate(state)):
                threes.append(move)
        finally:
            board.undo()
    return fours + threes


def vct_move(board, max_depth=4, node_budget=20000, radius=2, deadline=None, stats=None):
    if max_depth < 1:
        raise ValueError("VCT 深度必须至少为 1")
    if node_budget < 1:
        raise ValueError("VCT 节点预算必须至少为 1")
    if board.game_over:
        return None, 0
    _check_timeout(deadline)
    attacker = board.current_player
    state = {"nodes": 0, "budget": node_budget}
    move = None
    exhausted = False
    try:
        direct_wins = immediate_winning_moves(board, attacker, radius)
        if direct_wins:
            move = direct_wins[0]
        else:
            for candidate in _vct_threat_moves(board, attacker, radius, deadline, state):
                _check_timeout(deadline)
                _vct_place(board, candidate, state)
                try:
                    if _vct_defender_turn(
                            board, attacker, max_depth, radius, deadline, state):
                        move = candidate
                        break
                finally:
                    board.undo()
    except _VCTBudgetExhausted:
        exhausted = True
    if stats is not None:
        stats["vct_nodes"] = stats.get("vct_nodes", 0) + state["nodes"]
        stats["vct_hits"] = stats.get("vct_hits", 0) + int(move is not None)
        stats["vct_budget_exhausted"] = (
            stats.get("vct_budget_exhausted", False) or exhausted)
    return move, state["nodes"]


def _vct_attacker_turn(board, attacker, remaining, radius, deadline, state):
    _check_timeout(deadline)
    if remaining < 1 or board.game_over:
        return False
    direct_wins = immediate_winning_moves(board, attacker, radius)
    if direct_wins:
        return True
    defender = opponent(attacker)
    if immediate_winning_moves(board, defender, radius):
        return False

    for move in _vct_threat_moves(board, attacker, radius, deadline, state):
        _check_timeout(deadline)
        _vct_place(board, move, state)
        try:
            if _vct_defender_turn(board, attacker, remaining, radius, deadline, state):
                return True
        finally:
            board.undo()
    return False


def _vct_defender_turn(board, attacker, remaining, radius, deadline, state):
    _check_timeout(deadline)
    if board.winner == attacker:
        return True
    if board.game_over or remaining < 1:
        return False
    defender = opponent(attacker)
    if immediate_winning_moves(board, defender, radius):
        return False
    threats = immediate_winning_moves(board, attacker, radius)
    if len(threats) >= 2:
        return True
    if threats:
        if remaining == 1:
            return False
        if board.forbidden_reason(*threats[0], defender):
            return True
        _vct_place(board, threats[0], state)
        try:
            return _vct_attacker_turn(
                board, attacker, remaining - 1, radius, deadline, state)
        finally:
            board.undo()
    if remaining < 2:
        return False
    if not _can_make_double_threat(
            board, attacker, radius=radius, deadline=deadline,
            on_simulation=lambda: _vct_simulate(state)):
        return False

    for move in generate_moves(board, radius):
        _check_timeout(deadline)
        _vct_place(board, move, state)
        try:
            if board.winner == defender:
                return False
            if immediate_winning_moves(board, defender, radius):
                if not _vct_attacker_turn(
                        board, attacker, remaining - 1, radius, deadline, state):
                    return False
            elif _can_make_double_threat(
                    board, attacker, radius=radius, deadline=deadline,
                    on_simulation=lambda: _vct_simulate(state)):
                continue
            elif not _vct_attacker_turn(
                    board, attacker, remaining - 1, radius, deadline, state):
                return False
        finally:
            board.undo()
    return True


def minimax(board, depth, stats=None, radius=2):
    if stats is not None:
        stats["nodes"] += 1
    if board.winner != EMPTY:
        return -WIN_SCORE - depth
    if board.is_draw:
        return 0
    if depth == 0:
        return evaluate(board, board.current_player)

    moves = generate_moves(board, radius)
    if not moves:
        return evaluate(board, board.current_player)
    best = -float("inf")
    for r, c in moves:
        board.place(r, c)
        score = -minimax(board, depth - 1, stats, radius)
        board.undo()
        best = max(best, score)
    return best


def minimax_move(board, depth, radius=2):
    if depth < 1:
        raise ValueError("搜索深度必须至少为 1")
    if board.game_over:
        return None, 0, 0

    stats = {"nodes": 1}
    best_move = None
    best_score = -float("inf")
    for r, c in generate_moves(board, radius):
        board.place(r, c)
        score = -minimax(board, depth - 1, stats, radius)
        board.undo()
        if score > best_score:
            best_score = score
            best_move = (r, c)
    return best_move, best_score, stats["nodes"]


def _line_neighbors(board, origin):
    r, c = origin
    moves = set()
    for dr, dc in DIRECTIONS:
        for distance in range(-4, 5):
            if distance == 0:
                continue
            rr, cc = r + dr * distance, c + dc * distance
            if board.is_empty(rr, cc):
                moves.add((rr, cc))
    return sorted(moves)


def _can_make_double_threat(board, player, origin=None, radius=2, deadline=None,
                            on_simulation=None):
    moves = (generate_moves(board, radius, player) if origin is None else
             [move for move in _line_neighbors(board, origin)
              if not board.forbidden_reason(*move, player)])
    for r, c in moves:
        _check_timeout(deadline)
        if on_simulation is not None:
            on_simulation()
        # 同一方连续虚拟落子只用于连五判断，不更新历史、哈希或评估缓存。
        board.grid[r][c] = player
        try:
            if board._is_winning_move(r, c, player):
                return True
            winning_cells = (set(generate_moves(board, radius, player)) |
                             {move for move in _line_neighbors(board, (r, c))
                              if not board.forbidden_reason(*move, player)})
            wins = sum(board.would_win(rr, cc, player) for rr, cc in winning_cells)
            if wins >= 2:
                return True
        finally:
            board.grid[r][c] = EMPTY
    return False


def _root_policy(board, moves, context, deadline):
    options = context.options
    if not options.use_nn_prior or options.nn_model is None:
        return {}
    if context.root_policy_key == board.zobrist_hash:
        context.count("nn_policy_cache_hits")
        return context.root_policy
    if deadline is not None and perf_counter() >= deadline:
        return {}
    _check_timeout(deadline)
    try:
        context.count("nn_policy_calls")
        raw = options.nn_model.policy(board, moves)
        if not isinstance(raw, dict):
            raise ValueError("NN Policy 必须返回坐标到分数的字典")
        prior = {}
        for move in moves:
            value = float(raw.get(move, 0.0))
            if value != value or value in (float("inf"), float("-inf")):
                raise ValueError("NN Policy 包含非有限数")
            prior[move] = value
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
        context.count("nn_policy_failures")
        context.root_policy = {}
        context.root_policy_key = board.zobrist_hash
        if context.stats is not None:
            context.stats["nn_last_error"] = str(exc)
        return {}
    _check_timeout(deadline)
    context.root_policy = prior
    context.root_policy_key = board.zobrist_hash
    return prior


def _ordered_move_entries(board, radius=2, deadline=None, preferred=None,
                          context=None, ply=0, defense_moves=(), root=False):
    _check_timeout(deadline)
    context = context or _SearchContext()
    player = board.current_player
    winning = immediate_winning_moves(board, player, radius)
    if winning:
        return [(move, 4) for move in winning]
    direct_blocks = [move for move in immediate_winning_moves(
        board, opponent(player), radius)
        if not board.forbidden_reason(*move, player)]
    if direct_blocks:
        return [(move, 4) for move in direct_blocks]

    three_blocks = set(open_three_blocks(board, radius, deadline))
    moves = generate_moves(board, radius)
    base = context.options.evaluator.score(board, player)
    killers = context.killers.get(ply, ()) if context.options.use_killers else ()
    defense = set(defense_moves)
    prior = _root_policy(board, moves, context, deadline) if root else {}
    scored = []
    for move in moves:
        _check_timeout(deadline)
        board.place(*move)
        try:
            gain = context.options.evaluator.score(board, player) - base
            if immediate_winning_moves(board, player, radius):
                threat_level = 3
            elif move in three_blocks:
                threat_level = 2
            elif (gain >= SCORES["open_three"] and
                  _can_make_double_threat(board, player, move, radius, deadline)):
                threat_level = 1
            else:
                threat_level = 0
            scored.append((threat_level, gain, move))
        finally:
            board.undo()
    scored.sort(key=lambda item: (
        item[0], item[2] in defense, item[2] == preferred,
        item[2] in killers if item[0] == 0 else False,
        context.history.get((player, item[2]), 0) if item[0] == 0 else 0,
        prior.get(item[2], 0.0) if item[0] == 0 else 0.0,
        item[1]), reverse=True)
    return [(move, level) for level, _, move in scored]


def ordered_moves(board, radius=2, deadline=None, preferred=None,
                  context=None, ply=0, defense_moves=(), root=False):
    return [move for move, _ in _ordered_move_entries(
        board, radius, deadline, preferred, context, ply, defense_moves, root)]


def _quiet_score(board, player, context):
    evaluator = context.leaf_evaluator
    options = context.options
    if evaluator is None or context.stats is None:
        if evaluator is not None and options.nn_eval_calls > 0:
            return evaluator.score(board, player)
        return context.options.evaluator.score(board, player)
    used = context.stats.get("nn_eval_attempts", 0)
    if used >= options.nn_eval_calls:
        return context.options.evaluator.score(board, player)
    context.stats["nn_eval_attempts"] = used + 1
    score = evaluator.score(board, player)
    context.stats["nn_eval_calls"] = evaluator.nn_calls
    context.stats["nn_eval_failures"] = evaluator.nn_failures
    return score


def _quiescence_moves(board, radius, deadline):
    wins = immediate_winning_moves(board, board.current_player, radius)
    if wins:
        return wins, False
    blocks = [move for move in immediate_winning_moves(
        board, opponent(board.current_player), radius)
        if not board.forbidden_reason(*move, board.current_player)]
    if blocks:
        return blocks, False
    fours = []
    player = board.current_player
    for move in generate_moves(board, radius):
        _check_timeout(deadline)
        board.place(*move)
        try:
            if immediate_winning_moves(board, player, radius):
                fours.append(move)
        finally:
            board.undo()
    return fours, not fours


def _quiescence(board, depth, alpha, beta, radius, deadline, context):
    _check_timeout(deadline)
    context.count("qsearch_nodes")
    if context.stats is not None:
        used = context.stats.get("qsearch_nodes", 0)
        if used > context.options.qsearch_budget:
            raise QuiescenceBudgetExhausted
    if board.winner != EMPTY:
        return -WIN_SCORE - depth
    if board.is_draw:
        return 0
    player = board.current_player
    hand_score = context.options.evaluator.score(board, player)
    moves, quiet = _quiescence_moves(board, radius, deadline)
    if quiet:
        return _quiet_score(board, player, context)
    if depth <= 0:
        return hand_score
    best = -float("inf")
    for move in moves:
        _check_timeout(deadline)
        board.place(*move)
        try:
            score = -_quiescence(
                board, depth - 1, -beta, -alpha, radius, deadline, context)
        finally:
            board.undo()
        best = max(best, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            context.count("qsearch_cutoffs")
            break
    return best


def _record_quiet_cutoff(context, ply, player, move, depth):
    if not context.options.use_killers:
        return
    killers = context.killers.setdefault(ply, [])
    if move not in killers:
        killers.insert(0, move)
        del killers[2:]
    key = (player, move)
    context.history[key] = context.history.get(key, 0) + depth * depth
    context.count("killer_history_updates")


def alpha_beta(board, depth, alpha=-float("inf"), beta=float("inf"), stats=None, radius=2,
               deadline=None, table=None, context=None, ply=0, pv_node=True):
    _check_timeout(deadline)
    context = context or _SearchContext(stats=stats)
    if stats is not None:
        stats["nodes"] += 1
        for key in ("tt_hits", "tt_cutoffs", "tt_stores", "tt_ordering"):
            stats.setdefault(key, 0)
    if board.winner != EMPTY:
        return -WIN_SCORE - depth
    if board.is_draw:
        return 0
    if depth == 0:
        if context.options.qsearch_depth:
            return _quiescence(board, context.options.qsearch_depth, alpha, beta,
                               radius, deadline, context)
        return context.options.evaluator.score(board, board.current_player)

    key = board.zobrist_hash
    original_alpha, original_beta = alpha, beta
    entry = table.get(key) if table is not None else None
    preferred = entry[3] if entry is not None else None
    if stats is not None and preferred is not None:
        stats["tt_ordering"] += 1
    if entry is not None and entry[0] >= depth:
        _, stored_score, flag, _ = entry
        if stats is not None:
            stats["tt_hits"] += 1
        if flag == "exact":
            return stored_score
        if flag == "lower":
            alpha = max(alpha, stored_score)
        else:
            beta = min(beta, stored_score)
        if alpha >= beta:
            if stats is not None:
                stats["tt_cutoffs"] += 1
            return stored_score

    entries = _ordered_move_entries(
        board, radius, deadline, preferred, context, ply)
    if not entries:
        return context.options.evaluator.score(board, board.current_player)
    best = -float("inf")
    best_move = None
    for index, (move, threat_level) in enumerate(entries):
        _check_timeout(deadline)
        killers = context.killers.get(ply, ())
        quiet = threat_level == 0 and move != preferred and move not in killers
        reduce_depth = (context.options.use_lmr and not pv_node and depth >= 3 and
                        index >= 3 and quiet)
        board.place(*move)
        try:
            if reduce_depth:
                score = -alpha_beta(
                    board, depth - 2, -alpha - 1, -alpha, stats, radius,
                    deadline, table, context, ply + 1, False)
                context.count("lmr_reductions")
                if score > alpha:
                    context.count("lmr_researches")
                    if context.options.use_pvs:
                        score = -alpha_beta(
                            board, depth - 1, -alpha - 1, -alpha, stats, radius,
                            deadline, table, context, ply + 1, False)
                    else:
                        score = -alpha_beta(
                            board, depth - 1, -beta, -alpha, stats, radius,
                            deadline, table, context, ply + 1, pv_node)
                if score > alpha and score < beta and context.options.use_pvs:
                    score = -alpha_beta(
                        board, depth - 1, -beta, -alpha, stats, radius,
                        deadline, table, context, ply + 1, True)
            elif index and context.options.use_pvs:
                score = -alpha_beta(
                    board, depth - 1, -alpha - 1, -alpha, stats, radius,
                    deadline, table, context, ply + 1, False)
                if score > alpha and score < beta:
                    context.count("pvs_researches")
                    score = -alpha_beta(
                        board, depth - 1, -beta, -alpha, stats, radius,
                        deadline, table, context, ply + 1, True)
            else:
                score = -alpha_beta(
                    board, depth - 1, -beta, -alpha, stats, radius,
                    deadline, table, context, ply + 1, pv_node and index == 0)
        finally:
            board.undo()
        if score > best:
            best, best_move = score, move
        alpha = max(alpha, score)
        if alpha >= beta:
            if stats is not None:
                stats["cutoffs"] += 1
                if index and context.options.use_pvs:
                    stats["pvs_cutoffs"] = stats.get("pvs_cutoffs", 0) + 1
            if quiet:
                _record_quiet_cutoff(context, ply, board.current_player, move, depth)
            break
    if table is not None:
        flag = ("upper" if best <= original_alpha else
                "lower" if best >= original_beta else "exact")
        table[key] = (depth, best, flag, best_move)
        if stats is not None:
            stats["tt_stores"] += 1
    return best


def alpha_beta_move(board, depth, radius=2, deadline=None, stats=None, vcf_depth=0,
                    table=None, use_tt=True, vct_depth=0, vct_budget=20000,
                    tactical_deadline=None, options=None, context=None):
    if depth < 1:
        raise ValueError("搜索深度必须至少为 1")
    if vcf_depth < 0:
        raise ValueError("VCF 深度不能小于 0")
    if vct_depth < 0:
        raise ValueError("VCT 深度不能小于 0")
    if vct_budget < 1:
        raise ValueError("VCT 节点预算必须至少为 1")
    if options is not None:
        _validate_options(options)
    if board.game_over:
        return None, 0, 0, 0

    if stats is None:
        stats = {"nodes": 1, "cutoffs": 0}
    else:
        stats["nodes"] += 1
    for key in ("tt_hits", "tt_cutoffs", "tt_stores", "tt_ordering"):
        stats.setdefault(key, 0)
    context = context or _SearchContext(options, stats)
    if options is not None and context.options is not options:
        raise ValueError("options 与已有搜索上下文不一致")
    if not use_tt:
        table = None
    elif table is None:
        table = {}
    tactical_limit = deadline if tactical_deadline is None else tactical_deadline
    try:
        if vcf_depth:
            move, nodes = vcf_move(board, vcf_depth, radius, tactical_limit)
            stats["nodes"] += nodes
            if move is not None:
                return move, WIN_SCORE, stats["nodes"], stats["cutoffs"]
        if vct_depth:
            move, nodes = vct_move(
                board, vct_depth, vct_budget, radius, tactical_limit, stats)
            stats["nodes"] += nodes
            if move is not None:
                return move, WIN_SCORE, stats["nodes"], stats["cutoffs"]
        defense_result = None
        if not context.defense_checked and context.options.defense_vct_depth:
            context.defense_checked = True
            from src.tactical import defensive_tactic
            defense_result = defensive_tactic(
                board, "vct", context.options.defense_vct_depth,
                context.options.defense_vct_budget, radius, tactical_limit)
        elif not context.defense_checked and context.options.defense_vcf_depth:
            context.defense_checked = True
            from src.tactical import defensive_tactic
            defense_result = defensive_tactic(
                board, "vcf", context.options.defense_vcf_depth,
                context.options.defense_vct_budget, radius, tactical_limit)
        if defense_result is not None:
            stats["nodes"] += defense_result.nodes
            stats["defense_status"] = defense_result.status
            stats["defense_nodes"] = stats.get("defense_nodes", 0) + defense_result.nodes
            if defense_result.status == "forced_defense":
                stats["defense_moves"] = defense_result.defense_moves
                context.count("defense_hits")
    except SearchTimeout:
        if (tactical_deadline is None or
                (deadline is not None and deadline <= tactical_deadline)):
            raise

    try:
        alpha = -float("inf")
        beta = float("inf")
        best_move = None
        best_score = -float("inf")
        key = board.zobrist_hash
        entry = table.get(key) if table is not None else None
        preferred = entry[3] if entry is not None else None
        if preferred is not None:
            stats["tt_ordering"] += 1
        defense_moves = stats.get("defense_moves", ())
        entries = _ordered_move_entries(
            board, radius, deadline, preferred, context, defense_moves=defense_moves,
            root=True)
        for index, (move, threat_level) in enumerate(entries):
            _check_timeout(deadline)
            board.place(*move)
            try:
                if index and context.options.use_pvs:
                    score = -alpha_beta(
                        board, depth - 1, -alpha - 1, -alpha, stats, radius,
                        deadline, table, context, 1, False)
                    if score > alpha:
                        context.count("pvs_researches")
                        score = -alpha_beta(
                            board, depth - 1, -beta, -alpha, stats, radius,
                            deadline, table, context, 1, True)
                else:
                    score = -alpha_beta(
                        board, depth - 1, -beta, -alpha, stats, radius,
                        deadline, table, context, 1, index == 0)
            finally:
                board.undo()
            if score > best_score:
                best_score = score
                best_move = move
            alpha = max(alpha, score)
        if table is not None:
            table[key] = (depth, best_score, "exact", best_move)
            stats["tt_stores"] += 1
        return best_move, best_score, stats["nodes"], stats["cutoffs"]
    except QuiescenceBudgetExhausted:
        if context.in_iterative:
            raise
        fallback = replace(context.options, qsearch_depth=0, use_nn_eval=False,
                           defense_vcf_depth=0, defense_vct_depth=0)
        stats["qsearch_fallbacks"] = stats.get("qsearch_fallbacks", 0) + 1
        return alpha_beta_move(
            board, depth, radius=radius, deadline=deadline, stats=stats,
            table=None, use_tt=use_tt, options=fallback)


def iterative_deepening_move(board, max_depth, time_limit, radius=2, vcf_depth=0,
                             use_tt=True, stats=None, vct_depth=0, vct_budget=20000,
                             options=None):
    if max_depth < 1:
        raise ValueError("搜索深度必须至少为 1")
    if time_limit <= 0:
        raise ValueError("时间上限必须大于 0")
    if vcf_depth < 0:
        raise ValueError("VCF 深度不能小于 0")
    if vct_depth < 0:
        raise ValueError("VCT 深度不能小于 0")
    if vct_budget < 1:
        raise ValueError("VCT 节点预算必须至少为 1")
    if options is not None:
        _validate_options(options)
    if board.game_over:
        return None, 0, 0, 0, 0, 0.0

    start = perf_counter()
    deadline = start + time_limit
    tactical_deadline = start + time_limit * 0.6
    if stats is None:
        stats = {"nodes": 0, "cutoffs": 0}
    for key in ("tt_hits", "tt_cutoffs", "tt_stores", "tt_ordering"):
        stats.setdefault(key, 0)
    context = _SearchContext(options, stats, in_iterative=True)
    table = {} if use_tt else None
    player = board.current_player
    best_move = generate_moves(board, radius)[0]
    tactical_fallback = (immediate_winning_moves(board, player, radius) or
                         mandatory_blocks(board, radius))
    if tactical_fallback:
        best_move = tactical_fallback[0]
    board.place(*best_move)
    try:
        best_score = context.options.evaluator.score(board, player)
    finally:
        board.undo()
    completed_depth = 0

    for depth in range(1, max_depth + 1):
        try:
            move, score, _, _ = alpha_beta_move(
                board, depth, radius, deadline=deadline, stats=stats,
                vcf_depth=vcf_depth if depth == 1 else 0,
                table=table, use_tt=use_tt,
                vct_depth=vct_depth if depth == 1 else 0,
                vct_budget=vct_budget,
                tactical_deadline=tactical_deadline if depth == 1 else None,
                context=context)
        except SearchTimeout:
            if completed_depth == 0 and not tactical_fallback:
                defense = next((move for move in stats.get("defense_moves", ())
                                if board.is_empty(*move)), None)
                if defense is not None:
                    best_move = defense
                    board.place(*best_move)
                    try:
                        best_score = context.options.evaluator.score(board, player)
                    finally:
                        board.undo()
            break
        best_move, best_score = move, score
        completed_depth = depth
        if best_score >= WIN_SCORE:
            break
    return (best_move, best_score, completed_depth, stats["nodes"],
            stats["cutoffs"], perf_counter() - start)

