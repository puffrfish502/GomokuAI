import argparse
import json
import random
from pathlib import Path
from time import perf_counter

from src.board import BLACK, EMPTY, WHITE, Board
from src.greedy import greedy_move
from src.search import SearchOptions, alpha_beta_move, iterative_deepening_move


def play_game(black, white, size=15, opening=0, rng=None, forbidden=False):
    board = Board(size=size, forbidden=forbidden)
    if opening and rng is None:
        raise ValueError("随机开局需要随机数生成器")
    center = size // 2
    for _ in range(opening):
        if board.game_over:
            break
        cells = [(r, c) for r in range(max(0, center - 2), min(size, center + 3))
                 for c in range(max(0, center - 2), min(size, center + 3))
                 if (board.is_empty(r, c) and
                     not board.forbidden_reason(r, c, board.current_player))]
        if not cells:
            break
        board.place(*rng.choice(cells))
    while not board.game_over:
        strategy = black if board.current_player == BLACK else white
        move = strategy(board)
        if move is None:
            raise RuntimeError("对局未结束时策略没有返回合法落点")
        board.place(*move)
    return board


def make_strategy(name, rng, depth, time_limit, radius, stats=None, options=None):
    def strategy(board):
        if name == "random":
            empties = [(r, c) for r in range(board.size) for c in range(board.size)
                       if (board.grid[r][c] == EMPTY and
                           not board.forbidden_reason(r, c, board.current_player))]
            return rng.choice(empties) if empties else None
        start = perf_counter()
        search_stats = {"nodes": 0, "cutoffs": 0}
        if name == "greedy":
            move = greedy_move(board)
            nodes, cutoffs = 0, 0
        elif time_limit is None:
            move, _, nodes, cutoffs = alpha_beta_move(
                board, depth, radius, stats=search_stats, options=options)
        else:
            move, _, completed, nodes, cutoffs, _ = iterative_deepening_move(
                board, depth, time_limit, radius, stats=search_stats, options=options)
            search_stats["completed_depth_sum"] = completed
        if stats is not None:
            stats["ai_moves"] += 1
            stats["ai_seconds"] += perf_counter() - start
            stats["nodes"] += nodes
            stats["cutoffs"] += cutoffs
            for key, value in search_stats.items():
                if key not in ("nodes", "cutoffs") and isinstance(value, (int, float)):
                    stats[key] = stats.get(key, 0) + value
        return move
    return strategy


def options_config(options):
    if options is None:
        return {"name": "legacy_default"}
    return {
        key: getattr(options, key) for key in (
            "defense_vcf_depth", "defense_vct_depth", "defense_vct_budget",
            "use_pvs", "use_killers", "use_lmr", "qsearch_depth", "qsearch_budget",
            "use_nn_prior", "use_nn_eval", "nn_weight", "nn_eval_calls")
    }


def run_matches(games, ai="alphabeta", opponent="random", depth=1,
                time_limit=None, radius=2, seed=2026, opening=0, options=None,
                forbidden=False):
    if games < 1:
        raise ValueError("比赛局数必须至少为 1")
    records = []
    start = perf_counter()
    for index in range(games):
        rng = random.Random(seed + index)
        stats = {"ai_moves": 0, "ai_seconds": 0.0, "nodes": 0, "cutoffs": 0}
        ai_strategy = make_strategy(ai, rng, depth, time_limit, radius, stats, options)
        opponent_strategy = make_strategy(opponent, rng, depth, time_limit, radius)
        ai_black = index % 2 == 0
        black = ai_strategy if ai_black else opponent_strategy
        white = opponent_strategy if ai_black else ai_strategy
        game_start = perf_counter()
        board = play_game(black, white, opening=opening, rng=rng, forbidden=forbidden)
        ai_color = BLACK if ai_black else WHITE
        if board.is_draw:
            outcome = "draw"
        elif board.winner == ai_color:
            outcome = "ai"
        else:
            outcome = "opponent"
        records.append({
            "game": index + 1,
            "seed": seed + index,
            "ai_color": "black" if ai_black else "white",
            "outcome": outcome,
            "winner": {EMPTY: None, BLACK: "black", WHITE: "white"}[board.winner],
            "plies": len(board.moves),
            "moves": board.moves,
            "seconds": perf_counter() - game_start,
            **stats,
        })
    summary = {
        "config": {
            "games": games,
            "ai": ai,
            "opponent": opponent,
            "depth": depth,
            "time_limit": time_limit,
            "radius": radius,
            "seed": seed,
            "opening": opening,
            "forbidden": forbidden,
            "search_options": options_config(options),
        },
        "ai_wins": sum(r["outcome"] == "ai" for r in records),
        "ai_losses": sum(r["outcome"] == "opponent" for r in records),
        "draws": sum(r["outcome"] == "draw" for r in records),
        "total_seconds": perf_counter() - start,
        "ai_seconds": sum(r["ai_seconds"] for r in records),
        "ai_moves": sum(r["ai_moves"] for r in records),
        "nodes": sum(r["nodes"] for r in records),
        "cutoffs": sum(r["cutoffs"] for r in records),
        "records": records,
    }
    metric_keys = set().union(*(record.keys() for record in records)) - {
        "game", "seed", "ai_color", "outcome", "winner", "plies", "moves", "seconds",
        "ai_moves", "ai_seconds", "nodes", "cutoffs",
    }
    for key in sorted(metric_keys):
        values = [record[key] for record in records if isinstance(record.get(key), (int, float))]
        if values:
            summary[key] = sum(values)
    if summary["ai_moves"]:
        summary["mean_completed_depth"] = summary.get("completed_depth_sum", 0) / summary["ai_moves"]
    return summary


def main():
    parser = argparse.ArgumentParser(description="GomokuAI 自对弈实验")
    parser.add_argument("--games", type=int, default=100, help="比赛局数，默认 100")
    parser.add_argument("--ai", choices=("greedy", "alphabeta", "random"), default="alphabeta")
    parser.add_argument("--opponent", choices=("greedy", "random"), default="random")
    parser.add_argument("--depth", type=int, default=1, help="Alpha-Beta 深度，默认 1")
    parser.add_argument("--time-limit", type=float, default=None, help="每步迭代加深时间上限（秒）")
    parser.add_argument("--radius", type=int, default=2, help="搜索邻域半径，默认 2")
    parser.add_argument("--seed", type=int, default=2026, help="首局随机种子，默认 2026")
    parser.add_argument("--opening", type=int, default=0,
                        help="在中央 5×5 区域随机落子的开局手数，默认 0")
    parser.add_argument("--forbidden", action="store_true",
                        help="启用黑棋三三、四四、长连禁手")
    parser.add_argument("--output", help="可选：将配置、汇总和全部对局写为 JSON")
    parser.add_argument("--defense-vcf-depth", type=int, default=0)
    parser.add_argument("--defense-vct-depth", type=int, default=0)
    parser.add_argument("--defense-vct-budget", type=int, default=15000)
    parser.add_argument("--pvs", action="store_true")
    parser.add_argument("--killers", action="store_true")
    parser.add_argument("--lmr", action="store_true")
    parser.add_argument("--qsearch-depth", type=int, default=0)
    parser.add_argument("--qsearch-budget", type=int, default=2000)
    parser.add_argument("--nn-model", default="models/tiny_policy_value.npz")
    parser.add_argument("--nn-prior", action="store_true")
    parser.add_argument("--nn-eval", action="store_true")
    parser.add_argument("--nn-weight", type=float, default=0.25)
    parser.add_argument("--nn-eval-calls", type=int, default=64)
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games 必须至少为 1")
    if args.depth < 1:
        parser.error("--depth 必须至少为 1")
    if args.radius < 0:
        parser.error("--radius 不能小于 0")
    if args.opening < 0:
        parser.error("--opening 不能小于 0")
    if args.time_limit is not None and args.time_limit <= 0:
        parser.error("--time-limit 必须大于 0")
    if args.defense_vcf_depth < 0 or args.defense_vct_depth < 0 or args.qsearch_depth < 0:
        parser.error("搜索深度不能小于 0")
    if args.defense_vct_budget < 1 or args.qsearch_budget < 1:
        parser.error("搜索节点预算必须至少为 1")
    if args.nn_eval_calls < 0 or args.nn_weight < 0:
        parser.error("NN 调用上限和权重无效")
    from src.cli import search_options_from_args
    options = search_options_from_args(args)

    result = run_matches(args.games, args.ai, args.opponent, args.depth,
                         args.time_limit, args.radius, args.seed, args.opening, options,
                         forbidden=args.forbidden)
    print(f"实验：{args.ai} vs {args.opponent}，共 {args.games} 局，"
          f"种子 {args.seed}，随机开局 {args.opening} 手，"
          f"{'黑棋禁手' if args.forbidden else '无禁手'}")
    print(f"AI 胜 / 负 / 平：{result['ai_wins']} / {result['ai_losses']} / {result['draws']}")
    print(f"AI 胜率：{result['ai_wins'] / args.games:.1%}")
    print(f"总耗时：{result['total_seconds']:.3f} 秒")
    if result["ai_moves"]:
        print(f"AI 平均每步：{result['ai_seconds'] / result['ai_moves']:.4f} 秒")
    if args.ai == "alphabeta":
        print(f"累计节点 / 剪枝：{result['nodes']} / {result['cutoffs']}")
        print(f"平均完成深度：{result.get('mean_completed_depth', 0):.2f}")
        if options.use_nn_prior or options.use_nn_eval:
            print(f"NN Policy / Eval 调用：{result.get('nn_policy_calls', 0)} / "
                  f"{result.get('nn_eval_attempts', 0)}；失败："
                  f"{result.get('nn_policy_failures', 0) + result.get('nn_eval_failures', 0)}")
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"完整记录：{output}")


if __name__ == "__main__":
    main()
