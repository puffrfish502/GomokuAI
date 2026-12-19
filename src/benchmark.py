import argparse
import json
import platform
import statistics
from pathlib import Path
from time import perf_counter

from src.board import Board
from src.nn import NNError, load_model_cached
from src.search import SearchOptions, alpha_beta_move
from src.tactical import defensive_tactic


def fixed_positions():
    positions = [
        Board.from_moves([(7, 7), (7, 8), (8, 8)]),
        Board.from_moves([(7, 7), (7, 9), (6, 8), (8, 8), (8, 9), (9, 9)]),
        Board.from_moves([(5, 7), (6, 7), (6, 6), (7, 5), (6, 8),
                          (7, 10), (7, 7), (8, 6), (8, 8)]),
        Board.from_moves([(6, 6), (6, 7), (7, 7), (7, 8), (8, 8), (5, 8),
                          (8, 6), (9, 7)]),
    ]
    return [board for board in positions if not board.game_over]


def option_variants(model):
    return {
        "alpha_beta": SearchOptions(),
        "pvs": SearchOptions(use_pvs=True),
        "pvs_killers": SearchOptions(use_pvs=True, use_killers=True),
        "lmr_experimental": SearchOptions(use_pvs=True, use_killers=True, use_lmr=True),
        "qsearch": SearchOptions(use_pvs=True, use_killers=True,
                                 qsearch_depth=1, qsearch_budget=500),
        "nn_prior": SearchOptions(use_pvs=True, use_killers=True,
                                  nn_model=model, use_nn_prior=model is not None),
        "nn_mixed_quiet": SearchOptions(
            use_pvs=True, use_killers=True, qsearch_depth=1, qsearch_budget=500,
            nn_model=model, use_nn_prior=model is not None,
            use_nn_eval=model is not None, nn_eval_calls=16),
    }


def run_search_benchmark(depth, repeats, model):
    results = {}
    for name, options in option_variants(model).items():
        records = []
        for position_index, original in enumerate(fixed_positions()):
            for repeat in range(repeats):
                board = Board.from_moves(original.moves)
                stats = {"nodes": 0, "cutoffs": 0}
                initial_hash = board.zobrist_hash
                start = perf_counter()
                move, score, nodes, cutoffs = alpha_beta_move(
                    board, depth, radius=1, stats=stats, options=options)
                elapsed = perf_counter() - start
                if board.zobrist_hash != initial_hash or board.moves != original.moves:
                    raise RuntimeError(f"{name} 搜索后棋盘状态未恢复")
                records.append({
                    "position": position_index, "repeat": repeat, "move": move,
                    "score": score, "nodes": nodes, "cutoffs": cutoffs,
                    "seconds": elapsed,
                    **{key: value for key, value in stats.items()
                       if isinstance(value, (int, float))},
                })
        results[name] = {
            "records": records,
            "median_seconds": statistics.median(r["seconds"] for r in records),
            "max_seconds": max(r["seconds"] for r in records),
            "median_nodes": statistics.median(r["nodes"] for r in records),
            "scores": [r["score"] for r in records[::repeats]],
            "moves": [r["move"] for r in records[::repeats]],
        }
    return results


def run_defense_benchmark():
    double_three = Board()
    black = [(7, 5), (7, 6), (5, 7), (6, 7)]
    white = [(0, 0), (0, 14), (14, 0)]
    for index in range(4):
        if index < len(black):
            double_three.place(*black[index])
        if index < len(white):
            double_three.place(*white[index])
    cases = [
        ("double_three_vct", double_three, "vct", 2, 10000),
        ("double_three_exhausted", double_three, "vct", 2, 2000),
        ("no_threat_vct", Board.from_moves([(7, 7)]), "vct", 2, 2000),
    ]
    records = []
    for name, original, kind, depth, budget in cases:
        board = Board.from_moves(original.moves)
        initial_hash = board.zobrist_hash
        start = perf_counter()
        result = defensive_tactic(board, kind, depth, budget, radius=1)
        elapsed = perf_counter() - start
        if board.zobrist_hash != initial_hash or board.moves != original.moves:
            raise RuntimeError(f"{name} 防守检测后状态未恢复")
        records.append({
            "name": name, "status": result.status, "move": result.move,
            "nodes": result.nodes, "seconds": elapsed,
        })
    return records


def main():
    parser = argparse.ArgumentParser(description="GomokuAI 固定局面算法消融基准")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--nn-model", default="models/tiny_policy_value.npz")
    parser.add_argument("--output", default="docs/algorithm_benchmark.json")
    args = parser.parse_args()
    if args.depth < 1 or args.repeats < 1:
        parser.error("depth 和 repeats 必须至少为 1")
    try:
        model = load_model_cached(args.nn_model)
        model_message = "loaded"
    except (NNError, OSError, RuntimeError, ValueError) as exc:
        model = None
        model_message = str(exc)
    result = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "depth": args.depth,
        "radius": 1,
        "repeats": args.repeats,
        "positions": [board.moves for board in fixed_positions()],
        "model": model_message,
        "search": run_search_benchmark(args.depth, args.repeats, model),
        "defense": run_defense_benchmark(),
        "notes": [
            "节点减少不等于耗时下降；耗时仅表示本机本次运行。",
            "LMR 和 MixedEval 是实验配置，不要求评分与原始 Alpha-Beta 相同。",
            "NN 指标来自实际加载的模型；加载失败时对应开关自动关闭。",
        ],
    }
    baseline = result["search"]["alpha_beta"]["scores"]
    for name in ("pvs", "pvs_killers"):
        if result["search"][name]["scores"] != baseline:
            raise RuntimeError(f"{name} 固定深度评分与 Alpha-Beta 不一致")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, values in result["search"].items():
        print(f"{name:18s} median={values['median_seconds']:.4f}s "
              f"nodes={values['median_nodes']:.0f} moves={values['moves']}")
    for record in result["defense"]:
        print(f"defense {record['name']}: {record['status']} {record['move']} "
              f"nodes={record['nodes']} seconds={record['seconds']:.4f}")
    print(f"完整基准：{output}")


if __name__ == "__main__":
    main()
