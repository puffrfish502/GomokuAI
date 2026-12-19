import argparse
import random

from src.board import BLACK, EMPTY, WHITE, Board, format_move, parse_move
from src.greedy import greedy_move
from src.search import (SearchOptions, alpha_beta_move, iterative_deepening_move,
                        minimax_move)

COMMANDS = "指令：H8 落子 | hint 建议 | undo 悔棋 | replay 复盘 | board 重显棋盘 | help 帮助 | quit 退出"


def random_move(board, rng):
    empties = [(r, c) for r in range(board.size) for c in range(board.size)
               if (board.grid[r][c] == EMPTY and
                   not board.forbidden_reason(r, c, board.current_player))]
    return rng.choice(empties) if empties else None


def show(board):
    print(board)
    print(f"已下 {len(board.moves)} 手")


def print_result(board):
    if board.winner == BLACK:
        print("黑棋获胜！")
    elif board.winner == WHITE:
        print("白棋获胜！")
    else:
        print("平局。")


def replay(board):
    if not board.moves:
        print("尚未落子，无可复盘内容。")
        return
    restored = Board.from_moves(
        board.moves, size=board.size, forbidden=board.forbidden)
    for i, (r, c) in enumerate(board.moves):
        side = "黑" if i % 2 == 0 else "白"
        print(f"{i + 1:>3}. {side} {format_move(r, c)}")
    print("复盘后的棋盘：")
    show(restored)
    if restored.game_over:
        print_result(restored)


def search_options_from_args(args):
    model = None
    use_nn_prior, use_nn_eval = args.nn_prior, args.nn_eval
    if use_nn_prior or use_nn_eval:
        try:
            from src.nn import load_model_cached
            model = load_model_cached(args.nn_model)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            print(f"NN 加载失败，回退手工算法：{exc}")
            use_nn_prior = use_nn_eval = False
    return SearchOptions(
        defense_vcf_depth=args.defense_vcf_depth,
        defense_vct_depth=args.defense_vct_depth,
        defense_vct_budget=args.defense_vct_budget,
        use_pvs=args.pvs, use_killers=args.killers, use_lmr=args.lmr,
        qsearch_depth=args.qsearch_depth, qsearch_budget=args.qsearch_budget,
        nn_model=model, use_nn_prior=use_nn_prior, use_nn_eval=use_nn_eval,
        nn_weight=args.nn_weight, nn_eval_calls=args.nn_eval_calls,
    )


def run_alpha_beta(board, depth, time_limit, vct_budget=2500, options=None):
    stats = {"nodes": 0, "cutoffs": 0}
    if time_limit is None:
        (r, c), score, nodes, cutoffs = alpha_beta_move(
            board, depth, vcf_depth=3, vct_depth=2, vct_budget=vct_budget,
            stats=stats, options=options)
        message = (f"Alpha-Beta 深度 {depth}，VCT 2 手/预算 {vct_budget}，"
                   f"搜索 {nodes} 个节点，剪枝 {cutoffs} 次，评分 {score}")
    else:
        (r, c), score, completed, nodes, cutoffs, elapsed = iterative_deepening_move(
            board, depth, time_limit, vcf_depth=3, vct_depth=2, vct_budget=vct_budget,
            stats=stats, options=options)
        message = (f"迭代加深完成深度 {completed}/{depth}，VCT 2 手/预算 {vct_budget}，"
                   f"搜索 {nodes} 个节点，剪枝 {cutoffs} 次，"
                   f"用时 {elapsed:.3f} 秒，评分 {score}")
    if options is not None:
        message += (f"，PVS={int(options.use_pvs)}，Killer={int(options.use_killers)}，"
                    f"LMR={int(options.use_lmr)}，静态={options.qsearch_depth}，"
                    f"NN调用={stats.get('nn_policy_calls', 0)}/{stats.get('nn_eval_attempts', 0)}")
    return (r, c), message


def play(board, rng, ai, depth, time_limit=None, vct_budget=2500, options=None,
         human_color=BLACK):
    human_side = "黑" if human_color == BLACK else "白"
    ai_side = "白" if human_color == BLACK else "黑"
    show(board)
    while not board.game_over:
        if board.current_player != human_color:
            if ai == "greedy":
                r, c = greedy_move(board)
            elif ai == "minimax":
                (r, c), score, nodes = minimax_move(board, depth)
                print(f"Minimax 深度 {depth}，搜索 {nodes} 个节点，评分 {score}")
            elif ai == "alphabeta":
                (r, c), message = run_alpha_beta(
                    board, depth, time_limit, vct_budget, options)
                print(message)
            else:
                r, c = random_move(board, rng)
            board.place(r, c)
            print(f"AI（{ai_side}）落在 {format_move(r, c)}")
            show(board)
            continue
        try:
            line = input("你的落子> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            return
        if not line:
            continue
        cmd = line.lower()
        if cmd in ("quit", "exit"):
            print("已退出。")
            return
        if cmd == "help":
            print(COMMANDS)
            continue
        if cmd == "board":
            show(board)
            continue
        if cmd == "replay":
            replay(board)
            continue
        if cmd == "hint":
            move, message = run_alpha_beta(board, depth, time_limit, vct_budget, options)
            print(f"建议落点 {format_move(*move)}")
            print(message)
            continue
        if cmd == "undo":
            if not board.moves:
                print("还没有落子，无法悔棋。")
            elif len(board.moves) < 2 or (human_color == WHITE and len(board.moves) < 3):
                print("还没有可撤销的完整回合。")
            else:
                board.undo(2)
                print("已撤销 2 手。")
                show(board)
            continue
        try:
            r, c = parse_move(line, board.size)
            board.place(r, c)
        except ValueError as e:
            print(f"输入无效：{e}")
            continue
        print(f"你（{human_side}）落在 {format_move(r, c)}")
    show(board)
    print_result(board)


def play_demo(board, rng):
    while not board.game_over:
        r, c = random_move(board, rng)
        side = "黑" if board.current_player == BLACK else "白"
        board.place(r, c)
        print(f"{len(board.moves):>3}. {side} {format_move(r, c)}")
    show(board)
    print_result(board)


def main():
    parser = argparse.ArgumentParser(description="GomokuAI 命令行五子棋")
    parser.add_argument("--seed", type=int, default=None, help="随机种子，便于复现对局")
    parser.add_argument("--demo", action="store_true", help="双方随机落子，自动下完一局")
    parser.add_argument("--forbidden", action="store_true",
                        help="启用黑棋三三、四四、长连禁手；黑棋恰好五连仍获胜")
    parser.add_argument("--human-color", choices=("black", "white"), default="black",
                        help="玩家执黑先手（默认）或执白后手")
    parser.add_argument("--ai", choices=("greedy", "random", "minimax", "alphabeta"), default="greedy",
                        help="人机对战的 AI：贪心（默认）、随机、Minimax 或 Alpha-Beta")
    parser.add_argument("--depth", type=int, default=2, help="Minimax / Alpha-Beta 搜索深度，默认 2")
    parser.add_argument("--time-limit", type=float, default=None,
                        help="Alpha-Beta 每步时间上限（秒）；设置后启用迭代加深")
    parser.add_argument("--vct-budget", type=int, default=2500,
                        help="Alpha-Beta 每步 VCT 节点预算，默认 2500")
    parser.add_argument("--defense-vcf-depth", type=int, default=0,
                        help="对手 VCF 防守检测深度，默认 0（关闭）")
    parser.add_argument("--defense-vct-depth", type=int, default=0,
                        help="对手 VCT 防守检测深度，默认 0（关闭）")
    parser.add_argument("--defense-vct-budget", type=int, default=15000)
    parser.add_argument("--pvs", action="store_true", help="启用主变例搜索")
    parser.add_argument("--killers", action="store_true", help="启用 Killer/History 同层排序")
    parser.add_argument("--lmr", action="store_true", help="实验性启用后期减深")
    parser.add_argument("--qsearch-depth", type=int, default=0,
                        help="叶子静态搜索深度，默认 0（关闭）")
    parser.add_argument("--qsearch-budget", type=int, default=2000)
    parser.add_argument("--nn-model", default="models/tiny_policy_value.npz")
    parser.add_argument("--nn-prior", action="store_true", help="启用 NN 根节点 Policy 排序")
    parser.add_argument("--nn-eval", action="store_true", help="启用安静叶子 MixedEval")
    parser.add_argument("--nn-weight", type=float, default=0.25)
    parser.add_argument("--nn-eval-calls", type=int, default=64)
    args = parser.parse_args()
    if args.depth < 1:
        parser.error("--depth 必须至少为 1")
    if args.time_limit is not None and args.time_limit <= 0:
        parser.error("--time-limit 必须大于 0")
    if args.vct_budget < 1:
        parser.error("--vct-budget 必须是正整数")
    if args.defense_vcf_depth < 0 or args.defense_vct_depth < 0:
        parser.error("防守算杀深度不能小于 0")
    if args.defense_vct_budget < 1 or args.qsearch_budget < 1:
        parser.error("搜索节点预算必须是正整数")
    if args.qsearch_depth < 0 or args.nn_eval_calls < 0:
        parser.error("静态深度和 NN 调用上限不能小于 0")
    if args.nn_weight < 0:
        parser.error("--nn-weight 不能小于 0")
    board = Board(forbidden=args.forbidden)
    rng = random.Random(args.seed)
    print("GomokuAI —— 命令行五子棋")
    print("规则：" + ("黑棋三三/四四/长连禁手，恰好五连获胜" if args.forbidden else "无禁手，五连及以上获胜"))
    print(COMMANDS)
    if args.demo:
        play_demo(board, rng)
    else:
        human_color = BLACK if args.human_color == "black" else WHITE
        print("你执黑先行。" if human_color == BLACK else "你执白后手，AI 执黑先行。")
        options = search_options_from_args(args)
        play(board, rng, args.ai, args.depth, args.time_limit,
             args.vct_budget, options, human_color)


if __name__ == "__main__":
    main()
