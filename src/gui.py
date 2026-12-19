import queue
import threading
import tkinter as tk
from tkinter import ttk

from src.board import BLACK, WHITE, Board, format_move
from src.greedy import novice_move
from src.search import SearchOptions, iterative_deepening_move

MARGIN = 46
CELL = 40
BOARD_CANVAS = MARGIN * 2 + CELL * 14
DIFFICULTIES = ("新手", "普通", "困难")
DIFFICULTY_PRESETS = {
    "普通": (2, 1.0, 3, 2, 2500),
    "困难": (5, 3.0, 6, 3, 15000),
}
DIFFICULTY_DESCRIPTIONS = {
    "新手": "贪心前 3 个候选按 70% / 20% / 10% 选择；仍会抓住直接成五。",
    "普通": "深度 2，限时 1 秒；VCF 3 手，VCT 2 手 / 2500 节点；PVS 与防守算杀。",
    "困难": "深度 5，限时 3 秒；VCF 6 手，VCT 3 手 / 15000 节点；PVS 与防守算杀。",
}


def choose_move(board, difficulty, rng=None, vct_budget=None, use_nn_prior=False,
                use_nn_eval=False, nn_model_path="models/tiny_policy_value.npz"):
    if difficulty == "新手":
        return novice_move(board, rng), "新手 · 贪心候选加权选择"
    if difficulty not in DIFFICULTY_PRESETS:
        raise ValueError(f"未知难度：{difficulty}")
    depth, time_limit, vcf_depth, vct_depth, default_budget = DIFFICULTY_PRESETS[difficulty]
    if vct_budget is None:
        vct_budget = default_budget
    if not isinstance(vct_budget, int) or isinstance(vct_budget, bool) or vct_budget < 1:
        raise ValueError("VCT 节点预算必须是正整数")
    nn_message = ""
    model = None
    if use_nn_prior or use_nn_eval:
        try:
            from src.nn import load_model_cached
            model = load_model_cached(nn_model_path)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            use_nn_prior = use_nn_eval = False
            nn_message = f" · NN 回退：{exc}"
    options = SearchOptions(
        use_pvs=True, use_killers=True,
        defense_vcf_depth=2 if difficulty == "普通" else 4,
        qsearch_depth=1 if use_nn_eval else 0,
        nn_model=model, use_nn_prior=use_nn_prior, use_nn_eval=use_nn_eval,
    )
    stats = {"nodes": 0, "cutoffs": 0}
    move, score, completed, nodes, cutoffs, elapsed = iterative_deepening_move(
        board, depth, time_limit, vcf_depth=vcf_depth,
        vct_depth=vct_depth, vct_budget=vct_budget, stats=stats, options=options)
    detail = (f"{difficulty} · 完成深度 {completed}/{depth} · VCF {vcf_depth} 手 · "
              f"VCT {vct_depth} 手/{vct_budget} 节点 · 防守 VCF "
              f"{options.defense_vcf_depth} 手 · PVS/Killer · 静态 {options.qsearch_depth} 层 · "
              f"{nodes} 节点 · 剪枝 {cutoffs} 次 · {elapsed:.3f} 秒 · 评分 {score}")
    if use_nn_prior or use_nn_eval:
        detail += (f" · NN Policy {int(use_nn_prior)}/Eval {int(use_nn_eval)} · "
                   f"调用 {stats.get('nn_policy_calls', 0)}/{stats.get('nn_eval_attempts', 0)} · "
                   f"失败 {stats.get('nn_policy_failures', 0) + stats.get('nn_eval_failures', 0)}")
    return move, detail + nn_message


class GomokuApp:
    def __init__(self, root):
        self.root = root
        self.board = Board()
        self.busy = False
        self.closed = False
        self.token = 0
        self.results = queue.Queue()
        self.hint_move = None
        self.human_color = BLACK
        self.ai_color = WHITE
        self.status = tk.StringVar(value="你执黑先行，请点击棋盘交叉点。")
        self.search_info = tk.StringVar(value="AI 应手和提示均在后台计算。")
        self.forbidden = tk.BooleanVar(value=False)
        self.color_choice = tk.StringVar(value="执黑先手")
        self.rule_summary = tk.StringVar(value="15×15 · 无禁手 · 你执黑")
        self.difficulty = tk.StringVar(value="普通")
        self.vct_budget = tk.StringVar(value=str(DIFFICULTY_PRESETS["普通"][4]))
        self.use_nn_prior = tk.BooleanVar(value=False)
        self.use_nn_eval = tk.BooleanVar(value=False)
        self.nn_model_path = tk.StringVar(value="models/tiny_policy_value.npz")

        root.title("GomokuAI —— 人机五子棋")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._build_widgets()
        self.draw_board()
        self.root.update_idletasks()
        self.root.geometry(f"{self.root.winfo_reqwidth()}x{self.root.winfo_reqheight()}")
        self.root.after(100, self.poll_results)

    def _build_widgets(self):
        container = ttk.Frame(self.root, padding=16)
        container.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(container, width=BOARD_CANVAS, height=BOARD_CANVAS,
                                background="#dcb35c", highlightthickness=0)
        self.canvas.pack(side="left", padx=(0, 18), anchor="n")
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        panel = ttk.Frame(container, width=250)
        panel.pack(side="left", fill="y")
        ttk.Label(panel, text="GomokuAI", font=("Microsoft YaHei UI", 22, "bold")).pack(
            anchor="w", pady=(4, 2))
        ttk.Label(panel, textvariable=self.rule_summary, foreground="#555555").pack(
            anchor="w", pady=(0, 12))

        ttk.Label(panel, text="对局设置（点击“新游戏”生效）").pack(anchor="w")
        self.forbidden_check = ttk.Checkbutton(
            panel, text="黑棋禁手：三三 / 四四 / 长连", variable=self.forbidden)
        self.forbidden_check.pack(anchor="w", pady=(4, 2))
        self.color_combo = ttk.Combobox(
            panel, textvariable=self.color_choice,
            values=("执黑先手", "执白后手"), state="readonly")
        self.color_combo.pack(fill="x", pady=(4, 12))

        ttk.Label(panel, text="AI 难度").pack(anchor="w")
        self.difficulty_combo = ttk.Combobox(
            panel, textvariable=self.difficulty, values=DIFFICULTIES, state="readonly")
        self.difficulty_combo.pack(fill="x", pady=(4, 6))
        self.difficulty_combo.bind("<<ComboboxSelected>>", self.on_difficulty_change)
        self.difficulty_info = tk.StringVar(
            value=DIFFICULTY_DESCRIPTIONS[self.difficulty.get()])
        ttk.Label(panel, textvariable=self.difficulty_info, wraplength=245,
                  foreground="#555555").pack(anchor="w", pady=(0, 10))
        ttk.Label(panel, text="VCT 节点预算（正整数）").pack(anchor="w")
        self.vct_budget_entry = ttk.Entry(panel, textvariable=self.vct_budget)
        self.vct_budget_entry.pack(fill="x", pady=(4, 2))
        ttk.Label(panel, text="普通/困难可修改；切换难度恢复该档默认值。",
                  wraplength=245, foreground="#555555").pack(anchor="w", pady=(0, 8))
        self.nn_prior_check = ttk.Checkbutton(
            panel, text="NN 根节点 Policy 排序（实验）", variable=self.use_nn_prior)
        self.nn_prior_check.pack(anchor="w")
        self.nn_eval_check = ttk.Checkbutton(
            panel, text="NN 安静叶子混合估值（实验）", variable=self.use_nn_eval)
        self.nn_eval_check.pack(anchor="w", pady=(2, 4))
        ttk.Label(panel, text="NN 模型文件").pack(anchor="w")
        self.nn_model_entry = ttk.Entry(panel, textvariable=self.nn_model_path)
        self.nn_model_entry.pack(fill="x", pady=(4, 2))
        ttk.Label(panel, text="默认关闭；缺失或异常时回退手工算法。",
                  wraplength=245, foreground="#555555").pack(anchor="w", pady=(0, 8))

        self.new_button = ttk.Button(panel, text="新游戏", command=self.new_game)
        self.new_button.pack(fill="x", pady=4)
        self.undo_button = ttk.Button(panel, text="悔棋（回到你的上一手）", command=self.undo)
        self.undo_button.pack(fill="x", pady=4)
        self.hint_button = ttk.Button(panel, text="提示（不自动落子）", command=self.hint)
        self.hint_button.pack(fill="x", pady=4)
        ttk.Button(panel, text="退出", command=self.close).pack(fill="x", pady=4)

        ttk.Separator(panel).pack(fill="x", pady=18)
        ttk.Label(panel, text="当前状态", font=("Microsoft YaHei UI", 10, "bold")).pack(anchor="w")
        ttk.Label(panel, textvariable=self.status, wraplength=245,
                  font=("Microsoft YaHei UI", 10)).pack(anchor="w", pady=(6, 12))
        self.search_info_label = tk.Label(
            panel, textvariable=self.search_info, wraplength=245,
            foreground="#555555", background="#f0f0f0",
            justify="left", anchor="nw", height=5)
        self.search_info_label.pack(fill="x", anchor="n")
        ttk.Label(panel, text="红点是最后一手；金色圆圈是建议落点。",
                  wraplength=245, foreground="#555555").pack(anchor="w", pady=(18, 0))
        self.update_controls()

    def draw_board(self):
        self.canvas.delete("all")
        for i in range(self.board.size):
            pos = MARGIN + i * CELL
            self.canvas.create_line(MARGIN, pos, MARGIN + 14 * CELL, pos,
                                    fill="#5c451f")
            self.canvas.create_line(pos, MARGIN, pos, MARGIN + 14 * CELL,
                                    fill="#5c451f")
            label = chr(ord("A") + i)
            self.canvas.create_text(pos, 22, text=label, fill="#4b3718",
                                    font=("Arial", 11, "bold"))
            self.canvas.create_text(22, pos, text=str(i + 1), fill="#4b3718",
                                    font=("Arial", 10))
        for r, c in ((3, 3), (3, 11), (7, 7), (11, 3), (11, 11)):
            x, y = self._xy(r, c)
            self.canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill="#4b3718", outline="")

        for r, c in self.board.moves:
            x, y = self._xy(r, c)
            player = self.board.grid[r][c]
            fill = "#202020" if player == BLACK else "#f7f7f7"
            outline = "#000000" if player == BLACK else "#666666"
            self.canvas.create_oval(x - 17, y - 17, x + 17, y + 17,
                                    fill=fill, outline=outline, width=2)
        if self.board.moves:
            x, y = self._xy(*self.board.moves[-1])
            self.canvas.create_oval(x - 4, y - 4, x + 4, y + 4,
                                    fill="#e33d32", outline="")
        if self.hint_move is not None:
            x, y = self._xy(*self.hint_move)
            self.canvas.create_oval(x - 21, y - 21, x + 21, y + 21,
                                    outline="#f5d000", width=4)

    def _xy(self, r, c):
        return MARGIN + c * CELL, MARGIN + r * CELL

    def on_canvas_click(self, event):
        if (self.busy or self.board.game_over or
                self.board.current_player != self.human_color):
            return
        try:
            self._settings()
        except ValueError as exc:
            self.status.set(str(exc))
            return
        c = round((event.x - MARGIN) / CELL)
        r = round((event.y - MARGIN) / CELL)
        if not self.board.inside(r, c):
            return
        x, y = self._xy(r, c)
        if abs(event.x - x) > CELL * 0.45 or abs(event.y - y) > CELL * 0.45:
            return
        try:
            self.board.place(r, c)
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.hint_move = None
        self.search_info.set("")
        self.draw_board()
        if self.board.game_over:
            self.finish_game()
            return
        self.status.set(f"你落在 {format_move(r, c)}，AI 正在思考……")
        self.start_worker("ai")

    def on_difficulty_change(self, _event=None):
        difficulty = self.difficulty.get()
        self.difficulty_info.set(DIFFICULTY_DESCRIPTIONS[difficulty])
        preset = DIFFICULTY_PRESETS.get(difficulty)
        self.vct_budget.set(str(preset[4] if preset else 2500))
        self.update_controls()

    def _settings(self):
        difficulty = self.difficulty.get()
        if difficulty not in DIFFICULTIES:
            raise ValueError(f"未知难度：{difficulty}")
        if difficulty == "新手":
            return difficulty, None, False, False, self.nn_model_path.get().strip()
        try:
            vct_budget = int(self.vct_budget.get())
        except ValueError as exc:
            raise ValueError("VCT 节点预算必须是正整数") from exc
        if vct_budget < 1 or str(vct_budget) != self.vct_budget.get().strip():
            raise ValueError("VCT 节点预算必须是正整数")
        model_path = self.nn_model_path.get().strip()
        if (self.use_nn_prior.get() or self.use_nn_eval.get()) and not model_path:
            raise ValueError("启用 NN 时模型文件路径不能为空")
        return (difficulty, vct_budget, self.use_nn_prior.get(),
                self.use_nn_eval.get(), model_path)

    def start_worker(self, kind):
        try:
            settings = self._settings()
        except ValueError as exc:
            self.status.set(str(exc))
            return
        if kind == "hint":
            settings = ("普通", settings[1], *settings[2:])
        snapshot = Board.from_moves(
            self.board.moves, size=self.board.size, forbidden=self.board.forbidden)
        token = self.token
        self.busy = True
        self.update_controls()
        thread = threading.Thread(target=self._work,
                                  args=(token, kind, snapshot, settings), daemon=True)
        thread.start()

    def _work(self, token, kind, snapshot, settings):
        try:
            difficulty, vct_budget, nn_prior, nn_eval, model_path = settings
            move, detail = choose_move(
                snapshot, difficulty, vct_budget=vct_budget,
                use_nn_prior=nn_prior, use_nn_eval=nn_eval,
                nn_model_path=model_path)
            result = (move, detail, "")
        except Exception as exc:
            result = (None, "", str(exc))
        self.results.put((token, kind, result))

    def poll_results(self):
        if self.closed:
            return
        while True:
            try:
                token, kind, result = self.results.get_nowait()
            except queue.Empty:
                break
            self.worker_done(token, kind, result)
        self.root.after(100, self.poll_results)

    def worker_done(self, token, kind, result):
        if self.closed or token != self.token:
            return
        self.busy = False
        move, detail, error = result
        if error:
            self.status.set(f"计算失败：{error}")
            self.update_controls()
            return
        self.search_info.set(detail)
        if kind == "hint":
            self.hint_move = move
            self.status.set(f"建议落在 {format_move(*move)}，尚未自动落子。")
            self.draw_board()
        else:
            r, c = move
            self.board.place(r, c)
            self.draw_board()
            if self.board.game_over:
                self.finish_game()
            else:
                side = "黑" if self.human_color == BLACK else "白"
                self.status.set(f"AI 落在 {format_move(r, c)}。轮到你执{side}。")
        self.update_controls()

    def new_game(self):
        self.token += 1
        self.busy = False
        self.human_color = BLACK if self.color_choice.get() == "执黑先手" else WHITE
        self.ai_color = WHITE if self.human_color == BLACK else BLACK
        self.board = Board(forbidden=self.forbidden.get())
        self.hint_move = None
        rule = "黑棋禁手" if self.board.forbidden else "无禁手"
        human_side = "黑" if self.human_color == BLACK else "白"
        self.rule_summary.set(f"15×15 · {rule} · 你执{human_side}")
        self.search_info.set("AI 应手和提示均在后台计算。")
        self.draw_board()
        if self.human_color == BLACK:
            self.status.set("新对局开始。你执黑先行。")
            self.update_controls()
        else:
            self.status.set("新对局开始。你执白后手，AI 执黑思考……")
            self.start_worker("ai")

    def undo(self):
        if self.busy or not self.board.moves:
            return
        if self.board.current_player == self.human_color:
            if len(self.board.moves) < 2:
                self.status.set("你尚未落子，无法悔棋。")
                return
            count = 2
        else:
            count = 1
        self.board.undo(count)
        self.hint_move = None
        self.search_info.set("")
        side = "黑" if self.human_color == BLACK else "白"
        self.status.set(f"已撤销 {count} 手，轮到你执{side}。")
        self.draw_board()
        self.update_controls()

    def hint(self):
        if (self.busy or self.board.game_over or
                self.board.current_player != self.human_color):
            return
        self.hint_move = None
        self.status.set("正在计算建议落点……")
        self.draw_board()
        self.start_worker("hint")

    def finish_game(self):
        if self.board.winner == self.human_color:
            self.status.set("你获胜了！点击“新游戏”再来一局。")
        elif self.board.winner != 0:
            self.status.set("AI 获胜。点击“新游戏”再试一次。")
        else:
            self.status.set("棋盘已满，本局平局。")
        self.update_controls()

    def update_controls(self):
        can_undo = (not self.busy and self.board.moves and
                    not (self.board.current_player == self.human_color and
                         len(self.board.moves) < 2))
        self.undo_button.configure(state="normal" if can_undo else "disabled")
        human_turn = self.board.current_player == self.human_color
        self.hint_button.configure(
            state="normal" if not self.busy and human_turn and not self.board.game_over
            else "disabled")
        self.difficulty_combo.configure(state="disabled" if self.busy else "readonly")
        self.forbidden_check.configure(state="disabled" if self.busy else "normal")
        self.color_combo.configure(state="disabled" if self.busy else "readonly")
        budget_editable = not self.busy and self.difficulty.get() != "新手"
        self.vct_budget_entry.configure(state="normal" if budget_editable else "disabled")
        nn_state = "normal" if budget_editable else "disabled"
        self.nn_prior_check.configure(state=nn_state)
        self.nn_eval_check.configure(state=nn_state)
        self.nn_model_entry.configure(state=nn_state)

    def close(self):
        self.closed = True
        self.token += 1
        self.root.destroy()


def main():
    root = tk.Tk()
    GomokuApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
