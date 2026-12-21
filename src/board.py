import random
from functools import lru_cache

SIZE = 15
WIN_LENGTH = 5
EMPTY, BLACK, WHITE = 0, 1, 2
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
SYMBOLS = {EMPTY: ".", BLACK: "X", WHITE: "O"}
# 判断三三时，延伸点本身是否三三需要递归判断；限制层数避免极端局面过慢
FORBIDDEN_RECURSION_LIMIT = 3
ZOBRIST_SIDE_KEY = random.Random(0x474F4D4F4B55).getrandbits(64)


@lru_cache(maxsize=None)
def _zobrist_table(size):
    rng = random.Random(0x5EED ^ size)
    return tuple(tuple((0, rng.getrandbits(64), rng.getrandbits(64))
                       for _ in range(size)) for _ in range(size))


def compute_zobrist_hash(board):
    table = _zobrist_table(board.size)
    value = 0
    for r, c in board.moves:
        value ^= table[r][c][board.grid[r][c]]
    if board.current_player == WHITE:
        value ^= ZOBRIST_SIDE_KEY
    return value


def opponent(player):
    return WHITE if player == BLACK else BLACK


def format_move(r, c):
    return f"{chr(ord('A') + c)}{r + 1}"


def parse_move(text, size=SIZE):
    text = text.strip().upper()
    if len(text) < 2 or not ("A" <= text[0] <= "Z") or not text[1:].isdigit():
        raise ValueError(f"坐标格式应为列字母+行数字，如 H8：{text!r}")
    r, c = int(text[1:]) - 1, ord(text[0]) - ord("A")
    if not (0 <= r < size and 0 <= c < size):
        raise ValueError(f"坐标超出棋盘范围：{text}")
    return r, c


class Board:
    def __init__(self, size=SIZE, forbidden=False):
        self.size = size
        self.forbidden = forbidden
        self.grid = [[EMPTY] * size for _ in range(size)]
        self.moves = []
        self.winner = EMPTY
        self.zobrist_hash = 0
        self._evaluation_cache = None
        self._zobrist = _zobrist_table(size)

    @property
    def current_player(self):
        return BLACK if len(self.moves) % 2 == 0 else WHITE

    @property
    def is_full(self):
        return len(self.moves) == self.size * self.size

    @property
    def is_draw(self):
        return self.winner == EMPTY and self.is_full

    @property
    def game_over(self):
        return self.winner != EMPTY or self.is_full

    def inside(self, r, c):
        return 0 <= r < self.size and 0 <= c < self.size

    def is_empty(self, r, c):
        return self.inside(r, c) and self.grid[r][c] == EMPTY

    def would_win(self, r, c, player):
        if player not in (BLACK, WHITE):
            raise ValueError("player 必须是 BLACK 或 WHITE")
        if not self.is_empty(r, c):
            return False
        return self._is_winning_move(r, c, player)

    @classmethod
    def from_moves(cls, moves, size=SIZE, forbidden=False):
        board = cls(size, forbidden=forbidden)
        for r, c in moves:
            board.place(r, c)
        return board

    def place(self, r, c):
        if self.game_over:
            raise ValueError("对局已结束，不能继续落子")
        if not self.inside(r, c):
            raise ValueError(f"坐标越界: ({r}, {c})")
        if self.grid[r][c] != EMPTY:
            raise ValueError(f"该位置已有棋子: ({r}, {c})")
        player = self.current_player
        reason = self.forbidden_reason(r, c, player)
        if reason:
            raise ValueError(f"{reason}：{format_move(r, c)}")
        self.grid[r][c] = player
        self.zobrist_hash ^= self._zobrist[r][c][player] ^ ZOBRIST_SIDE_KEY
        if self._evaluation_cache is not None:
            self._evaluation_cache.update(self, r, c)
        self.moves.append((r, c))
        if self._is_winning_move(r, c, player):
            self.winner = player
        return player

    def undo(self, n=1):
        if n < 1 or n > len(self.moves):
            raise ValueError(f"悔棋步数不合法: {n}")
        removed = []
        for _ in range(n):
            r, c = self.moves.pop()
            player = self.grid[r][c]
            self.grid[r][c] = EMPTY
            self.zobrist_hash ^= self._zobrist[r][c][player] ^ ZOBRIST_SIDE_KEY
            if self._evaluation_cache is not None:
                self._evaluation_cache.update(self, r, c)
            removed.append((r, c))
        self.winner = EMPTY
        return removed

    def forbidden_reason(self, r, c, player=BLACK):
        if player not in (BLACK, WHITE):
            raise ValueError("player 必须是 BLACK 或 WHITE")
        if not self.forbidden or player != BLACK or not self.is_empty(r, c):
            return None
        self.grid[r][c] = BLACK
        try:
            return self._forbidden_at(r, c)
        finally:
            self.grid[r][c] = EMPTY

    def _forbidden_at(self, r, c, check_three=True, depth=0):
        lengths = [1 + self._count(r, c, dr, dc, BLACK) +
                   self._count(r, c, -dr, -dc, BLACK)
                   for dr, dc in DIRECTIONS]
        if any(length > WIN_LENGTH for length in lengths):
            return "黑棋长连禁手"
        if any(length == WIN_LENGTH for length in lengths):
            return None
        if len(self._four_signatures(r, c)) >= 2:
            return "黑棋四四禁手"
        if check_three and self._is_double_three(r, c, depth):
            return "黑棋三三禁手"
        return None

    def _four_signatures(self, r, c):
        signatures = set()
        for dr, dc in DIRECTIONS:
            for start in range(-4, 1):
                cells = [(r + (start + i) * dr, c + (start + i) * dc)
                         for i in range(WIN_LENGTH)]
                if not all(self.inside(rr, cc) for rr, cc in cells):
                    continue
                if sum(self.grid[rr][cc] == BLACK for rr, cc in cells) != 4:
                    continue
                if any(self.grid[rr][cc] == WHITE for rr, cc in cells):
                    continue
                # 补上空点后若与窗口外的黑子连成六子以上，是长连而不是五，这一窗口不算四
                if (self._is_black(cells[0][0] - dr, cells[0][1] - dc) or
                        self._is_black(cells[-1][0] + dr, cells[-1][1] + dc)):
                    continue
                signatures.add(frozenset(
                    (rr, cc) for rr, cc in cells if self.grid[rr][cc] == BLACK))
        return signatures

    def _is_double_three(self, r, c, depth):
        # 粗判：延伸点只排除长连/四四，记下每个三（以原有黑子为签名）的可用延伸点
        extensions = self._three_extensions(r, c)
        if len(extensions) < 2:
            return False
        if depth >= FORBIDDEN_RECURSION_LIMIT:
            return True
        # 精判：一个三至少要有一个延伸点本身不是禁手（含三三），否则是“假三”。
        # 按需逐点检查，凑够两个真三立即返回；同一延伸点只查一次。
        legal = {}
        real = 0
        for points in extensions.values():
            for point in points:
                if point not in legal:
                    rr, cc = point
                    self.grid[rr][cc] = BLACK
                    try:
                        legal[point] = not self._forbidden_at(rr, cc, depth=depth + 1)
                    finally:
                        self.grid[rr][cc] = EMPTY
                if legal[point]:
                    real += 1
                    break
            if real >= 2:
                return True
        return False

    def _three_extensions(self, r, c):
        extensions = {}
        for dr, dc in DIRECTIONS:
            for distance in range(-4, 5):
                if distance == 0:
                    continue
                rr, cc = r + distance * dr, c + distance * dc
                if not self.is_empty(rr, cc):
                    continue
                self.grid[rr][cc] = BLACK
                try:
                    if self._forbidden_at(rr, cc, check_three=False):
                        continue
                    for start in range(-3, 1):
                        segment = [(rr + (start + i) * dr, cc + (start + i) * dc)
                                   for i in range(4)]
                        if (r, c) not in segment or not all(
                                self.inside(sr, sc) for sr, sc in segment):
                            continue
                        if not all(self.grid[sr][sc] == BLACK for sr, sc in segment):
                            continue
                        before = (segment[0][0] - dr, segment[0][1] - dc)
                        after = (segment[-1][0] + dr, segment[-1][1] + dc)
                        # 活四要求两端补子都恰好成五：端点外侧再有黑子就会成长连
                        if (self.is_empty(*before) and self.is_empty(*after) and
                                not self._is_black(before[0] - dr, before[1] - dc) and
                                not self._is_black(after[0] + dr, after[1] + dc)):
                            signature = frozenset(
                                cell for cell in segment if cell != (rr, cc))
                            points = extensions.setdefault(signature, [])
                            if (rr, cc) not in points:
                                points.append((rr, cc))
                finally:
                    self.grid[rr][cc] = EMPTY
        return extensions

    def _is_black(self, r, c):
        return self.inside(r, c) and self.grid[r][c] == BLACK

    # 只从最后一手向两侧延伸，避免每步扫全盘
    def _is_winning_move(self, r, c, player):
        for dr, dc in DIRECTIONS:
            total = 1 + self._count(r, c, dr, dc, player) + self._count(r, c, -dr, -dc, player)
            if self.forbidden and player == BLACK:
                if total == WIN_LENGTH:
                    return True
            elif total >= WIN_LENGTH:
                return True
        return False

    def _count(self, r, c, dr, dc, player):
        n = 0
        r, c = r + dr, c + dc
        while self.inside(r, c) and self.grid[r][c] == player:
            n += 1
            r += dr
            c += dc
        return n

    def render(self):
        lines = ["    " + " ".join(chr(ord("A") + c) for c in range(self.size))]
        for r in range(self.size):
            row = " ".join(SYMBOLS[v] for v in self.grid[r])
            lines.append(f"{r + 1:>3} {row}")
        return "\n".join(lines)

    def __str__(self):
        return self.render()
