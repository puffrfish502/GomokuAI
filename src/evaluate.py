from src.board import BLACK, DIRECTIONS, EMPTY, WHITE, opponent

SCORES = {
    "five": 100000,
    "open_four": 10000,
    "four": 5000,
    "open_three": 1000,
    "three": 100,
    "open_two": 100,
    "two": 10,
}
WIN_SCORE = SCORES["five"]


def extract_line_coordinates(size):
    lines = []
    for dr, dc in DIRECTIONS:
        for r in range(size):
            for c in range(size):
                pr, pc = r - dr, c - dc
                if 0 <= pr < size and 0 <= pc < size:
                    continue
                line = []
                rr, cc = r, c
                while 0 <= rr < size and 0 <= cc < size:
                    line.append((rr, cc))
                    rr += dr
                    cc += dc
                if len(line) >= 5:
                    lines.append(tuple(line))
    return lines


def extract_lines(grid):
    return [[grid[r][c] for r, c in coordinates]
            for coordinates in extract_line_coordinates(len(grid))]


def _runs(line, player):
    runs = []
    i, n = 0, len(line)
    while i < n:
        if line[i] != player:
            i += 1
            continue
        j = i
        while j < n and line[j] == player:
            j += 1
        left_open = i > 0 and line[i - 1] == EMPTY
        right_open = j < n and line[j] == EMPTY
        runs.append((i, j, left_open, right_open))
        i = j
    return runs


def _winning_cells(line, player):
    # 五格窗口内恰有 4 子 1 空，则该空点落子即成五；用集合按空点去重
    cells = set()
    opp = opponent(player)
    for i in range(len(line) - 4):
        window = line[i:i + 5]
        if opp in window:
            continue
        if window.count(player) == 4:
            cells.add(i + window.index(EMPTY))
    return cells


def _open_four_ends(line, player):
    # 活四 = 实心四连且两端皆空，返回所有活四的两个端点位置
    s = "".join(str(v) for v in line)
    pattern = f"0{str(player) * 4}0"
    ends = set()
    count = 0
    start = s.find(pattern)
    while start != -1:
        count += 1
        ends.update({start, start + 5})
        start = s.find(pattern, start + 1)
    return count, ends


def score_line(line, player):
    score = 0
    cells = _winning_cells(line, player)
    for start, end, left_open, right_open in _runs(line, player):
        length = end - start
        opens = int(left_open) + int(right_open)
        if length >= 5:
            return SCORES["five"]
        if length == 4 or opens == 0:
            continue
        # 断点四（如 11011）的两段同属一个威胁，不再各自计一次二/三
        if any(start - 1 <= cell <= end for cell in cells):
            continue
        if length == 3:
            score += SCORES["open_three"] if opens == 2 else SCORES["three"]
        elif length == 2:
            score += SCORES["open_two"] if opens == 2 else SCORES["two"]
    open_fours, ends = _open_four_ends(line, player)
    blocked_fours = len(cells - ends)
    return score + open_fours * SCORES["open_four"] + blocked_fours * SCORES["four"]


class IncrementalEvaluation:
    def __init__(self, board):
        self._lines = extract_line_coordinates(board.size)
        self._affected = {(r, c): [] for r in range(board.size)
                          for c in range(board.size)}
        for index, coordinates in enumerate(self._lines):
            for cell in coordinates:
                self._affected[cell].append(index)
        self._line_scores = []
        self.totals = {BLACK: 0, WHITE: 0}
        for coordinates in self._lines:
            line = [board.grid[r][c] for r, c in coordinates]
            scores = {BLACK: score_line(line, BLACK),
                      WHITE: score_line(line, WHITE)}
            self._line_scores.append(scores)
            for player in (BLACK, WHITE):
                self.totals[player] += scores[player]

    def update(self, board, r, c):
        for index in self._affected[(r, c)]:
            coordinates = self._lines[index]
            line = [board.grid[rr][cc] for rr, cc in coordinates]
            previous = self._line_scores[index]
            current = {BLACK: score_line(line, BLACK),
                       WHITE: score_line(line, WHITE)}
            for player in (BLACK, WHITE):
                self.totals[player] += current[player] - previous[player]
            self._line_scores[index] = current

    def score(self, player):
        return self.totals[player] - self.totals[opponent(player)]


def evaluate_fresh(board, player):
    opp = opponent(player)
    return sum(score_line(line, player) - score_line(line, opp)
               for line in extract_lines(board.grid))


def evaluate(board, player):
    if board._evaluation_cache is None:
        board._evaluation_cache = IncrementalEvaluation(board)
    return board._evaluation_cache.score(player)
