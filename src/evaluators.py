import math

from src.evaluate import SCORES, evaluate


class HandEval:
    def score(self, board, player):
        return evaluate(board, player)


class NNEval:
    def __init__(self, model):
        self.model = model

    def score(self, board, player):
        try:
            value = float(self.model.value(board, player))
        except (TypeError, ValueError) as exc:
            raise ValueError("NN 价值必须是数值") from exc
        if not math.isfinite(value) or not -1.0 <= value <= 1.0:
            raise ValueError("NN 价值必须是 [-1, 1] 内的有限数")
        return value * SCORES["open_three"]


class MixedEval:
    def __init__(self, model=None, weight=0.25, hand_eval=None):
        if weight < 0:
            raise ValueError("NN 混合权重不能小于 0")
        self.hand_eval = hand_eval or HandEval()
        self.nn_eval = NNEval(model) if model is not None else None
        self.weight = weight
        self.nn_calls = 0
        self.nn_failures = 0

    def score(self, board, player):
        hand_score = self.hand_eval.score(board, player)
        if self.nn_eval is None or self.weight == 0:
            return hand_score
        self.nn_calls += 1
        try:
            nn_score = self.nn_eval.score(board, player)
        except (ImportError, OSError, RuntimeError, ValueError, ArithmeticError):
            self.nn_failures += 1
            return hand_score
        return hand_score + self.weight * nn_score
