import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None


class NNError(RuntimeError):
    pass


class TinyPolicyValue:
    format_version = 1
    planes = 4
    hidden = 64

    def __init__(self, weights, size=15):
        if np is None:
            raise NNError("NumPy 不可用，无法运行 NN")
        self.size = size
        cells = size * size
        expected = {
            "W1": (self.planes * cells, self.hidden),
            "b1": (self.hidden,),
            "Wp": (self.hidden, cells),
            "bp": (cells,),
            "Wv": (self.hidden, 1),
            "bv": (1,),
        }
        self.weights = {}
        for name, shape in expected.items():
            if name not in weights:
                raise NNError(f"模型缺少参数 {name}")
            value = np.asarray(weights[name], dtype=np.float32)
            if value.shape != shape or not np.isfinite(value).all():
                raise NNError(f"模型参数 {name} 的形状或数值无效")
            self.weights[name] = value.copy()

    @staticmethod
    def features(board, player=None):
        if np is None:
            raise NNError("NumPy 不可用，无法编码棋盘")
        player = board.current_player if player is None else player
        other = 3 - player
        planes = np.zeros((4, board.size, board.size), dtype=np.float32)
        for r in range(board.size):
            for c in range(board.size):
                stone = board.grid[r][c]
                if stone == player:
                    planes[0, r, c] = 1
                elif stone == other:
                    planes[1, r, c] = 1
                else:
                    planes[2, r, c] = 1
        if board.moves:
            r, c = board.moves[-1]
            planes[3, r, c] = 1
        return planes.reshape(-1)

    def _forward(self, features):
        w = self.weights
        hidden = np.tanh(features @ w["W1"] + w["b1"])
        logits = hidden @ w["Wp"] + w["bp"]
        value = np.tanh(hidden @ w["Wv"] + w["bv"])
        if not np.isfinite(logits).all() or not np.isfinite(value).all():
            raise NNError("NN 推理产生非有限数")
        return logits, float(value.reshape(-1)[0])

    def value(self, board, player):
        _, value = self._forward(self.features(board, player))
        if not math.isfinite(value) or not -1 <= value <= 1:
            raise NNError("NN Value 超出 [-1, 1]")
        return value

    def policy(self, board, moves):
        logits, _ = self._forward(self.features(board))
        cells = self.size * self.size
        if logits.shape != (cells,):
            raise NNError("NN Policy 输出维度无效")
        indices = []
        for r, c in moves:
            if not board.is_empty(r, c):
                raise NNError(f"NN Policy 收到非法候选 {(r, c)}")
            indices.append(r * self.size + c)
        if not indices:
            return {}
        selected = np.asarray(logits[indices], dtype=np.float64)
        selected -= selected.max()
        probabilities = np.exp(selected)
        total = float(probabilities.sum())
        if not math.isfinite(total) or total <= 0:
            raise NNError("NN Policy 归一化失败")
        probabilities /= total
        return {move: float(probability)
                for move, probability in zip(moves, probabilities)}

    def save(self, path):
        if np is None:
            raise NNError("NumPy 不可用，无法保存 NN")
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, size=np.asarray(self.size), **self.weights)


def load_model(path, verify_metadata=True):
    if np is None:
        raise NNError("NumPy 不可用，已回退到手工算法")
    source = Path(path)
    if verify_metadata:
        metadata_path = source.with_suffix(".json")
        if metadata_path.exists():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise NNError(f"模型元数据无法读取：{exc}") from exc
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if metadata.get("weights_sha256") != digest:
                raise NNError("模型权重 SHA-256 与元数据不一致")
    try:
        with np.load(source, allow_pickle=False) as data:
            if "size" not in data:
                raise NNError("模型缺少棋盘尺寸")
            size = int(data["size"].item())
            weights = {name: data[name] for name in data.files if name != "size"}
    except (OSError, ValueError, KeyError) as exc:
        raise NNError(f"模型文件无法读取：{exc}") from exc
    return TinyPolicyValue(weights, size)


@lru_cache(maxsize=4)
def load_model_cached(path):
    return load_model(path)
