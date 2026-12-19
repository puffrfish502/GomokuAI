import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np

from src.board import BLACK, Board, WHITE
from src.nn import TinyPolicyValue
from src.search import alpha_beta_move


def position(black, white):
    board = Board()
    for index in range(max(len(black), len(white))):
        if index < len(black):
            board.place(*black[index])
        if index < len(white):
            board.place(*white[index])
    return board


def tactical_positions():
    return [
        position([(7, 3), (7, 4), (7, 5), (7, 6)],
                 [(0, 0), (0, 14), (14, 0), (14, 14)]),
        position([(0, 0), (0, 14), (14, 0), (14, 14), (1, 0)],
                 [(7, 3), (7, 4), (7, 5), (7, 6)]),
        position([(7, 5), (7, 6), (7, 7)], [(0, 0), (0, 14), (14, 0)]),
        position([(7, 4), (7, 5), (7, 6), (5, 5), (6, 6)],
                 [(7, 3), (0, 14), (2, 14), (4, 14), (6, 14)]),
        position([(7, 5), (7, 6), (5, 7), (6, 7)],
                 [(0, 0), (0, 14), (14, 0), (14, 14)]),
        position([(7, 5), (7, 6), (5, 7), (6, 7)],
                 [(0, 0), (0, 14), (14, 0)]),
        position([(9, 6), (9, 7), (0, 0)], [(7, 5), (7, 6), (7, 7)]),
        position([(7, 8), (0, 0), (0, 14), (14, 0)],
                 [(7, 4), (7, 5), (7, 6), (7, 7)]),
    ]


def teacher_record(board, game_id, depth):
    stats = {"nodes": 0, "cutoffs": 0}
    move, score, _, _ = alpha_beta_move(
        board, depth, radius=2, vcf_depth=3, stats=stats)
    if move is None or not board.is_empty(*move):
        raise RuntimeError("教师搜索没有返回完整合法结果")
    return {
        "moves": tuple(board.moves),
        "target": move,
        "value": float(np.tanh(score / 5000.0)),
        "game_id": game_id,
        "score": score,
        "nodes": stats["nodes"],
    }


def generate_records(games, depth, seed):
    records = []
    for index, board in enumerate(tactical_positions()):
        records.append(teacher_record(board, index, min(2, depth + 1)))
    for game_index in range(games):
        rng = random.Random(seed + game_index)
        board = Board()
        center = board.size // 2
        for _ in range(4):
            cells = [(r, c) for r in range(center - 2, center + 3)
                     for c in range(center - 2, center + 3)
                     if board.is_empty(r, c)]
            board.place(*rng.choice(cells))
        game_id = 1000 + game_index
        while not board.game_over:
            records.append(teacher_record(board, game_id, depth))
            board.place(*records[-1]["target"])
    return records


def transform_point(move, size, symmetry):
    r, c = move
    for _ in range(symmetry % 4):
        r, c = c, size - 1 - r
    if symmetry >= 4:
        c = size - 1 - c
    return r, c


def encode_splits(records):
    game_ids = sorted({record["game_id"] for record in records})
    split_by_game = {game: game_ids.index(game) % 5 for game in game_ids}
    splits = {name: {"x": [], "policy": [], "value": [], "legal": []}
              for name in ("train", "validation", "test")}
    for record in records:
        split_index = split_by_game[record["game_id"]]
        split = "train" if split_index < 3 else "validation" if split_index == 3 else "test"
        for symmetry in range(8):
            moves = [transform_point(move, 15, symmetry) for move in record["moves"]]
            target = transform_point(record["target"], 15, symmetry)
            board = Board.from_moves(moves)
            target_index = target[0] * 15 + target[1]
            if not board.is_empty(*target):
                raise RuntimeError("对称增强产生了非法教师落点")
            policy = np.zeros(225, dtype=np.float32)
            policy[target_index] = 1
            legal = np.asarray(board.grid, dtype=np.int8).reshape(-1) == 0
            splits[split]["x"].append(TinyPolicyValue.features(board))
            splits[split]["policy"].append(policy)
            splits[split]["value"].append(record["value"])
            splits[split]["legal"].append(legal)
    return {
        split: {
            "x": np.asarray(values["x"], dtype=np.float32),
            "policy": np.asarray(values["policy"], dtype=np.float32),
            "value": np.asarray(values["value"], dtype=np.float32),
            "legal": np.asarray(values["legal"], dtype=bool),
        }
        for split, values in splits.items()
    }, split_by_game


def forward(weights, x, legal):
    hidden = np.tanh(x @ weights["W1"] + weights["b1"])
    logits = hidden @ weights["Wp"] + weights["bp"]
    logits = np.where(legal, logits, -1e9)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probabilities = exp / exp.sum(axis=1, keepdims=True)
    value = np.tanh(hidden @ weights["Wv"] + weights["bv"]).reshape(-1)
    return hidden, probabilities, value


def metrics(weights, data, batch_size=256):
    correct = 0
    top5 = 0
    squared_error = 0.0
    policy_loss = 0.0
    count = len(data["x"])
    for start in range(0, count, batch_size):
        end = min(start + batch_size, count)
        x = data["x"][start:end]
        legal = data["legal"][start:end]
        target = data["policy"][start:end]
        _, probabilities, value = forward(weights, x, legal)
        predicted = probabilities.argmax(axis=1)
        expected = target.argmax(axis=1)
        correct += int((predicted == expected).sum())
        ranked = np.argpartition(probabilities, -5, axis=1)[:, -5:]
        top5 += sum(int(expected[i] in ranked[i]) for i in range(len(expected)))
        policy_loss += float(-np.log(
            np.maximum(probabilities[np.arange(len(expected)), expected], 1e-12)).sum())
        squared_error += float(((value - data["value"][start:end]) ** 2).sum())
    return {
        "samples": count,
        "policy_accuracy": correct / count,
        "policy_top5": top5 / count,
        "policy_cross_entropy": policy_loss / count,
        "value_mse": squared_error / count,
    }


def initial_weights(seed):
    rng = np.random.default_rng(seed)
    return {
        "W1": (rng.standard_normal((900, 64)) * math.sqrt(1 / 900)).astype(np.float32),
        "b1": np.zeros(64, dtype=np.float32),
        "Wp": (rng.standard_normal((64, 225)) * math.sqrt(1 / 64)).astype(np.float32),
        "bp": np.zeros(225, dtype=np.float32),
        "Wv": (rng.standard_normal((64, 1)) * math.sqrt(1 / 64)).astype(np.float32),
        "bv": np.zeros(1, dtype=np.float32),
    }


def train(data, epochs, seed, batch_size=128, learning_rate=0.001):
    weights = initial_weights(seed)
    moments = {name: np.zeros_like(value) for name, value in weights.items()}
    velocities = {name: np.zeros_like(value) for name, value in weights.items()}
    rng = np.random.default_rng(seed)
    best_weights = None
    best_loss = float("inf")
    step = 0
    history = []
    for epoch in range(epochs):
        order = rng.permutation(len(data["train"]["x"]))
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch = {name: values[indices] for name, values in data["train"].items()}
            x = batch["x"]
            size = len(x)
            hidden, probabilities, value = forward(weights, x, batch["legal"])
            dlogits = (probabilities - batch["policy"]) / size
            dlogits = np.where(batch["legal"], dlogits, 0)
            dvalue = (2 * (value - batch["value"]) / size).reshape(-1, 1)
            dvalue *= 1 - value.reshape(-1, 1) ** 2
            gradients = {
                "Wp": hidden.T @ dlogits,
                "bp": dlogits.sum(axis=0),
                "Wv": hidden.T @ dvalue,
                "bv": dvalue.sum(axis=0),
            }
            dhidden = dlogits @ weights["Wp"].T + dvalue @ weights["Wv"].T
            dz = dhidden * (1 - hidden * hidden)
            gradients["W1"] = x.T @ dz
            gradients["b1"] = dz.sum(axis=0)
            step += 1
            for name in weights:
                gradient = np.clip(gradients[name], -5, 5)
                moments[name] = 0.9 * moments[name] + 0.1 * gradient
                velocities[name] = 0.999 * velocities[name] + 0.001 * gradient * gradient
                corrected_m = moments[name] / (1 - 0.9 ** step)
                corrected_v = velocities[name] / (1 - 0.999 ** step)
                weights[name] -= learning_rate * corrected_m / (np.sqrt(corrected_v) + 1e-8)
        validation = metrics(weights, data["validation"])
        objective = validation["policy_cross_entropy"] + validation["value_mse"]
        history.append({"epoch": epoch + 1, **validation})
        print(f"epoch {epoch + 1:02d}: val policy={validation['policy_accuracy']:.3f}, "
              f"top5={validation['policy_top5']:.3f}, value_mse={validation['value_mse']:.4f}")
        if objective < best_loss:
            best_loss = objective
            best_weights = {name: value.copy() for name, value in weights.items()}
    return best_weights, history


def main():
    parser = argparse.ArgumentParser(description="用完整 Alpha-Beta 教师训练小型 NumPy 五子棋网络")
    parser.add_argument("--games", type=int, default=24)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--output", default="models/tiny_policy_value.npz")
    parser.add_argument("--data-output", default="docs/nn_teacher_data.npz")
    parser.add_argument("--metrics-output", default="docs/nn_training_metrics.json")
    args = parser.parse_args()
    if min(args.games, args.depth, args.epochs) < 1:
        parser.error("games、depth、epochs 必须至少为 1")

    records = generate_records(args.games, args.depth, args.seed)
    print(f"教师基础局面：{len(records)}，整局数：{args.games + len(tactical_positions())}")
    data, split_by_game = encode_splits(records)
    split_games = {
        split: {key for key, value in split_by_game.items()
                if ("train" if value < 3 else "validation" if value == 3 else "test") == split}
        for split in ("train", "validation", "test")
    }
    if (split_games["train"] & split_games["validation"] or
            split_games["train"] & split_games["test"] or
            split_games["validation"] & split_games["test"]):
        raise RuntimeError("同一整局被泄漏到不同数据集")
    for split in data:
        print(split, len(data[split]["x"]))

    data_path = Path(args.data_output)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data_path, **{
        f"{split}_{name}": values for split, content in data.items()
        for name, values in content.items()
    })
    best_weights, history = train(data, args.epochs, args.seed)
    model = TinyPolicyValue(best_weights)
    output = Path(args.output)
    model.save(output)
    validation = metrics(best_weights, data["validation"])
    test = metrics(best_weights, data["test"])
    train_metrics = metrics(best_weights, data["train"])
    result = {
        "format_version": 1,
        "architecture": "4x15x15 -> tanh(64) -> policy(225), value(tanh)",
        "planes": ["current_player", "opponent", "empty", "last_move"],
        "teacher": {"algorithm": "alpha_beta_move", "depth": args.depth,
                    "tactical_depth": min(2, args.depth + 1), "vcf_depth": 3,
                    "deadline": None, "complete_fixed_depth_only": True},
        "seed": args.seed,
        "games": args.games,
        "curated_games": len(tactical_positions()),
        "base_positions": len(records),
        "augmentation": "eight board symmetries after whole-game split",
        "samples": {split: len(content["x"]) for split, content in data.items()},
        "train": train_metrics,
        "validation": validation,
        "test": test,
        "history": history,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "weights_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "default_enabled": False,
        "limitation": "小规模教师蒸馏，不代表超越教师或具有通用五子棋棋力",
    }
    metrics_path = Path(args.metrics_output)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    output.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    print("test", json.dumps(test, ensure_ascii=False))
    print(f"模型：{output}；指标：{metrics_path}")


if __name__ == "__main__":
    main()
