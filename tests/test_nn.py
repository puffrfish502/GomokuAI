import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.board import BLACK, WHITE, Board

try:
    import numpy as np
except ImportError:
    np = None

from src.nn import NNError, TinyPolicyValue, load_model
from src.search import SearchOptions, iterative_deepening_move


def small_weights(seed=7):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, 0.01, (900, 64)).astype(np.float32),
        "b1": np.zeros(64, dtype=np.float32),
        "Wp": rng.normal(0, 0.01, (64, 225)).astype(np.float32),
        "bp": np.zeros(225, dtype=np.float32),
        "Wv": rng.normal(0, 0.01, (64, 1)).astype(np.float32),
        "bv": np.zeros(1, dtype=np.float32),
    }


@unittest.skipUnless(np is not None, "NumPy 未安装")
class TestTinyPolicyValue(unittest.TestCase):
    def test_features_value_and_masked_policy(self):
        board = Board.from_moves([(7, 7), (7, 8), (8, 8)])
        model = TinyPolicyValue(small_weights())
        own = model.features(board, BLACK).reshape(4, 15, 15)
        other = model.features(board, WHITE).reshape(4, 15, 15)
        self.assertEqual(own[0, 7, 7], 1)
        self.assertEqual(own[1, 7, 8], 1)
        self.assertEqual(other[0, 7, 8], 1)
        self.assertEqual(own[3, 8, 8], 1)
        self.assertTrue(-1 <= model.value(board, BLACK) <= 1)
        moves = [(6, 7), (7, 6), (7, 7)]
        with self.assertRaises(NNError):
            model.policy(board, moves)
        policy = model.policy(board, moves[:2])
        self.assertEqual(set(policy), set(moves[:2]))
        self.assertAlmostEqual(sum(policy.values()), 1.0)
        self.assertTrue(all(np.isfinite(value) for value in policy.values()))

    def test_save_load_and_metadata_verification(self):
        model = TinyPolicyValue(small_weights())
        board = Board.from_moves([(7, 7), (7, 8)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            model.save(path)
            expected = model.policy(board, [(6, 7), (8, 8)])
            loaded = load_model(path, verify_metadata=False)
            self.assertEqual(loaded.policy(board, [(6, 7), (8, 8)]), expected)
            metadata = {"weights_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
            self.assertEqual(load_model(path).value(board, BLACK), model.value(board, BLACK))
            metadata["weights_sha256"] = "0" * 64
            path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaises(NNError):
                load_model(path)

    def test_invalid_shapes_and_values_are_rejected(self):
        weights = small_weights()
        weights["Wp"] = np.zeros((2, 2), dtype=np.float32)
        with self.assertRaises(NNError):
            TinyPolicyValue(weights)
        weights = small_weights()
        weights["bv"][0] = np.nan
        with self.assertRaises(NNError):
            TinyPolicyValue(weights)

    def test_real_model_can_drive_root_policy_and_mixed_eval(self):
        board = Board.from_moves([(7, 7), (7, 8), (8, 8)])
        model = TinyPolicyValue(small_weights())
        stats = {"nodes": 0, "cutoffs": 0}
        move, _, completed, _, _, _ = iterative_deepening_move(
            board, 2, 5.0, radius=1, stats=stats,
            options=SearchOptions(nn_model=model, use_nn_prior=True,
                                  use_nn_eval=True, qsearch_depth=1,
                                  nn_eval_calls=3))
        self.assertTrue(board.is_empty(*move))
        self.assertEqual(completed, 2)
        self.assertEqual(stats["nn_policy_calls"], 1)
        self.assertLessEqual(stats["nn_eval_attempts"], 3)
        self.assertEqual(stats["nn_eval_failures"], 0)


class TestOptionalDependency(unittest.TestCase):
    def test_default_search_does_not_import_nn_module(self):
        code = ("import sys; import src.search; "
                "assert 'src.nn' not in sys.modules; "
                "from src.board import Board; "
                "from src.search import alpha_beta_move; "
                "assert alpha_beta_move(Board(), 1)[0] == (7, 7)")
        subprocess.run([sys.executable, "-c", code], check=True, timeout=20)


if __name__ == "__main__":
    unittest.main()
