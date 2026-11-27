import sys
import unittest
from pathlib import Path

import torch


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from rankmixer import CompactRankMixerBlock, PerTokenFFN, RankMixerTokenMixing


class RankMixerTests(unittest.TestCase):
    def test_token_mixing_matches_paper_rewiring(self) -> None:
        inputs = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)
        actual = RankMixerTokenMixing(num_tokens=2, token_dim=4)(inputs)
        expected = torch.tensor([[[0.0, 1.0, 4.0, 5.0], [2.0, 3.0, 6.0, 7.0]]])
        torch.testing.assert_close(actual, expected)

    def test_invalid_token_dimension_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RankMixerTokenMixing(num_tokens=3, token_dim=8)

    def test_per_token_parameters_are_independent(self) -> None:
        module = PerTokenFFN(num_tokens=6, token_dim=24, expansion=2)
        self.assertEqual(tuple(module.weight_up.shape), (6, 24, 48))
        self.assertEqual(tuple(module.weight_down.shape), (6, 48, 24))

    def test_batched_matmul_matches_explicit_token_ffns(self) -> None:
        torch.manual_seed(7)
        module = PerTokenFFN(num_tokens=3, token_dim=6, expansion=2)
        inputs = torch.randn(5, 3, 6)
        actual = module(inputs)
        expected_tokens = []
        for token in range(3):
            hidden = module.activation(
                inputs[:, token] @ module.weight_up[token] + module.bias_up[token]
            )
            expected_tokens.append(
                hidden @ module.weight_down[token] + module.bias_down[token]
            )
        expected = torch.stack(expected_tokens, dim=1)
        torch.testing.assert_close(actual, expected)

    def test_block_shape_and_gradients(self) -> None:
        block = CompactRankMixerBlock(num_tokens=6, token_dim=24, expansion=2)
        inputs = torch.randn(4, 6, 24, requires_grad=True)
        outputs = block(inputs)
        self.assertEqual(tuple(outputs.shape), (4, 6, 24))
        self.assertTrue(torch.isfinite(outputs).all())
        outputs.square().mean().backward()
        self.assertIsNotNone(inputs.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all())


if __name__ == "__main__":
    unittest.main()
