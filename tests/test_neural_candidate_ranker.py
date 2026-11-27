import sys
import unittest
from pathlib import Path

import torch


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from train_neural_candidate_ranker import (
    CandidateDIN,
    CandidateFieldRankMixer,
    CandidateMultiRouteRankMixer,
)


class NeuralCandidateRankerTests(unittest.TestCase):
    def setUp(self):
        self.cardinalities = [20, 30, 4, 5, 6, 7, 4, 5, 4, 6]
        self.dimensions = [16, 16, 4, 4, 8, 12, 4, 8, 4, 8]
        self.categorical = torch.stack(
            [torch.randint(1, cardinality, (3,)) for cardinality in self.cardinalities], dim=1
        )
        self.numeric = torch.randn(3, 19)
        self.history = torch.randint(1, 30, (3, 50))

    def test_candidate_din_forward_shape(self):
        model = CandidateDIN(self.cardinalities, self.dimensions, self.numeric.shape[1])
        self.assertEqual(tuple(model(self.categorical, self.numeric, self.history).shape), (3,))

    def test_wide_din_matches_multi_route_parameter_count(self):
        fine_numeric_size = 29
        wide_din = CandidateDIN(
            self.cardinalities, self.dimensions, fine_numeric_size, hidden_size=410
        )
        multi_route = CandidateMultiRouteRankMixer(
            self.cardinalities,
            self.dimensions,
            fine_numeric_size,
            structural_numeric_size=6,
        )
        wide_count = sum(parameter.numel() for parameter in wide_din.parameters())
        route_count = sum(parameter.numel() for parameter in multi_route.parameters())
        self.assertLess(abs(wide_count - route_count), 100)

    def test_candidate_field_rankmixer_has_valid_tokens(self):
        model = CandidateFieldRankMixer(
            self.cardinalities,
            self.dimensions,
            self.numeric.shape[1],
            structural_numeric_size=6,
        )
        self.assertEqual(model.num_tokens, 14)
        self.assertEqual(model.TOKEN_DIM % model.num_tokens, 0)
        output = model(self.categorical, self.numeric, self.history)
        self.assertEqual(tuple(output.shape), (3,))
        output.sum().backward()

    def test_multi_route_rankmixer_preserves_route_tokens(self):
        model = CandidateMultiRouteRankMixer(
            self.cardinalities,
            self.dimensions,
            self.numeric.shape[1],
            structural_numeric_size=6,
        )
        self.assertEqual(model.num_tokens, 18)
        self.assertFalse(model.has_match_token)
        self.assertEqual(tuple(model(self.categorical, self.numeric, self.history).shape), (3,))

        fine_model = CandidateMultiRouteRankMixer(
            self.cardinalities,
            self.dimensions,
            numeric_size=29,
            structural_numeric_size=6,
        )
        self.assertEqual(fine_model.num_tokens, 19)
        self.assertTrue(fine_model.has_match_token)


if __name__ == "__main__":
    unittest.main()
