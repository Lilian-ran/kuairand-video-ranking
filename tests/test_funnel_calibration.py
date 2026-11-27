import sys
import unittest
from pathlib import Path

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from calibrate_funnel_alpha import funnel_log_score, select_alpha


class FunnelCalibrationTests(unittest.TestCase):
    def test_hr50_guardrail_is_binding(self):
        rows = [
            {"alpha": 0.0, "hr@50": 0.38, "ndcg@10": 0.12, "hr@10": 0.23},
            {"alpha": 0.5, "hr@50": 0.42, "ndcg@10": 0.11, "hr@10": 0.18},
        ]
        self.assertEqual(select_alpha(rows, minimum_hr50=0.40)["alpha"], 0.5)
        with self.assertRaises(ValueError):
            select_alpha(rows, minimum_hr50=0.45)

    def test_zero_alpha_ignores_click_probability(self):
        click = np.array([0.1, 0.9])
        conditional = np.array([0.7, 0.7])
        score = funnel_log_score(click, conditional, alpha=0.0)
        self.assertAlmostEqual(float(score[0]), float(score[1]))

    def test_positive_alpha_rewards_click_probability(self):
        click = np.array([0.1, 0.9])
        conditional = np.array([0.7, 0.7])
        score = funnel_log_score(click, conditional, alpha=0.5)
        self.assertLess(float(score[0]), float(score[1]))


if __name__ == "__main__":
    unittest.main()
