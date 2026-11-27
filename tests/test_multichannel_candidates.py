import sys
import unittest
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from build_multichannel_candidates import (  # noqa: E402
    build_history_context,
    deduplicate_keep_last,
    fine_grained_features,
    normalize_route,
    select_top,
)

import numpy as np


class CandidateConstructionTests(unittest.TestCase):
    def test_deduplicate_keeps_most_recent_occurrence_order(self) -> None:
        self.assertEqual(deduplicate_keep_last([1, 2, 1, 3, 2], 3), [1, 3, 2])

    def test_select_top_is_deterministic_and_excludes_seen(self) -> None:
        scores = {3: 0.5, 2: 0.5, 1: 0.8, 4: 0.2}
        self.assertEqual(select_top(scores, {1}, 2), [(2, 0.5), (3, 0.5)])

    def test_normalize_route_records_one_based_rank(self) -> None:
        self.assertEqual(
            normalize_route([(8, 4.0), (9, 2.0)]),
            {8: (1, 1.0), 9: (2, 0.5)},
        )

    def test_fine_grained_features_use_candidate_conditioned_history(self) -> None:
        authors = np.array(["a", "b", "a"])
        tags = np.array(["x", "y", "x"])
        durations = np.array([1.0, 2.0, 1.5], dtype=np.float32)
        context = build_history_context([0, 1], authors, tags, durations)
        features = fine_grained_features(
            2, context, authors, tags, durations, {2: 3.0}, missing_distance=51
        )
        self.assertEqual(features["author_history_count"], 1.0)
        self.assertEqual(features["tag_history_count"], 1.0)
        self.assertEqual(features["author_last_distance"], 1.0)
        self.assertAlmostEqual(features["train_item_popularity_log"], np.log(4.0))


if __name__ == "__main__":
    unittest.main()
