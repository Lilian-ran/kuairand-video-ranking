import sys
import unittest
from pathlib import Path

import pandas as pd
import torch


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from train_route_hard_ranker import (
    FunnelCandidateDIN,
    MultiTaskCandidateDIN,
    add_query_relative_features,
    query_listwise_loss,
    query_pairwise_loss,
    route_hard_sample,
)


class RouteHardRankerTests(unittest.TestCase):
    def test_funnel_probability_obeys_click_chain(self):
        model = FunnelCandidateDIN([10, 20], [4, 6], numeric_size=3, hidden_size=12)
        categorical = torch.tensor([[1, 2], [2, 3]])
        numeric = torch.randn(2, 3)
        history = torch.tensor([[1, 2, 0], [3, 0, 0]])
        click_logit, conditional_logit, joint = model.forward_funnel(
            categorical, numeric, history
        )
        self.assertTrue(torch.all(joint <= torch.sigmoid(click_logit)))
        self.assertTrue(torch.all(joint <= torch.sigmoid(conditional_logit)))
        (joint.mean() + click_logit.mean()).backward()
        self.assertIsNotNone(model.click_head.weight.grad)
        self.assertIsNotNone(model.post_click_long_view_head.weight.grad)

    def test_multitask_din_returns_two_trainable_heads(self):
        model = MultiTaskCandidateDIN([10, 20], [4, 6], numeric_size=3, hidden_size=12)
        categorical = torch.tensor([[1, 2], [2, 3]])
        numeric = torch.randn(2, 3)
        history = torch.tensor([[1, 2, 0], [3, 0, 0]])
        main, auxiliary = model.forward_multitask(categorical, numeric, history)
        self.assertEqual(tuple(main.shape), (2,))
        self.assertEqual(tuple(auxiliary.shape), (2,))
        (main.mean() + auxiliary.mean()).backward()
        self.assertIsNotNone(model.long_view_head.weight.grad)
        self.assertIsNotNone(model.duration_advantage_head.weight.grad)

    def test_query_relative_features_use_only_same_query_route(self):
        frame = pd.DataFrame(
            {
                "query_user_id": [1, 1, 2],
                **{
                    f"{route}_hit": [1, 1, 1]
                    for route in ("itemcf", "transition", "content", "popularity")
                },
                **{
                    f"{route}_score": [2.0, 1.0, 10.0]
                    for route in ("itemcf", "transition", "content", "popularity")
                },
            }
        )
        enriched = add_query_relative_features(frame)
        self.assertEqual(enriched.loc[0, "itemcf_score_to_query_best"], 1.0)
        self.assertEqual(enriched.loc[1, "itemcf_score_to_query_best"], 0.5)
        self.assertEqual(enriched.loc[2, "itemcf_score_to_query_best"], 1.0)

    def test_listwise_loss_rewards_positive_above_negatives(self):
        labels = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0])
        query_ids = torch.tensor([0, 0, 0, 1, 1])
        good = query_listwise_loss(
            torch.tensor([2.0, 0.0, -1.0, 1.0, -1.0]), labels, query_ids
        )
        bad = query_listwise_loss(
            torch.tensor([-1.0, 0.0, 2.0, -1.0, 1.0]), labels, query_ids
        )
        self.assertLess(float(good), float(bad))

    def test_pairwise_loss_rewards_positive_above_negative(self):
        labels = torch.tensor([1.0, 0.0])
        query_ids = torch.tensor([0, 0])
        weights = torch.ones(2)
        good = query_pairwise_loss(torch.tensor([2.0, -1.0]), labels, query_ids, weights)
        bad = query_pairwise_loss(torch.tensor([-1.0, 2.0]), labels, query_ids, weights)
        self.assertLess(float(good), float(bad))

    def test_score_weighted_pairwise_focuses_high_negative(self):
        labels = torch.tensor([1.0, 0.0, 0.0])
        query_ids = torch.tensor([0, 0, 0])
        weights = torch.ones(3)
        logits = torch.tensor([1.0, 0.9, -2.0])
        uniform = query_pairwise_loss(logits, labels, query_ids, weights)
        focused = query_pairwise_loss(
            logits,
            labels,
            query_ids,
            weights,
            mode="score_weighted",
            temperature=0.5,
        )
        self.assertGreater(float(focused), float(uniform))

    def test_route_sampler_keeps_positive_and_hard_negatives(self):
        rows = []
        for item in range(16):
            row = {
                "query_user_id": 1,
                "video_id": item,
                "label": int(item == 0),
                "source_count": 2 if item in (1, 2) else 1,
            }
            for route_index, route in enumerate(("itemcf", "transition", "content", "popularity")):
                hit = item > 0 and item % 4 == route_index
                row[f"{route}_hit"] = int(hit)
                row[f"{route}_rank"] = item if hit else 101
                row[f"{route}_score"] = 1.0 / (item + 1) if hit else 0.0
            rows.append(row)
        sampled, report = route_hard_sample(
            pd.DataFrame(rows), 10, seed=42, hard_negative_ratio=0.5
        )
        self.assertEqual(int(sampled["label"].sum()), 1)
        self.assertEqual(int((sampled["label"] == 0).sum()), 10)
        self.assertEqual(report["queries"], 1)


if __name__ == "__main__":
    unittest.main()
