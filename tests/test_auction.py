import unittest

from agora import AuctionConfig, Bid, CostProfile, select_winner


class AuctionTests(unittest.TestCase):
    def test_highest_score_wins(self):
        bids = [
            Bid("b", 0.9, 0.9, 0.4, 0.8),
            Bid("a", 0.8, 0.8, 0.1, 0.7),
        ]
        self.assertEqual(select_winner(bids).agent_id, "b")

    def test_cost_sensitivity_can_change_ranking(self):
        expensive = CostProfile(1.0, 1.0, 50.0)
        cheap = CostProfile(0.1, 0.1, 200.0)
        quality_first = AuctionConfig(gamma=1.0, beta=0.001)
        cost_first = AuctionConfig(gamma=1.0, beta=0.5)

        quality_gap = quality_first.score(
            0.9, quality_first.normalized_cost(expensive)
        ) - quality_first.score(0.8, quality_first.normalized_cost(cheap))
        cost_gap = cost_first.score(
            0.9, cost_first.normalized_cost(expensive)
        ) - cost_first.score(0.8, cost_first.normalized_cost(cheap))

        self.assertGreater(quality_gap, 0)
        self.assertLess(cost_gap, 0)


if __name__ == "__main__":
    unittest.main()

