import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from scene_seek.models import ResidualRelevanceModel, RelevanceModel
from scene_seek.losses import within_video_ranking, objective
from scene_seek.decoding import decode_multi, decode_excess
from scene_seek.qvh import segment_targets


class V2Tests(unittest.TestCase):
    def test_untrained_residual_ranks_like_clip(self):
        torch.manual_seed(0)
        v = torch.nn.functional.normalize(torch.randn(2, 75, 512), dim=-1)
        q = torch.nn.functional.normalize(torch.randn(2, 512), dim=-1)
        m = ResidualRelevanceModel().eval()
        s = m(v, q, torch.ones(2, 75))
        clip = (v*q.unsqueeze(1)).sum(-1)
        self.assertTrue(torch.equal(s.argsort(-1), clip.argsort(-1)))

    def test_ranking_loss_prefers_correct_order(self):
        t = torch.tensor([[0., 1., 1., 0.]]); m = torch.ones(1, 4)
        good = within_video_ranking(torch.tensor([[-2., 2., 2., -2.]]), t, m)
        bad = within_video_ranking(torch.tensor([[2., -2., -2., 2.]]), t, m)
        self.assertLess(good, bad)

    def test_objective_runs_with_padding(self):
        m = ResidualRelevanceModel(width=16, layers=2)
        v = torch.randn(3, 10, 512); q = torch.randn(3, 512)
        mask = torch.ones(3, 10); mask[1, 7:] = 0
        loss, parts = objective(m, v, q, torch.rand(3, 10)*mask, mask, 1., 1.)
        loss.backward()
        self.assertEqual(set(parts), {'bce', 'rank', 'mismatch'})

    def test_replicate_padding_pilot(self):
        m = RelevanceModel('tcn', 8, 2, 0., 'replicate')
        out = m(torch.randn(2, 9, 512), torch.randn(2, 512), torch.ones(2, 9))
        self.assertEqual(out.shape, (2, 9))

    def test_multi_window_finds_long_event(self):
        edges = np.r_[np.arange(0, 150, 2), 150.]
        scores = np.zeros(75); scores[20:40] = 1.      # 40 s event at 40-80 s
        best = decode_multi(scores, edges, contrast=1.)[0]
        self.assertAlmostEqual(best[0], 40.); self.assertAlmostEqual(best[1], 80.)

    def test_excess_finds_event_of_any_length(self):
        edges = np.r_[np.arange(0, 150, 2), 150.]
        for a, b in [(3, 5), (20, 40), (10, 60)]:
            scores = np.full(75, .2); scores[a:b] = .6
            best = decode_excess(scores, edges, k=0.)[0]
            self.assertAlmostEqual(best[0], 2*a); self.assertAlmostEqual(best[1], 2*b)

    def test_segment_targets(self):
        t = segment_targets(10, [[2, 5]])
        np.testing.assert_allclose(t, [0, 1, .5, 0, 0])


if __name__ == '__main__':
    unittest.main()
