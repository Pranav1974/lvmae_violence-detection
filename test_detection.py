"""Regressions for the legacy decoder contract and timestamp evaluation."""

import unittest
from argparse import Namespace

import torch
from torch.nn.functional import normalize

from data.event_span_masking import event_span_masking
from detection.evaluation import decode, evaluate
from detection.model import TemporalDetector, held_out_error, mil_loss, reconstruct, windows


class DetectionTests(unittest.TestCase):
    def test_window_coverage_and_short_video_gradient(self):
        self.assertEqual(list(windows(9, 6, 1)), [(0, 4, 0, 5), (4, 8, 3, 9), (8, 9, 7, 9)])
        model = TemporalDetector(8, hidden=4)
        logits = model(torch.randn(1, 8))
        loss = mil_loss(logits, 1, [(0, 5)])
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.head[0].weight.grad)

    def test_legacy_mask_restore_and_residual_coverage(self):
        from models_mae import MaskedAutoencoderViT

        torch.manual_seed(4)
        args = Namespace(num_patches=8, cos_loss=False)
        mae = MaskedAutoencoderViT(args=args, embed_dim=8, depth=1, num_heads=2,
                                   decoder_embed_dim=8, decoder_depth=1, decoder_num_heads=2)
        x = normalize(torch.randn(8, 8))
        packed = event_span_masking(x, 0.5)
        error, hidden = reconstruct(mae, x, packed)
        self.assertEqual(error.shape, (8,))
        self.assertEqual(hidden.tolist(), packed[1].bool().tolist())
        error[hidden].mean().backward()
        self.assertIsNotNone(mae.decoder_pred.weight.grad)
        changed = x.clone()
        changed[hidden] += 1
        changed_error, _ = reconstruct(mae, changed, packed)
        self.assertTrue(torch.equal(error[~hidden], changed_error[~hidden]))
        residual = held_out_error(mae, x)
        self.assertTrue(torch.isfinite(residual).all())
        self.assertTrue((residual[:, 1] == 1).all())
        self.assertEqual(held_out_error(mae, x[:1]).tolist(), [[0, 0]])
        detector = TemporalDetector(8, hidden=4, mae=mae, reconstruction=True)
        self.assertEqual(detector(torch.cat((x, x)), context=1).shape, (16,))

    def test_decode_gaps_and_frame_and_event_metrics(self):
        times = [(0, 1), (1, 2), (3, 4)]
        self.assertEqual(decode(times, [0.7, 0.8, 0.9], 0.5), [
            {"start": 0, "end": 2, "score": 0.8}, {"start": 3, "end": 4, "score": 0.9},
        ])
        scores = [0.1, 0.9, 0.1]
        segments = [dict(start=a, end=b, score=s) for (a, b), s in zip(times, scores)]
        record = dict(video="example", label=1, segments=segments, events=decode(times, scores, 0.5))
        result = evaluate([record], {"example": [(2, 4)]}, {"example": (2, 8)})
        self.assertEqual(result["frame_coverage"], 0.75)
        self.assertEqual(result["frame_pr_auc"], 1)
        self.assertEqual(result["events_by_tiou"]["0.5"]["ap"], 1)
        self.assertEqual(result["events_by_tiou"]["0.5"]["matched_end_mae_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
