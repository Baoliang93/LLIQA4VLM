"""Small deterministic tests for grouping, geometry, losses and score heads."""
import unittest
import numpy as np
import torch

from lliqa4vlm.losses import quality_loss, soft_srcc_loss
from lliqa4vlm.model import LoRAQKV, TaskQualityHead
from lliqa4vlm.views import crop_plan, image_views, pack_views
from PIL import Image


class CoreTests(unittest.TestCase):
    def test_lora_zero_initialization_and_gradient(self):
        base = torch.nn.Linear(8, 24)
        adapter = LoRAQKV(base, rank=2, alpha=4)
        x = torch.randn(3, 5, 8)
        self.assertTrue(torch.equal(base(x), adapter(x)))
        adapter(x).square().mean().backward()
        self.assertIsNone(adapter.base.weight.grad)
        self.assertGreater(float(adapter.q_b.grad.abs().sum()), 0)
        self.assertGreater(float(adapter.v_b.grad.abs().sum()), 0)

    def test_head_dims_and_total_are_feature_based(self):
        torch.manual_seed(7)
        head = TaskQualityHead().eval()
        task = head.task_features(torch.randn(2, 4, 256, 768))
        self.assertEqual(tuple(task.shape), (2, 4, 128))
        total, dims = head.scores(task)
        with torch.no_grad():
            for sub in head.sub:
                for parameter in sub.parameters():
                    parameter.add_(10)
        total2, dims2 = head.scores(task)
        self.assertTrue(torch.equal(total, total2))
        self.assertFalse(torch.equal(dims, dims2))

    def test_geometry_coverage_and_reproducible_shared_crops(self):
        for width, height in [(600, 400), (384, 384), (256, 256)]:
            for scale in crop_plan(width, height, 3, "scene-a"):
                w, h = scale["shape_wh"]
                covered = np.zeros((h, w), dtype=bool)
                for x1, y1, x2, y2 in scale["boxes_xyxy"]:
                    covered[y1:y2, x1:x2] = True
                self.assertTrue(covered.all())
        self.assertEqual(crop_plan(600, 400, 3, "a", 4), crop_plan(600, 400, 3, "a", 4))
        self.assertNotEqual(crop_plan(600, 400, 3, "a", 4), crop_plan(600, 400, 3, "a", 5))

    def test_deduplicated_single_square_view(self):
        image = Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8))
        pack = pack_views([image_views(image)], "cpu")
        self.assertEqual(tuple(pack["pixels"].shape), (1, 3, 256, 256))
        self.assertEqual(float(pack["view_weights"].sum()), 1)

    def test_missing_auxiliary_labels_and_rank_gradient(self):
        p = torch.tensor([.1, .2, .3, .4, .5, .6], requires_grad=True)
        d = torch.full((6, 4), .5, requires_grad=True)
        q = torch.tensor([10., 30., 20., 40., 60., 50.])
        dim = torch.full((6, 4), float("nan"))
        dim[0, 0] = 20
        loss, parts = quality_loss(p, d, q, dim, [6])
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(float(p.grad.abs().sum()), 0)
        self.assertEqual(int((d.grad != 0).sum()), 1)
        self.assertTrue(torch.allclose(loss.detach(), parts["main"].detach() + .2 * parts["aux"].detach()
            + .2 * parts["group_soft_srcc"].detach() + .2 * parts["batch_soft_srcc"].detach()))

    def test_whole_batch_loss_detects_group_offset(self):
        q = torch.tensor([10., 20., 30., 40., 50., 60., 65., 70., 75., 80., 85., 90.], dtype=torch.float64)
        p = torch.tensor([.1, .12, .14, .16, .18, .20, .60, .62, .64, .66, .68, .70], dtype=torch.float64)
        bad = p.clone(); bad[:6] += .5; bad[6:] -= .5
        self.assertTrue(torch.allclose(soft_srcc_loss(p, q, [6, 6]), soft_srcc_loss(bad, q, [6, 6])))
        self.assertGreater(float(soft_srcc_loss(bad, q, [12]) - soft_srcc_loss(p, q, [12])), .1)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
