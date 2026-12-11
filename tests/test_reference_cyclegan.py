"""Tests CPU facultatifs contre le checkout officiel épinglé."""

import json
import os
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from aquavision.training.cyclegan import run_training
from aquavision.training.reference_cyclegan import ReferenceTrainer
from aquavision.losses.cyclegan import color_loss, edge_loss
from aquavision.evaluation.reference_comparison import compare_variants, paired_summary


@unittest.skipUnless(os.getenv("AQUAVISION_UPSTREAM"), "Checkout CycleGAN officiel requis")
class ReferenceTest(unittest.TestCase):
    def test_official_step_and_resume_with_pool(self):
        torch.set_num_threads(1)
        config = json.loads(Path("configs/cyclegan_reference_v1.json").read_text())
        config.update(generator_width=4, discriminator_width=4, pool_size=2)
        upstream = Path(os.environ["AQUAVISION_UPSTREAM"])
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / f"{i}.png" for i in range(5)]
            for index, path in enumerate(paths):
                Image.new("RGB", (128, 128), (index * 40, 123, 23)).save(path)
            domains = {"A": paths[:2], "B": paths[2:4],
                       "val": [("sample", paths[0], paths[4])]}
            identity = {"mode": "smoke", "variant": "V1-reference"}
            first, second = root / "first", root / "second"
            first.mkdir()
            second.mkdir()
            direct = ReferenceTrainer(config, device, upstream, first)
            resumed = ReferenceTrainer(config, device, upstream, second)
            run_training(direct, domains, first, identity, 6, False)
            # Réinitialiser la graine avant le premier segment indépendant.
            run_training(ReferenceTrainer(config, device, upstream, second),
                         domains, second, identity, 3, False)
            run_training(resumed, domains, second, identity, 6, True)
            for key, tensor in direct.net.state_dict().items():
                self.assertTrue(torch.equal(tensor, resumed.net.state_dict()[key]), key)
            a, b = direct.state(), resumed.state()
            for key in a["pools"]:
                self.assertEqual(len(b["pools"][key]), 2)
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(a["pools"][key], b["pools"][key])))
            self.assertEqual(a["schedulers"], b["schedulers"])
            self.assertTrue((second / "best_psnr.pt").is_file())
            self.assertEqual(resumed.validation_generator(torch.zeros(1, 3, 128, 128)).shape,
                             (1, 3, 128, 128))

    def test_official_scheduler_limits(self):
        config = json.loads(Path("configs/cyclegan_reference_v1.json").read_text())
        config.update(generator_width=4, discriminator_width=4)
        trainer = ReferenceTrainer(config, torch.device("cpu"),
                                   Path(os.environ["AQUAVISION_UPSTREAM"]), Path("/tmp"))
        LR = trainer.schedulers["G"].lr_lambdas[0]
        for completed, expected in ((0, 1), (49, 1), (50, 50 / 51), (99, 1 / 51), (100, 0)):
            self.assertAlmostEqual(LR(completed), expected)

    def test_contours_only_change_generator_loss_and_resume(self):
        torch.set_num_threads(1)
        config = json.loads(Path("configs/cyclegan_reference_v1.json").read_text())
        config.update(generator_width=4, discriminator_width=4, pool_size=2)
        upstream = Path(os.environ["AQUAVISION_UPSTREAM"])
        device = torch.device("cpu")
        root = Path("/tmp")
        v1 = ReferenceTrainer(config, device, upstream, root)
        v2 = ReferenceTrainer({**config, "edge_weight": 1}, device, upstream, root)
        for key, tensor in v1.net.state_dict().items():
            self.assertTrue(torch.equal(tensor, v2.net.state_dict()[key]), key)
        a, b = [torch.rand(1, 3, 128, 128) * 2 - 1 for _ in range(2)]
        expected_ab = edge_loss(a, v1.net["G_A"](a)).item()
        expected_ba = edge_loss(b, v1.net["G_B"](b)).item()
        audit = v2.audit_regularizer(a, b, "edge")
        for direction, expected in (("AB", expected_ab), ("BA", expected_ba)):
            self.assertAlmostEqual(audit["directions"][direction]["edge_loss"], expected)
            self.assertGreater(audit["directions"][direction]["edge_gradient_l2"], 0)
        self.assertFalse(v2.generators.state)
        self.assertTrue(all(p.grad is None for p in v2.net.parameters()))
        losses_v1, losses_v2 = v1.step(a, b), v2.step(a, b)
        for key in losses_v1.keys() - {"G_total"}:
            self.assertEqual(losses_v1[key], losses_v2[key], key)
        self.assertAlmostEqual(losses_v2["G_total"],
                               losses_v1["G_total"] + expected_ab + expected_ba, places=5)
        for key in ("G_A", "G_B"):
            self.assertTrue(any(not torch.equal(p, q) for p, q in
                                zip(v1.net[key].parameters(), v2.net[key].parameters())))
        saved = v2.state()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "latest.pt"
            torch.save(saved, path)
            resumed = ReferenceTrainer(v2.config, device, upstream, root)
            expected = v2.step(a, b)
            resumed.restore(torch.load(path, weights_only=True))
            self.assertEqual(resumed.step(a, b), expected)
            for key, tensor in v2.net.state_dict().items():
                self.assertTrue(torch.equal(tensor, resumed.net.state_dict()[key]), key)


    def test_v3_adds_only_color_to_v2(self):
        torch.set_num_threads(1)
        config = json.loads(Path("configs/cyclegan_reference_v1.json").read_text())
        config.update(generator_width=4, discriminator_width=4, edge_weight=1)
        upstream = Path(os.environ["AQUAVISION_UPSTREAM"])
        device = torch.device("cpu")
        root = Path("/tmp")
        v2 = ReferenceTrainer(config, device, upstream, root)
        v3 = ReferenceTrainer({**config, "color_weight": 0.1}, device, upstream, root)
        for key, tensor in v2.net.state_dict().items():
            self.assertTrue(torch.equal(tensor, v3.net.state_dict()[key]), key)
        a, b = [torch.rand(1, 3, 128, 128) * 2 - 1 for _ in range(2)]
        expected = (color_loss(v2.net["G_A"](a), b).item(), color_loss(v2.net["G_B"](b), a).item())
        audit = v3.audit_regularizer(a, b, "color")
        for direction, value in zip(("AB", "BA"), expected):
            self.assertAlmostEqual(audit["directions"][direction]["color_loss"], value)
            self.assertAlmostEqual(audit["directions"][direction]["weighted_loss"], 0.1 * value)
            self.assertGreater(audit["directions"][direction]["color_gradient_l2"], 0)
        self.assertFalse(v3.generators.state)
        losses_v2, losses_v3 = v2.step(a, b), v3.step(a, b)
        for key in losses_v2.keys() - {"G_total"}:
            self.assertEqual(losses_v2[key], losses_v3[key], key)
        self.assertAlmostEqual(losses_v3["G_total"], losses_v2["G_total"] + 0.1 * sum(expected), places=5)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "v3.pt"
            torch.save(v3.state(), checkpoint)
            continued = v3.step(a, b)
            v3.restore(torch.load(checkpoint, weights_only=True))
            self.assertEqual(continued, v3.step(a, b))


class ReferenceComparisonTest(unittest.TestCase):
    def test_paired_comparison(self):
        self.assertEqual(paired_summary([0.8, -0.2, 0])["proportions"],
                         {"improved": 1 / 3, "degraded": 1 / 3, "tied": 1 / 3})
        config = json.loads(Path("configs/phase_03.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, reference = root / "raw.png", root / "ref.png"
            Image.new("RGB", (128, 128), (50, 50, 50)).save(raw)
            Image.new("RGB", (128, 128), (100, 100, 100)).save(reference)
            pairs = [(str(i), raw, reference) for i in range(4)]
            compare_variants(pairs, {"V1": torch.nn.Identity(), "V2": lambda x: x + 0.2},
                             root, {}, config)
            summary = json.loads((root / "summary.json").read_text())
            for metric in ("psnr_db", "ssim"):
                self.assertEqual(summary["paired"][f"V2_minus_V1_{metric}"]["improved"], 4)
                self.assertEqual(summary["paired"][f"V1_minus_brute_{metric}"]["tied"], 4)
            self.assertEqual([len(ids) for ids in summary["figures"].values()], [4, 4, 4])
            self.assertTrue((root / "revue_visuelle.csv").is_file())
            compare_variants(pairs, {"V1": torch.nn.Identity(), "V2": lambda x: x + 0.2,
                                     "V3": torch.nn.Identity()}, root, {}, config)
            summary = json.loads((root / "summary.json").read_text())
            self.assertEqual(summary["paired"]["V3_minus_V2_ssim"]["degraded"], 4)
            self.assertEqual(summary["paired"]["V3_minus_V1_ssim"]["tied"], 4)
            self.assertEqual(summary["paired"]["V3_minus_brute_ssim"]["tied"], 4)
