"""Vérifications CPU sur images fabriquées."""

import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from aquavision.data.cyclegan import display_image, load_image
from aquavision.losses.cyclegan import edge_loss, color_loss, generator_losses
from aquavision.training.cyclegan import Trainer, run_training


class CycleGANTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.config = json.loads(Path("configs/phase_02.json").read_text())
        self.config.update(model_width=4, residual_blocks=1, epochs=2)
        self.cpu = torch.device("cpu")

    def test_dimensions_losses_and_gradients(self):
        a = torch.rand(1, 3, 128, 128) * 2 - 1
        b = torch.rand_like(a) * 2 - 1
        for index, variant in enumerate(("V1", "V2", "V3")):
            trainer = Trainer(self.config, variant, self.cpu)
            _, terms, fake_a, fake_b = generator_losses(
                trainer.net, a, b, variant, self.config["weights"],
            )
            self.assertEqual(fake_a.shape, a.shape)
            self.assertEqual(fake_b.shape, b.shape)
            self.assertEqual(trainer.net["D_A"](a).shape, (1, 1, 14, 14))
            self.assertEqual(set(terms), set(("adversarial", "cycle", "identity", "edges", "color")[:3 + index]))
            for loss in ("edges", "color"):
                if loss in terms:
                    gradient, = torch.autograd.grad(terms[loss], fake_b, retain_graph=True)
                    self.assertTrue(torch.isfinite(gradient).all())
                    self.assertGreater(gradient.abs().sum().item(), 0)
            trainer.step(a, b)
        self.assertEqual(edge_loss(a, a).item(), 0)
        self.assertEqual(color_loss(a, a).item(), 0)

    def test_save_reload_and_continue(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = [root / f"image-{index}.png" for index in range(6)]
            for index, path in enumerate(paths):
                Image.new("RGB", (71, 43), (index * 29, 92, 173)).save(path)
            self.assertEqual(load_image(paths[0]).shape, (3, 128, 128))
            self.assertEqual(display_image(load_image(paths[0])).getpixel((0, 0)), (0, 92, 173))
            domains = {"A": paths[:2], "B": paths[2:4], "val": [("example", *paths[4:])]}
            left, right = root / "continuous", root / "resume"
            left.mkdir()
            right.mkdir()
            identity = {"mode": "smoke", "variant": "V3"}
            continuous = Trainer(self.config, "V3", self.cpu)
            run_training(continuous, domains, left, identity, 3, False)
            run_training(Trainer(self.config, "V3", self.cpu), domains, right, identity, 1, False)
            resumed = Trainer(self.config, "V3", self.cpu)
            report = run_training(resumed, domains, right, identity, 3, True)
            self.assertEqual(report["resumed_from_step"], 1)
            self.assertEqual(report["completed_steps"], 3)
            self.assertTrue((right / "val-000003.png").is_file())
            for key, value in continuous.net.state_dict().items():
                self.assertTrue(torch.equal(value, resumed.net.state_dict()[key]), key)
            for name in ("generators", "discriminators"):
                opt_a, opt_b = getattr(continuous, name), getattr(resumed, name)
                for key, state in opt_a.state_dict()["state"].items():
                    for field, value in state.items():
                        self.assertTrue(torch.equal(value, opt_b.state_dict()["state"][key][field]))
