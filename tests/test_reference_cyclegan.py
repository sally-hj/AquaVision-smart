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
