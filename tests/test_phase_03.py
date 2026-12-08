"""Contrôles sur données artificielles, sans lecture des images du test UIEB."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from aquavision.evaluation.group_statistics import METHODS, aggregate
from aquavision.evaluation.image_quality import classic_restore, score_image
from aquavision.evaluation.uieb import evaluate, feature, test_pairs


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(Path("configs/phase_03.json").read_text())

    def test_metrics_and_constant_channels(self):
        black = np.zeros((128, 128, 3), dtype=np.uint8)
        identical = score_image(black, black, self.cfg)
        self.assertEqual(identical, {"psnr": float("inf"), "ssim": 1, "uiqm": 0, "uciqe": 0})
        white = np.full_like(black, 255)
        self.assertEqual(score_image(black, white, self.cfg)["psnr"], 0)
        enhanced = classic_restore(black, self.cfg["gray_world"], self.cfg["clahe"])
        self.assertEqual(enhanced.shape, black.shape)
        self.assertEqual(enhanced.dtype, black.dtype)

    def test_paired_groups_and_alignment(self):
        groups = {"one": "A", "two": "A", "three": "B"}
        scores = {(i, m): {"psnr": (10 if i == "three" else 1) + (m != "raw"),
                           "ssim": 0.5, "uiqm": 0.1, "uciqe": 0.2}
                  for i in groups for m in METHODS}
        report = aggregate(scores, groups, self.cfg["bootstrap"])
        self.assertEqual(report["groups"], 2)
        self.assertEqual(report["methods"]["raw"]["psnr"]["mean"], 4)
        self.assertEqual(report["methods"]["V1"]["paired_psnr_gain_db"]["ci"], [1, 1])
        scores["one", "raw"]["psnr"] = float("inf")
        self.assertIsNone(aggregate(scores, groups, self.cfg["bootstrap"])["methods"]["V1"]
                          ["paired_psnr_gain_db"]["mean"])
        del scores["one", "classic"]
        with self.assertRaisesRegex(ValueError, "désalignées"):
            aggregate(scores, groups, self.cfg["bootstrap"])

    def test_test_pairs_match_id_and_report_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = [{"id": f"id-{i:03}", "partition": "test",
                         "path": f"raw-{i}", "reference": f"ref-{i}"} for i in reversed(range(150))]
            (root / "uieb_manifest.json").write_text(json.dumps(manifest))
            (root / "FROZEN.json").write_text(json.dumps({"manifest_sha256": {"uieb_manifest.json": "dummy"}}))
            with patch("aquavision.evaluation.uieb.sha256", return_value="dummy"), patch(
                "aquavision.evaluation.uieb.checked_path", side_effect=lambda _, row, key: row[key]
            ):
                rows = test_pairs(root, "dummy")
                self.assertEqual(len(rows), 150)
                self.assertEqual(rows[42][1:], ("raw-42", "ref-42"))
            with patch("aquavision.evaluation.uieb.sha256", return_value="dummy"):
                with self.assertRaisesRegex(FileNotFoundError, "raw-0"):
                    test_pairs(root, "dummy")

    def test_artificial_export_includes_all_conditions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "out"
            output.mkdir()
            raw, ref = root / "raw.png", root / "ref.png"
            rgb = np.random.default_rng(5).integers(0, 256, (128, 128, 3), dtype=np.uint8)
            Image.fromarray(rgb).save(raw)
            Image.fromarray(255 - rgb).save(ref)
            pairs = [({"id": f"i{i}", "group": f"g{i}", "path": raw.name, "reference": ref.name,
                       "sha256": "mock-raw", "reference_sha256": "mock-ref"}, raw, ref) for i in range(6)]
            model = {name: torch.nn.Identity() for name in METHODS[2:]}
            plan = {"checkpoints": {}, "calibration": {"train_paths": [raw.name], "threshold": 0.01}}
            pool = np.stack([feature(rgb, self.cfg["neighbors"])])
            evaluate(root, output, pairs, model, self.cfg, plan, pool, torch.device("cpu"))
            self.assertEqual(len(list((output / "images").glob("*/*.png"))), 36)
            self.assertEqual(len((output / "scores.csv").read_text().splitlines()), 31)
            self.assertTrue((output / "figures/representative.png").exists())
