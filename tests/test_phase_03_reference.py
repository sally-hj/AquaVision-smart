"""Contrôles CPU du nouveau profil à partir de données artificielles."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from aquavision.evaluation.group_statistics import METHODS, aggregate
from aquavision.evaluation.uieb import evaluate, feature, restore_all


def config():
    root = Path(__file__).resolve().parents[1]
    return {**json.loads((root / "configs/phase_03.json").read_text()),
            **json.loads((root / "configs/phase_03_reference.json").read_text())}


class ReferenceEvaluationTest(unittest.TestCase):
    def test_group_comparisons_include_sd_and_exact_ties(self):
        groups = {"one": "A", "two": "A", "three": "B"}
        cfg = config()
        scores = {(i, m): dict.fromkeys(("psnr", "ssim", "uiqm", "uciqe"),
                                       float((4 if i == "three" else 1) + (m == "V3")))
                  for i in groups for m in METHODS}
        report = aggregate(scores, groups, cfg["bootstrap"], cfg["comparisons"])
        self.assertAlmostEqual(report["methods"]["V2"]["psnr"]["std"], np.sqrt(3))
        self.assertEqual(report["comparisons"]["V3_minus_V2"]["psnr"]["ci"], [1, 1])
        self.assertEqual(report["comparisons"]["V3_minus_V2"]["ssim"]["percent"]["improved"], 100)
        self.assertEqual(report["comparisons"]["V1_minus_classic"]["psnr"]["tied"], 3)
        scores["one", "V2"]["psnr"] = scores["one", "V3"]["psnr"] = float("inf")
        psnr = aggregate(scores, groups, cfg["bootstrap"], cfg["comparisons"])["comparisons"]["V3_minus_V2"]["psnr"]
        self.assertEqual(psnr["tied"], 1)
        self.assertEqual(psnr["improved"], 2)
        self.assertIsNone(psnr["ci"])

    def test_test_command_refuses_missing_approval_before_reading_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "uieb-reference-100-check"
            script = Path(__file__).resolve().parents[1] / "scripts/reevaluate_uieb_reference.py"
            result = subprocess.run([sys.executable, str(script), "test", "--output", str(target)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("Le test reste fermé", result.stderr)
            self.assertFalse(target.exists())

    def test_resume_reuses_checked_pngs_and_writes_reports(self):
        from aquavision.evaluation.uieb_report import export_report

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "out"
            output.mkdir()
            raw, ref = root / "raw.png", root / "ref.png"
            rgb = np.random.default_rng(5).integers(0, 256, (128, 128, 3), dtype=np.uint8)
            Image.fromarray(rgb).save(raw)
            Image.fromarray(255 - rgb).save(ref)
            rows = [({"id": f"i{i}", "group": f"g{i//2}", "path": raw.name, "reference": ref.name,
                      "sha256": "mock-raw", "reference_sha256": "mock-ref"}, raw, ref) for i in range(6)]
            models = {"V1": torch.nn.Identity(), "V2": torch.nn.Identity(), "V3": torch.nn.Identity()}
            cfg = config()
            plan = {"checkpoints": {}, "representative_ids": [f"i{i}" for i in range(6)],
                    "calibration": {"train_paths": [raw.name], "threshold": -1.0}}
            pool = np.stack([feature(rgb, cfg["neighbors"])])
            args = (root, output, rows, models, cfg, plan, pool, torch.device("cpu"))
            cache = output / "_pairs"
            def first_then_interrupt(*model_args):
                if (cache / "i0.json").exists():
                    raise KeyboardInterrupt
                return restore_all(*model_args)
            with patch("aquavision.evaluation.uieb.restore_all", side_effect=first_then_interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    evaluate(*args, cache=cache)
            self.assertEqual([p.name for p in cache.iterdir()], ["i0.json"])
            with patch("aquavision.evaluation.uieb.restore_all", wraps=restore_all) as action:
                evaluate(*args, cache=cache)
                self.assertEqual(action.call_count, 5)
            self.assertEqual(json.loads((output / "execution.json").read_text())["pairs_reused"], 1)
            export_report(output)
            with (output / "comparisons.csv").open() as file:
                self.assertEqual(len(list(csv.DictReader(file))), 36)
            for figure in ("distributions.png", "distributions.pdf", "comparaisons-psnr.png",
                           "comparaisons-psnr.pdf", "representative.png", "neighbors-closest.png"):
                self.assertGreater((output / "figures" / figure).stat().st_size, 0)
            (output / "images/raw/i0.png").write_bytes(b"invalidated")
            with self.assertRaisesRegex(ValueError, "cache incompatible"):
                evaluate(*args, cache=cache)
