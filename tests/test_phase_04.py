"""Vérifications CPU de géométrie, sélection, sauvegarde et reprise."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from aquavision.evaluation.uieb import write_json
from aquavision.generation.batches import build_batch, image_identity, verify_batch
from aquavision.generation.restoration import estimate, restore
from aquavision.generation.trashcan import choose_pilot, label_boxes


class Phase04Test(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = json.loads(Path("configs/phase_04.json").read_text())
        self.device = torch.device("cpu")

    def test_tiles_and_native_preserve_identity_even_at_borders(self):
        rng = np.random.default_rng(42)
        for h, w in ((270, 480), (360, 480), (16, 15)):
            rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            for strategy in ("tiles", "native"):
                output = restore(rgb, torch.nn.Identity(), strategy, self.config["geometry"], self.device)
                self.assertTrue(np.array_equal(output, rgb), strategy)

    def items(self, root, partitions):
        rows, labels = [], {}
        for index, partition in enumerate(partitions):
            i = str(index)
            path, label = root / f"image-{i}.png", root / f"label-{i}.txt"
            width, height = (39, 23) if index % 2 == 0 else (39, 18)
            rgb = np.random.default_rng(index).integers(0, 256, (height, width, 3), dtype=np.uint8)
            Image.fromarray(rgb).save(path)
            label.write_bytes(b"0 0.5 0.5 0.25 0.25\n")
            rows.append({"id": i, "group": i, "source_group": i, "partition": partition,
                         "path": path.name, "label": label.name, "sha256": sha256(path.read_bytes()).hexdigest(),
                         "width": width, "height": height, "objects": 1})
            labels[i] = sha256(label.read_bytes()).hexdigest()
        return rows, labels

    def test_pilot_sampling_uses_no_test_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows, _ = self.items(root, ["train"] * 8 + ["val"] * 8)
            rows.append({"id": "inaccessible", "partition": "test"})
            self.config["pilot"]["per_partition"] = 4
            first = choose_pilot(root, rows, self.config)
            self.assertEqual(first, choose_pilot(root, rows, self.config))
            self.assertEqual(Counter(item["partition"] for item in first), {"train": 4, "val": 4})
            self.assertEqual(len({tuple(item["format"]) for item in first}), 2)

    def test_label_bytes_and_batch_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows, labels = self.items(root, ["train", "train"])
            plan = root / "plan.json"
            write_json(plan, {"strategy": "tiles"})
            digest = sha256(plan.read_bytes()).hexdigest()
            spec = {"name": "test-batch", "method": "V1", "strategy": "tiles", "plan_sha256": digest}
            checkpoint = {"step": 11840}
            args = {"config": self.config, "checkpoint": checkpoint, "spec": spec}
            out = root / "out"
            model = {"V1": torch.nn.Identity()}
            def fail_after_first(rgb, *args):
                if (out / "en-cours/test-batch/image-0").exists():
                    raise InterruptedError("simulation")
                return rgb
            with patch("aquavision.generation.batches.restore_image", side_effect=fail_after_first):
                with self.assertRaises(InterruptedError):
                    build_batch(root, out, rows, labels, args, plan, model, self.device)
            with patch("aquavision.generation.batches.restore_image", side_effect=lambda rgb, *args: rgb) as action:
                bundle = build_batch(root, out, rows, labels, args, plan, model, self.device)
                self.assertEqual(action.call_count, 1)
            expected = [image_identity(r, labels[r["id"]], "V1", "tiles", checkpoint, digest) for r in rows]
            self.assertEqual(len(verify_batch(bundle, spec, expected)), 2)
            self.assertEqual(list((out / "en-cours/test-batch").iterdir()), [])
            with ZipFile(bundle) as archive:
                self.assertEqual(archive.read(expected[0]["label"]), (root / rows[0]["label"]).read_bytes())
                expanded = root / "expanded"
                archive.extractall(expanded)
            self.assertEqual(verify_batch(expanded, spec, expected), verify_batch(bundle, spec, expected))
            with patch("aquavision.generation.batches.restore_image") as action:
                self.assertEqual(bundle, build_batch(root, out, rows, labels, args, plan, model, self.device))
                action.assert_not_called()
            bad = root / "corrupted.zip"
            with ZipFile(bundle) as src, ZipFile(bad, "w") as dst:
                for name in src.namelist():
                    dst.writestr(name, b"invalid" if name == expected[0]["output"] else src.read(name))
            with self.assertRaisesRegex(ValueError, "corrompue"):
                verify_batch(bad, spec, expected)
            with self.assertRaises(ValueError):
                label_boxes(b"14 0.4 0.4 0.1 0.1\n", rows[0], self.config["classes"])

    def test_storage_estimates_use_training_formats_for_test(self):
        rows = [{"width": 480, "height": 270, "partition": part} for part in ("train", "val", "test")]
        measurements = [{"method": "V1", "strategy": "tiles", "bytes": size, "label_bytes": 10,
                         "seconds_generation": 1, "seconds_png": 1, "width": 480, "height": 270,
                         "partition": part, "gpu_peak_allocated_bytes": 100, "gpu_peak_reserved_bytes": 200}
                        for size, part in ((100, "train"), (300, "val"))]
        estimate_v1 = estimate(rows, measurements)["by_method"]["V1-tiles"]
        self.assertEqual(estimate_v1["totals"]["bytes"], 600)
        self.assertEqual(estimate_v1["per_partition"]["test"]["bytes"], 200)
