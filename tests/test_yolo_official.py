"""Contrôles CPU du transport P2 et de l’orchestration des graines."""

from hashlib import sha256
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from aquavision.detection.checkpoints import read_json
from aquavision.detection.dataset import SOURCE_METADATA, json_sha256
from aquavision.detection.restored import pack_development, prepare_restored
from aquavision.detection.series import progress_point, publish_progress, series_lock

ROOT = Path(__file__).resolve().parents[1]


class TestOfficialYOLO(unittest.TestCase):
    def test_series_progress_after_resuming_a_verified_seed(self):
        point = {"status": "train", "epoch": 21, "completed_epochs": 20, "batch": 150, "batches_per_epoch": 300,
                 "remaining_seconds": 1770}
        state = progress_point("classic", [42, 43, 44], 50, {42: {}}, 43, "train", point, 60)
        self.assertEqual(state["overall_percent"], 47.0)
        self.assertEqual(state["remaining_epoch_seconds_estimate"], 4770)
        self.assertEqual(state["verified_seeds"], [42])
        complete = progress_point("classic", [42, 43, 44], 50, {42: {}, 43: {}, 44: {}}, None, "complete", {})
        self.assertEqual(complete["overall_percent"], 100.0)
        self.assertEqual(complete["remaining_epoch_seconds_estimate"], 0)
        with TemporaryDirectory() as folder:
            output = Path(folder) / "status.json"
            publish_progress(output, state)
            publish_progress(output, complete)
            self.assertEqual(read_json(output), complete)

    def test_session_lock_rejects_a_second_controller_and_releases(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            with series_lock(base):
                with self.assertRaisesRegex(RuntimeError, "déjà active"):
                    with series_lock(base):
                        self.fail("Un deuxième contrôleur a acquis le verrou.")
            with series_lock(base):
                self.assertTrue((base / ".serie-yolo.lock").is_file())

    def test_series_verifies_and_continues_in_the_requested_order(self):
        with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
            import run_yolo_official as runner

        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            base = Path(folder)
            args = SimpleNamespace(base=base, condition="classic", seeds=[42, 43, 44], series="01")
            completed = []

            def finish(_args, seed, attached, *_):
                self.assertEqual(seed, 42 + len(completed))
                self.assertEqual(attached, ("archived-42.zip", "sha") if seed == 42 else None)
                for previous in completed:
                    self.assertTrue((base / f"controle-classic-s{previous}-01.json").exists())
                completed.append(seed)
                return {"measured_seconds_train_and_validation": 60}

            with patch.object(runner, "one_run", side_effect=finish), series_lock(base) as lock:
                runner.run_series(args, {42: ("archived-42.zip", "sha")}, {"official_epochs": 50}, {}, "commit", lock)
            self.assertEqual(completed, [42, 43, 44])
            result = read_json(base / "progression-classic-01.json")
            self.assertEqual((result["phase"], result["verified_seeds"], result["overall_percent"]),
                             ("complete", [42, 43, 44], 100.0))

    def test_p2_package_and_preparation_only_expose_development_files(self):
        pixels = BytesIO()
        Image.new("RGB", (16, 12)).save(pixels, format="PNG")
        image = pixels.getvalue()
        label = b"0 0.5 0.5 0.2 0.3\n"
        entries, rows = [], []
        with TemporaryDirectory() as folder:
            root = Path(folder)
            assembly = root / "assembly"
            for part in ("train", "val", "test"):
                row = {"id": part, "partition": part, "group": part, "objects": 1, "width": 16, "height": 12,
                       "path": f"trashcan/images/{part}/{part}.jpg", "label": f"trashcan/labels/{part}/{part}.txt"}
                rows.append(row)
                if part == "test":
                    continue
                image_path, label_path = f"images/{part}/{part}.png", f"labels/{part}/{part}.txt"
                for relative, content in ((image_path, image), (label_path, label)):
                    p = assembly / relative
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(content)
                entries.append({**{key: row[key] for key in ("id", "partition", "group", "width", "height")},
                                "method": "V1", "output": image_path, "label": label_path,
                                "output_sha256": sha256(image).hexdigest(), "label_sha256": sha256(label).hexdigest()})
            for name in SOURCE_METADATA:
                file = assembly / "provenance" / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text("{}")
            official = {"development_manifest_sha256": {"V1": json_sha256(entries)}}
            fake_frozen = rows, ["bag"], {r["id"]: sha256(label).hexdigest() for r in rows}, {}
            archive = root / "dataset.zip"
            with patch("aquavision.detection.restored.load_frozen", return_value=fake_frozen), patch(
                "aquavision.detection.restored.COUNTS", {"train": 1, "val": 1}
            ):
                pack_development(assembly, archive, entries, "V1", {}, {}, official)
                with ZipFile(archive) as z:
                    self.assertFalse(any(n.startswith(("images/test/", "labels/test/")) for n in z.namelist()))
                yaml, validation, audit = prepare_restored(archive, root / "work", "V1", {}, {}, official, 1)
                self.assertEqual(set(read_json(yaml)), {"train", "val", "names"})
                self.assertEqual([Path(v).name for v in validation], ["val.png"])
                self.assertEqual(audit["fixed_validation_examples"][0]["id"], "val")
                self.assertEqual(audit["checked_images"], 2)
                (Path(validation[0])).write_bytes(b"altered")
                with self.assertRaisesRegex(ValueError, "Image ou label modifié"):
                    prepare_restored(archive, root / "work", "V1", {}, {}, official)

    def test_p1_series_cannot_launch_seed_42_or_duplicate_a_seed(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            command = [sys.executable, str(ROOT / "scripts/run_yolo_official.py"), "--condition", "original",
                       "--source", str(path), "--base", str(path / "output"), "--weights", str(path / "coco.pt"),
                       "--approval", "AUTORISER_PHASE_5B", "--seeds"]
            for seeds in (["42"], ["43", "43"]):
                result = subprocess.run([*command, *seeds], capture_output=True, text=True, cwd=ROOT)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("graines indépendantes", result.stderr)
                self.assertFalse((path / "output").exists())
