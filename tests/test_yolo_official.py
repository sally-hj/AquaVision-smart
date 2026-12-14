"""Contrôles CPU du transport P2 et de l’orchestration des graines."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from aquavision.detection.checkpoints import read_json
from aquavision.detection.dataset import SOURCE_METADATA, json_sha256
from aquavision.detection.restored import pack_development, prepare_restored

ROOT = Path(__file__).resolve().parents[1]


class TestOfficialYOLO(unittest.TestCase):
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
