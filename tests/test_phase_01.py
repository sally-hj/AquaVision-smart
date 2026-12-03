"""Vérifications CPU sur de petits fichiers artificiels."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image

from aquavision.data.archives import ARCHIVES, archive_size
from aquavision.data.grouping import verify_groups
from aquavision.data.preparation import prepare
from aquavision.data.trashcan import audit_trashcan, yolo_box
from aquavision.data.uieb import audit_uieb


CONFIG = Path(__file__).resolve().parents[1] / "configs/phase_01.json"


def make_image(path, identifier):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (100, 80), (identifier, 40, 100)).save(path)


class PhaseOneTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.raw = self.root / "raw-images"
        self.references = self.root / "references"
        self.trashcan = self.root / "trashcan"
        self.config = json.loads(CONFIG.read_text())
        self.config["uieb"].update(expected_pairs=12, review_distance=0)
        self.config["expected_archive_bytes"] = {}
        self.config["storage_reserve_bytes"] = 0
        for i in range(12):
            make_image(self.raw / f"{i}.png", 10 + i)
            # Ajoute une forme distincte pour éviter que tous les dHash soient égaux.
            with Image.open(self.raw / f"{i}.png") as image:
                image.paste("white", (i * 7, i * 4, i * 7 + 9, i * 4 + 9))
                image.save(self.raw / f"{i}.png")
            make_image(self.references / f"{i}.PNG", 100 + i)
        self.config["uieb"]["scene_groups"] = {}
        self.config["uieb"]["visual_reviews"] = [
            {"pair": ["0", "1"], "decision": "group", "reason": "revue artificielle"}
        ]
        self.config["trashcan"]["official_conflicts"] = "block"
        self.make_trashcan()

    def make_trashcan(self, conflict=False):
        variant = self.trashcan / "dataset/instance_version"
        for split, videos in {"train": range(1, 8), "val": [1 if conflict else 20]}.items():
            items, annotations = [], []
            for i, video in enumerate(videos):
                name = f"vid_{video:06d}_frame{1 if split == 'train' else 2:02}.png"
                make_image(variant / split / name, i + (200 if split == "val" else 150))
                items.append(dict(id=i, file_name=name, width=100, height=80))
                annotations.extend([
                    dict(id=2 * i, image_id=i, category_id=7, bbox=[10, 20, 20, 40]),
                    dict(id=2 * i + 1, image_id=i, category_id=11, bbox=[5, 10, 15, 20]),
                ])
            data = dict(images=items, annotations=annotations,
                        categories=[dict(id=7, name="trash_bottle"), dict(id=9, name="animal_fish"),
                                    dict(id=11, name="trash_net")])
            (variant / f"instances_{split}_trashcan.json").write_text(json.dumps(data))
        (variant.parent / "README.txt").write_text("Archive artificielle de test.")

    def test_uieb_pairs_domains_and_reproducibility(self):
        inputs = self.raw, self.references, self.config["uieb"], 42
        rows, report, blockers = audit_uieb(*inputs)
        self.assertFalse(blockers)
        self.assertEqual(len(rows), 12)
        self.assertEqual(report["readable_pairs"], 12)
        self.assertEqual({row["partition"] for row in rows}, {"train", "val", "test"})
        self.assertEqual({row["domain"] for row in rows if row["partition"] == "train"}, {"A", "B"})
        by_id = {row["id"]: row for row in rows}
        self.assertEqual(by_id["0"]["group"], by_id["1"]["group"])
        self.assertEqual(by_id["0"]["partition"], by_id["1"]["partition"])
        self.assertEqual(by_id["0"]["domain"], by_id["1"]["domain"])
        self.assertEqual(report["visual_reviews"][0]["raw_comparison"], "pixels différents")
        verify_groups(rows)
        self.assertEqual((rows, report, blockers), audit_uieb(*inputs))
        (self.references / "0.PNG").unlink()
        _, report, blockers = audit_uieb(*inputs)
        self.assertTrue(blockers)
        self.assertEqual(report["missing_reference"], ["0"])

    def test_uieb_unreviewed_candidate_blocks_partition(self):
        args = self.raw, self.references, self.config["uieb"], 42
        rows, _, _ = audit_uieb(*args)
        first = rows[0]
        second = next(row for row in rows if row["id"] not in {first["id"], "1"}
                      and row["partition"] == first["partition"])
        hit = {"first": first["id"], "second": second["id"], "distance": 0}
        with patch("aquavision.data.uieb.visual_candidates", return_value=[hit]):
            pending_rows, report, blockers = audit_uieb(*args)
            self.assertTrue(blockers)
            self.assertEqual(report["pending_visual_candidates"][0]["number"], 1)
            self.assertTrue(all("partition" not in row for row in pending_rows))
            self.config["uieb"]["visual_reviews"].append(
                {"pair": [first["id"], second["id"]], "decision": "reject",
                 "reason": "scènes différentes dans le scénario de test"}
            )
            _, report, blockers = audit_uieb(*args)
            self.assertFalse(blockers)
            self.assertFalse(report["pending_visual_candidates"])

    def test_uieb_groups_identical_decoded_pixels(self):
        with Image.open(self.raw / "1.png") as image:
            image.convert("RGBA").save(self.raw / "2.png")
        rows, report, blockers = audit_uieb(
            self.raw, self.references, self.config["uieb"], 42,
        )
        self.assertFalse(blockers)
        self.assertIn(["1", "2"], report["pixel_duplicates"])
        groups = {row["id"]: row["group"] for row in rows}
        self.assertEqual(groups["0"], groups["2"])
        self.assertEqual(len(rows), 12)

    def test_trashcan_official_splits_and_conflict(self):
        args = self.trashcan, self.config["trashcan"], 42
        rows, report, blockers = audit_trashcan(*args)
        self.assertFalse(blockers)
        self.assertEqual(report["yolo_mapping"], {"trash_bottle": 0, "trash_net": 1})
        self.assertEqual(report["official_to_final"]["val->val"], 1)
        self.assertTrue(report["official_to_final"]["train->test"])
        self.assertEqual(rows[0]["boxes"][0]["coordinates"], [.2, .5, .2, .5])
        for path in self.trashcan.rglob("*frame02.png"):
            path.unlink()
        self.make_trashcan(conflict=True)
        _, report, blockers = audit_trashcan(*args)
        self.assertTrue(blockers)
        self.assertTrue(report["official_conflicts"])
        alternative = report["partition_comparison"]["rare_classes"]
        self.assertTrue(alternative["all_classes_covered"])
        self.assertEqual(report["sequences_by_class"]["trash_bottle"], 7)
        self.assertEqual(report, audit_trashcan(*args)[1])
        self.config["trashcan"]["official_conflicts"] = "holdout_priority"
        rows, report, blockers = audit_trashcan(*args)
        self.assertFalse(blockers)
        self.assertEqual(report["official_to_final"]["train->val"], 1)
        verify_groups(rows)

    def test_box_and_archive_validation(self):
        with self.assertRaises(ValueError):
            yolo_box([-10, 0, 20, 20], 100, 100)
        with self.assertRaises(ValueError):
            yolo_box([-1, 0, 20, 20], 100, 100, clip=True)
        self.assertEqual(yolo_box([-.5, 0, 20, 20], 100, 100, clip=True),
                         ([.0975, .1, .195, .2], True))
        for box in ([0, 0, 0, 4], [0, 0, float("nan"), 4]):
            with self.assertRaises(ValueError):
                yolo_box(box, 100, 100)
        path = self.root / "example.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("valid/file.txt", "abc")
        self.assertEqual(archive_size(path), 3)
        with zipfile.ZipFile(path, "a") as archive:
            archive.writestr("../outside.txt", "abc")
        with self.assertRaisesRegex(ValueError, "dangereux"):
            archive_size(path)

    def test_preview_then_freeze_immutable(self):
        drive, work = self.root / "drive", self.root / "work"
        for name in ARCHIVES.values():
            path = drive / "data/raw" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        roots = dict(uieb_raw=self.raw, uieb_reference=self.references, trashcan=self.trashcan)
        # Simule l'extraction seule. Le reste lit les vrais fichiers du scénario artificiel.
        with patch("aquavision.data.preparation.unpack", return_value=roots), patch(
            "aquavision.data.preparation.version", return_value="fixture"
        ):
            args = drive, work, self.config, "a" * 40
            with self.assertRaisesRegex(ValueError, "Aucun aperçu"):
                prepare(*args, review_token="non")
            summary = prepare(*args)
            self.assertTrue(summary["eligible_to_freeze"])
            with self.assertRaisesRegex(ValueError, "jeton exact"):
                prepare(*args, review_token="non")
            prepare(*args, review_token=summary["review_token"])
            frozen = drive / "data/prepared/phase_01" / ("fige-" + summary["run_id"])
            marker = (frozen / "FROZEN.json").read_bytes()
            self.assertEqual(prepare(*args, review_token=summary["review_token"]), summary)
            self.assertEqual(marker, (frozen / "FROZEN.json").read_bytes())
            changed = deepcopy(self.config)
            changed["seed"] = 99
            second = prepare(drive, work, changed, "a" * 40)
            self.assertNotEqual(summary["run_id"], second["run_id"])
            self.assertEqual(marker, (frozen / "FROZEN.json").read_bytes())
