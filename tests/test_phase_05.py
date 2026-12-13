"""Vérifications CPU sur données artificielles pour la phase 5A."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from PIL import Image

from aquavision.data.preparation import write_json
from aquavision.detection.checkpoints import (
    MAP_KEY, best_epoch, epoch_checkpoint, make_snapshot, persist_epoch, prune_checkpoints, refresh_run,
    restore_snapshot, run_epochs,
)
from aquavision.detection.dataset import (
    check_archive_member_names, dataset_summary, extract_lot, fixed_validation_examples, json_sha256,
    prepare_original, validate_pair,
)


def image_bytes(fmt="PNG"):
    with BytesIO() as stream:
        Image.new("RGB", (16, 12), (48, 67, 88)).save(stream, format=fmt)
        return stream.getvalue()


def example(partition, label=b"", fmt="PNG"):
    image = image_bytes(fmt)
    return {"dataset": "TrashCan", "version": "1.0/instance_version",
            "id": f"{partition}/id", "source_group": f"scene-{partition}", "group": f"scene-{partition}",
            "partition": partition, "path": f"trashcan/images/{partition}/id-{partition}.jpg",
            "label": f"trashcan/labels/{partition}/id-{partition}.txt", "width": 16, "height": 12,
            "sha256": sha256(image).hexdigest(), "objects": len(label.splitlines())}, image


class DatasetTest(unittest.TestCase):
    def test_examples_fixed_and_diverse_inside_validation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            fixtures = [("val", "a", "one", 0), ("val", "b", "one", 1),
                        ("val", "c", "two", 1), ("test", "d", "three", 2)]
            for partition, ident, group, label in fixtures:
                data = f"{label} 0.5 0.5 0.2 0.2\n".encode()
                row, _ = example(partition, data)
                row.update(id=ident, group=group, label=f"{ident}.txt")
                rows.append(row)
                if partition == "val":
                    (root / row["label"]).write_bytes(data)
            selection = fixed_validation_examples(rows[::-1], root, ["bag", "cup", "pipe"], 2)
            self.assertEqual([row["id"] for row in selection], ["a", "c"])
            self.assertEqual([row["boxes"][0]["class"] for row in selection], ["bag", "cup"])

    def test_validation_du_label_vide_et_des_octets(self):
        row, image = example("val")
        digest = sha256(b"").hexdigest()
        validate_pair(row, image, b"", row["sha256"], digest, "PNG", 1)
        self.assertEqual(dataset_summary([row], ["trash"], ("val",))["empty_labels_by_partition"], {"val": 1})
        with self.assertRaisesRegex(ValueError, "modifié"):
            validate_pair(row, image, b"0 0.5 0.5 0.1 0.1\n", row["sha256"], digest, "PNG", 1)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            validate_pair({**row, "width": 17}, image, b"", row["sha256"], digest, "PNG", 1)

    def test_zip_original_developpement_ignores_test_pixels(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / "source.zip"
            examples = [example(p, fmt="JPEG") for p in ("train", "val", "test")]
            rows = [row for row, _ in examples]
            manifest = json.dumps(rows).encode()
            names = ["trash"]
            metadata = {"manifest_sha256": {"trashcan_manifest.json": sha256(manifest).hexdigest()}}
            marker = json.dumps(metadata).encode()
            labels = {row["id"]: sha256(b"").hexdigest() for row in rows}
            generation = {"manifest_sha256": sha256(manifest).hexdigest(),
                          "frozen_marker_sha256": sha256(marker).hexdigest(),
                          "partition_counts": {p: 1 for p in ("train", "val", "test")}, "classes": 1, "groups": 3}
            with ZipFile(source, "w") as archive:
                archive.writestr("frozen/FROZEN.json", marker)
                archive.writestr("frozen/trashcan_manifest.json", manifest)
                archive.writestr("frozen/trashcan/dataset.yaml", json.dumps({"names": names}))
                archive.writestr("frozen/inputs.json", json.dumps({"scope": "full", "names": names,
                                                                  "labels_sha256": labels}))
                for row, image in examples[:2]:
                    archive.writestr("frozen/" + row["path"], image)
                    archive.writestr("frozen/" + row["label"], b"")
            yaml, val, audit = prepare_original(source, base / "work", generation, {"labels_sha256": json_sha256(labels)})
            self.assertEqual(set(json.loads(yaml.read_text())), {"names", "train", "val"})
            self.assertEqual(audit["checked_images"], 2)
            self.assertEqual(len(val), 1)
            self.assertFalse((base / "work/original-developpement/trashcan/images/test").exists())

    def test_archive_rejette_une_liste_de_membres_incompatible(self):
        with BytesIO() as buffer:
            with ZipFile(buffer, "w") as archive:
                archive.writestr("absent-attendu.json", b"{}")
                with self.assertRaisesRegex(ValueError, "Membres"):
                    check_archive_member_names(archive, ["index.json"])

    def test_extrait_un_lot_et_preserve_son_label_vide(self):
        row, pixels = example("val")
        approved = sha256(b"{}").hexdigest()
        expected_label = sha256(b"").hexdigest()
        output, label = "images/val/id-val.png", "labels/val/id-val.txt"
        spec = {"name": "lot", "plan_sha256": approved, "method": "classic", "partition": "val",
                "strategy": "classic", "images": 1}
        record = {"id": row["id"], "group": row["group"], "partition": "val",
                  "source_sequence": row["source_group"], "source_sha256": row["sha256"],
                  "source": row["path"], "label_source": row["label"], "method": "classic", "strategy": "classic",
                  "width": 16, "height": 12, "output_width": 16, "output_height": 12,
                  "generation_plan_sha256": approved, "checkpoint": None,
                  "output": output, "label": label, "label_sha256": expected_label,
                  "output_sha256": sha256(pixels).hexdigest()}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            zip_path = root / "lot.zip"
            with ZipFile(zip_path, "w") as archive:
                archive.writestr("metadata/lot/batch.json", json.dumps(spec))
                archive.writestr("metadata/lot/manifest.json", json.dumps([record]))
                archive.writestr("metadata/lot/configuration.json", b"{}")
                archive.writestr("metadata/lot/README.md", b"lot")
                archive.writestr(output, pixels)
                archive.writestr(label, b"")
            with ZipFile(zip_path) as archive:
                labels = {row["id"]: expected_label}
                plan = {"checkpoints": {}, "classes": ["trash"]}
                seen = set()
                self.assertEqual(extract_lot(archive, root, "lot", [row], labels, plan, approved,
                                             "classic", "val", seen), [record])
                with self.assertRaisesRegex(ValueError, "dupliqué"):
                    extract_lot(archive, root, "lot", [row], labels, plan, approved, "classic", "val", seen)
            self.assertEqual((root / label).read_bytes(), b"")
            self.assertEqual((root / output).read_bytes(), pixels)


class CheckpointTest(unittest.TestCase):
    def test_pilot_retains_exact_decision_checkpoint_after_final(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            write_json(run / "provenance.json", {
                "checkpoint_interval": 10, "checkpoint_milestones": [10, 20, 25, 30, 40, 50],
                "keep_epochs": [25],
            })
            from aquavision.detection.checkpoints import retained_epochs
            history = [{"epoch": e, "metrics": {MAP_KEY: 0.6 if e == 8 else 0.2}}
                       for e in range(1, 51)]
            self.assertEqual(retained_epochs(run, history[:26]), {8, 25, 26})
            self.assertEqual(retained_epochs(run, history), {8, 25, 50})

    def test_official_retention_keeps_best_last_and_latest_milestone(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            run = base / "official"
            run.mkdir()
            write_json(run / "provenance.json", {"checkpoint_interval": 3})
            for epoch, score in enumerate((0.9, 0.2, 0.5, 0.7, 0.6), 1):
                row = {"epoch": epoch, "seconds": 2, "metrics": {MAP_KEY: score}}
                persist_epoch(run, bytes([epoch]), row, lambda data, path: path.write_bytes(data))
                history = run_epochs(run)
                refresh_run(run, history)
                prune_checkpoints(run, history)
            self.assertEqual(len(run_epochs(run, verify=True)), 5)
            self.assertEqual([e for e in range(1, 6) if epoch_checkpoint(run, e).exists()], [1, 3, 5])
            snapshot = base / "save.zip"
            restored = base / "restored"
            (run / ".running").mkdir()
            with self.assertRaisesRegex(ValueError, "Archiver"):
                make_snapshot(run, snapshot)
            with self.assertRaisesRegex(ValueError, "Archiver"):
                make_snapshot(run, snapshot, boundary_epoch=4)
            digest = make_snapshot(run, snapshot, boundary_epoch=5)
            self.assertEqual(restore_snapshot(snapshot, digest, restored), 5)
            self.assertEqual((restored / "weights/best.pt").read_bytes(), b"\x01")
            self.assertEqual((restored / "weights/last.pt").read_bytes(), b"\x05")
            epoch_checkpoint(restored, 3).unlink()
            with self.assertRaisesRegex(ValueError, "requis absent"):
                run_epochs(restored)

    def test_best_epoch_selects_map_and_earliest_on_ties(self):
        history = [{"epoch": 1, "metrics": {MAP_KEY: 0.4, "precision": 0.9}},
                   {"epoch": 2, "metrics": {MAP_KEY: 0.5, "precision": 0.2}},
                   {"epoch": 3, "metrics": {MAP_KEY: 0.5, "precision": 0.9}}]
        self.assertEqual(best_epoch(history)["epoch"], 2)
        with self.assertRaisesRegex(ValueError, "non finie"):
            best_epoch([{"epoch": 1, "metrics": {MAP_KEY: float("nan")}}])

    def test_checkpoint_and_snapshot_round_trip(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            run = base / "run"
            run.mkdir()
            row = {"epoch": 1, "seconds": 2, "metrics": {MAP_KEY: 0.4}}
            persist_epoch(run, b"weights", row, lambda data, path: path.write_bytes(data))
            self.assertEqual(len(run_epochs(run, verify=True)), 1)
            refresh_run(run, run_epochs(run))
            write_json(run / "provenance.json", {"seed": 42})
            snapshot = base / "save.zip"
            digest = make_snapshot(run, snapshot)
            restored = base / "restored"
            self.assertEqual(restore_snapshot(snapshot, digest, restored), 1)
            self.assertEqual((restored / "weights/best.pt").read_bytes(), b"weights")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                restore_snapshot(snapshot, "0" * 64, base / "invalid")
            with self.assertRaises(FileExistsError):
                restore_snapshot(snapshot, digest, restored)
            (run / "epochs/001/checkpoint.pt").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "modifié"):
                run_epochs(run, verify=True)


if __name__ == "__main__":
    unittest.main()
