"""Copy the archived official UIEB test outputs after verifying their bytes."""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path, PurePosixPath
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from PIL import Image

CONDITIONS = {"raw": "Original", "reference": "Reference", "classic": "Classic",
              "V1": "CycleGAN_V1", "V2": "CycleGAN_V2", "V3": "CycleGAN_V3"}
MANIFEST_SHA256 = "67163a498e9ef15980a675e8333db304f5b87d69006eb93f71dd6cfe539dc9df"
COMPLETE_SHA256 = "8b00fbb70b76478327c4c55744402c661bf21ec366f5f03a3f289439a94c7f2e"
ARCHIVE_NAME = "AquaVision_UIEB_Test_Reference100_PRIVATE.zip"
NOTICE = """# UIEB Reference 100 test

These PNGs are copied byte for byte from the archived official test. The
evaluation grid is 128 × 128, including Original and Reference. Verify file
digests with Metrics/output_manifest.json and the renamed paths in
Metrics/delivery_paths.csv. The 450 CycleGAN restorations were produced
by the A-to-B generators. Each trained CycleGAN used two generators and
two discriminators. The Classic folder contains 150 Gray World + CLAHE outputs.
Original and Reference contain 300 entries in total and are excluded from
the restored count. UIEB source images are for academic use with redistribution
prohibited. Keep this archive private and consult the source terms before sharing.
https://li-chongyi.github.io/proj_benchmark.html
"""


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


@contextmanager
def reader(source):
    if source.is_dir():
        base = source.resolve()

        def read(name):
            path = (base / name).resolve()
            if not path.is_relative_to(base):
                raise ValueError(f"Unsafe path: {name}")
            return path.read_bytes()

        yield read
    else:
        with ZipFile(source) as archive:
            if len(archive.namelist()) != len(set(archive.namelist())):
                raise ValueError("Duplicate archive entries.")
            yield archive.read


def metadata(read):
    complete_raw = read("COMPLETE.json")
    manifest_raw = read("output_manifest.json")
    if digest(complete_raw) != COMPLETE_SHA256 or digest(manifest_raw) != MANIFEST_SHA256:
        raise ValueError("This is not the approved official Reference 100 test export.")
    complete = json.loads(complete_raw)
    artifacts = {name: read(name) for name in complete}
    if any(digest(artifacts[name]) != sha for name, sha in complete.items()):
        raise ValueError("An archived test report does not match COMPLETE.json.")
    rows = json.loads(manifest_raw)
    ids = {row["id"] for row in rows}
    expected = {(image_id, method) for image_id in ids for method in CONDITIONS}
    if len(ids) != 150 or len(rows) != 900 or {(r["id"], r["method"]) for r in rows} != expected:
        raise ValueError("Expected 150 matching identifiers in each of the six conditions.")
    raw_rows = {row["id"]:row for row in rows if row["method"]=="raw"}
    for row in rows:
        if (row["profile"], row["partition"], row["width"], row["height"]) != ("reference-100","test",128,128):
            raise ValueError("Unexpected evaluation profile, split or dimensions.")
        image_id = row["id"]
        if PurePosixPath(image_id).name != image_id or row["output"] != f"images/{row['method']}/{image_id}.png":
            raise ValueError("A manifest path differs from its image identifier.")
        original = raw_rows[image_id]
        expected_source = ("reference", "reference_sha256") if row["method"]=="reference" else ("source", "source_sha256")
        if (any(row[key] != original[key] for key in ("group","reference","reference_sha256"))
                or (row["source"],row["source_sha256"]) != tuple(original[key] for key in expected_source)):
            raise ValueError(f"Unpaired source or reference: {image_id}")
    scores = list(csv.DictReader(StringIO(artifacts["scores.csv"].decode("utf-8"))))
    if len(scores) != 750 or {(row["id"],row["method"]) for row in scores} != {
        (image_id,method) for image_id,method in expected if method != "reference"
    }:
        raise ValueError("The metric rows do not match the output manifest.")
    return rows, dict(artifacts, **{"COMPLETE.json":complete_raw})


def verified_png(raw, row):
    if digest(raw) != row["output_sha256"]:
        raise ValueError(f"SHA-256 mismatch: {row['output']}")
    with Image.open(BytesIO(raw)) as png:
        if png.format != "PNG" or png.size != (row["width"],row["height"]):
            raise ValueError(f"Invalid PNG format or dimensions: {row['output']}")
        png.load()
    return raw


def delivery_path(row):
    return f"{CONDITIONS[row['method']]}/{row['id']}.png"


def export_test(source, destination):
    if destination.exists():
        raise FileExistsError(destination)
    if shutil.disk_usage(destination.parent).free < 256*1024**2:
        raise OSError("At least 256 MiB of free workspace is required.")
    with reader(source) as read, TemporaryDirectory(dir=destination.parent) as stage:
        rows, artifacts = metadata(read)
        temporary = Path(stage) / destination.name
        counts = Counter()
        mapping = StringIO()
        writer = csv.writer(mapping)
        writer.writerow(("official_path","delivery_path","sha256"))
        prefix = "04_Generated_Datasets/UIEB_Restored/"
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as zip_out:
            for row in rows:
                target = delivery_path(row)
                zip_out.writestr(prefix+target, verified_png(read(row["output"]),row), compress_type=ZIP_STORED)
                writer.writerow((row["output"],target,row["output_sha256"]))
                counts[CONDITIONS[row["method"]]] += 1
            for name, raw in artifacts.items():
                folder = "Comparisons" if name.startswith("figures/") else "Metrics"
                zip_out.writestr(f"{prefix}{folder}/{name}", raw)
            zip_out.writestr(prefix+"Metrics/delivery_paths.csv", mapping.getvalue())
            zip_out.writestr(prefix+"README.md", NOTICE)
        with ZipFile(temporary) as zip_out:
            if zip_out.testzip() is not None:
                raise ValueError("CRC failure in the new archive.")
        # The staged file is on the destination volume. Linking is atomic and
        # fails if a concurrent attempt has already published this filename.
        destination.hardlink_to(temporary)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Official test directory or complete-private ZIP")
    parser.add_argument("destination", type=Path, help="New ZIP on a local filesystem")
    args = parser.parse_args()
    print(export_test(args.source,args.destination))


if __name__ == "__main__":
    main()
