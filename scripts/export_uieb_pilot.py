"""Archive privée des seules entrées UIEB nécessaires au pilote."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
from zipfile import ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aquavision.data.cyclegan import frozen_uieb


def export(root, destination, manifest_sha256):
    root = root.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    if destination.resolve().is_relative_to(root):
        raise ValueError("Placer l'archive hors du dossier figé.")
    domains = frozen_uieb(root, manifest_sha256)
    files = [root / "FROZEN.json", root / "uieb_manifest.json", *domains["A"], *domains["B"]]
    files.extend(path for _, raw, reference in domains["val"] for path in (raw, reference))
    if len(set(files)) != 842:
        raise ValueError("L'export doit contenir exactement 840 images et deux fichiers de gel.")
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        archive = Path(staging) / "uieb.zip"
        with ZipFile(archive, "w", compression=ZIP_STORED) as stream:
            for path in files:
                stream.write(path, Path(root.name) / path.relative_to(root))
        archive.rename(destination)
    print(f"840 images train/validation et deux fichiers de gel : {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    digest = json.loads((ROOT / "configs/phase_02_100_epochs.json").read_text())["manifest_sha256"]
    export(args.frozen, args.output, digest)
