"""Prépare une entrée Kaggle privée P2 depuis les résultats vérifiés de phase 4."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from aquavision.data.archives import sha256
from aquavision.detection.checkpoints import read_json
from aquavision.detection.dataset import DEVELOPMENT, build_restored
from aquavision.detection.restored import development_manifest, pack_development
from aquavision.generation.trashcan import METHODS

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "source", "report-dir", "assembly", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    args = parser.parse_args()
    official = read_json(ROOT / "configs/phase_05_official.json")
    config = read_json(ROOT / "configs/phase_05.json")
    generation = read_json(ROOT / "configs/phase_04.json")
    destination = args.output / f"trashcan-p2-{args.method}-developpement.zip"
    if destination.exists():
        fingerprint = destination.with_suffix(".zip.sha256").read_text(encoding="utf-8").split()[0]
        if sha256(destination) != fingerprint:
            raise ValueError(f"Le ZIP existant ne correspond pas à son SHA-256 : {destination}")
        print(f"ZIP existant : {destination} | SHA-256 {fingerprint}")
        return
    audited = args.report_dir / "manifest.json"
    if sha256(audited) != official["phase_04_manifest_sha256"]:
        raise ValueError("Le manifeste 4D ne correspond pas au résultat archivé.")
    entries = development_manifest(read_json(audited), args.method)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as directory:
        assembly = args.assembly / args.method
        if not assembly.is_dir():
            assembly = Path(directory) / args.method
            build_restored(args.source, args.data / args.method, args.data / "plan/plan.json",
                           args.report_dir / "rapport-verification.json", assembly, args.method,
                           generation, config, partitions=DEVELOPMENT)
        digest = pack_development(assembly, destination, entries, args.method, generation, config, official)
    print(f"ZIP développement : {destination} | SHA-256 {digest}")


if __name__ == "__main__":
    main()
