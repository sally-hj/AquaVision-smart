"""Assemble les données privées YOLO ou vérifie le train et la validation originaux."""

import argparse
import json
from pathlib import Path

from aquavision.detection.dataset import build_restored, prepare_original
from aquavision.generation.trashcan import METHODS

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=("original", *METHODS), required=True)
    parser.add_argument("--grouped", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    generation = json.loads((ROOT / "configs/phase_04.json").read_text())
    config = json.loads((ROOT / "configs/phase_05.json").read_text())
    if args.method == "original":
        _, _, summary = prepare_original(args.source, args.output.resolve(), generation, config)
    else:
        if not all((args.grouped, args.plan, args.report)):
            parser.error("Les méthodes restaurées exigent --grouped, --plan et --report.")
        summary = build_restored(args.source, args.grouped, args.plan, args.report,
                                 args.output.resolve(), args.method, generation, config)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
