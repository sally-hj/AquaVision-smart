"""Phase 1 : audit, aperçu et gel explicite des données."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from aquavision.data.preparation import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=REPO / "configs/phase_01.json")
    parser.add_argument("--commit", required=True, help="SHA complet du checkout Git")
    parser.add_argument("--freeze", metavar="JETON", help="Jeton exact de l’aperçu approuvé")
    parser.add_argument("--summary-file", type=Path, help="Copie locale du résumé pour le notebook")
    args = parser.parse_args()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
        if commit != args.commit:
            raise ValueError(f"Commit demandé différent du checkout : {commit}")
        changes = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all", "--",
             "src/aquavision", "scripts/prepare_data.py"], cwd=REPO, text=True)
        if changes.strip():
            raise ValueError("Le code de préparation doit correspondre au commit annoncé.")
        config = json.loads(args.config.read_text(encoding="utf-8"))
        drive = args.drive_root.resolve(strict=True)
        work = args.work_root.resolve()
        if work.is_relative_to(drive):
            raise ValueError("La zone temporaire doit être hors du dossier Drive.")
        summary = prepare(drive, work, config, commit, args.freeze)
        if args.summary_file:
            args.summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        print(f"Phase 1 interrompue : {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
