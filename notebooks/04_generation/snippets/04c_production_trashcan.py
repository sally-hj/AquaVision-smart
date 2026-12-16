"""Cellule Kaggle à copier après les cellules 1 à 3. Le moteur reste au commit du pilote."""

from datetime import timedelta
from hashlib import file_digest, sha256
from html import escape
import json
from pathlib import Path
import re
from signal import SIGINT
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZIP_STORED, ZipFile

LANCER_GENERATION = False  # True après approbation du plan.
SAUVEGARDER_SEULEMENT = False  # True pour emballer les lots déjà présents sans générer.
SHA_PLAN_APPROUVE = "84d8b81d10fdf3865dafbf632da178560a2ba923f22d51f242783db74a2c5d0f"
METHODES = ["classic"]  # Puis ["V1"], ["V2"], ["V3"], ou les quatre ensemble.
PARTITIONS = ("train", "val", "test")
PLAN = OUTPUT / "plan/plan.json"
LOTS_DURABLES = []  # Dossiers privés rattachés sous /kaggle/input.


def empreinte(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def sauvegarder_partition(output, plan_sha, methode, partition):
    """Regroupe les ZIP de lots locaux et valide les octets du nouveau paquet."""
    prefix = f"trashcan-{plan_sha[:16]}-{methode}-{partition}"
    destination = output / "transports"
    destination.mkdir(parents=True, exist_ok=True)
    paths = sorted((output / "lots").glob(f"{prefix}-[0-9][0-9][0-9].zip"))
    if not paths:
        return
    entries = []
    for path in paths:
        meta = f"metadata/{path.stem}"
        with ZipFile(path) as lot:
            spec = json.loads(lot.read(f"{meta}/batch.json"))
            if (spec["name"], spec["plan_sha256"], spec["method"], spec["partition"]) != (
                path.stem, plan_sha, methode, partition
            ):
                raise ValueError(f"Lot attribué à une autre condition : {path}")
            if sha256(lot.read(f"{meta}/configuration.json")).hexdigest() != plan_sha:
                raise ValueError(f"Le plan embarqué diffère : {path}")
            rows = json.loads(lot.read(f"{meta}/manifest.json"))
            if len(rows) != spec["images"]:
                raise ValueError(f"Manifeste incomplet : {path}")
            for row in rows:
                if (sha256(lot.read(row["output"])).hexdigest() != row["output_sha256"]
                        or sha256(lot.read(row["label"])).hexdigest() != row["label_sha256"]):
                    raise ValueError(f"Image ou label modifié : {path} / {row['id']}")
        entries.append({"name": path.name, "sha256": empreinte(path), "images": spec["images"]})
    index = {"plan_sha256": plan_sha, "method": methode, "partition": partition, "lots": entries}
    suffix = sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()[:12]
    target = destination / f"{prefix}-groupe-{suffix}.zip"

    def verifier(path):
        with ZipFile(path) as bundle:
            if (sorted(bundle.namelist()) != sorted(["index.json", *(p.name for p in paths)])
                    or json.loads(bundle.read("index.json")) != index):
                raise ValueError(f"Index de transport différent : {path}")
            for entry in entries:
                with bundle.open(entry["name"]) as file:
                    if file_digest(file, "sha256").hexdigest() != entry["sha256"]:
                        raise ValueError(f"Lot modifié dans le transport : {entry['name']}")

    if target.exists():
        verifier(target)
    else:
        required = sum(path.stat().st_size for path in paths) + 1024**2
        if shutil.disk_usage(destination).free < required:
            raise OSError(f"Espace insuffisant pour regrouper {prefix}. Les ZIP individuels restent disponibles.")
        with TemporaryDirectory(dir=destination) as temp:
            staged = Path(temp) / target.name
            with ZipFile(staged, "w", compression=ZIP_STORED) as bundle:
                for path in paths:
                    bundle.write(path, path.name)
                bundle.writestr("index.json", json.dumps(index, indent=2))
            verifier(staged)
            staged.rename(target)
    print(f"À télécharger maintenant : {target} | SHA-256 {empreinte(target)}", flush=True)


def lire_inventaire(command):
    result = subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE)
    match = re.search(r"^Inventaire : (.+) \| \d+ images \| \d+ lots manquants\.", result.stdout, re.M)
    if match is None:
        raise RuntimeError(result.stdout)
    return json.loads((Path(match[1]) / "inventaire.json").read_text())


def produire():
    from IPython.display import HTML, display

    if COMMIT != "b2adf490e7b9923d8a03b09940f0b217f0e6f4f1" or empreinte(PLAN) != SHA_PLAN_APPROUVE:
        raise ValueError("Le commit ou le SHA du plan est différent de celui approuvé.")
    if (not METHODES or len(METHODES) != len(set(METHODES))
            or not set(METHODES) <= {"classic", "V1", "V2", "V3"}):
        raise ValueError("Choisir parmi classic, V1, V2, V3 avec une seule entrée par méthode.")
    plan = json.loads(PLAN.read_text())
    if (plan["identity"]["code_commit"], plan["strategy"], plan["p2_classic"], plan["planned_images"]) != (
        COMMIT, "native", True, 28848
    ):
        raise ValueError("Périmètre différent du plan 4C approuvé.")
    roots = [Path(root).resolve(strict=True) for root in LOTS_DURABLES]
    if any(not root.is_dir() or not root.is_relative_to(Path("/kaggle/input")) for root in roots):
        raise ValueError("Chaque dossier durable doit être une entrée privée Kaggle.")
    options = [*ARGS, "--plan", PLAN, "--approved-plan-sha", SHA_PLAN_APPROUVE,
               *(item for root in roots for item in ("--completed-root", root))]
    base = [sys.executable, str(GENERATE)]
    opts = list(map(str, options))
    initial = lire_inventaire([*base, "inventory", *opts])
    known = set(initial["lots_verifies"])
    counts = plan["identity"]["config"]["partition_counts"]
    size = plan["identity"]["config"]["shard_size"]
    all_batches = {}
    for methode in ("classic", "V1", "V2", "V3"):
        for partition in counts:
            for index, offset in enumerate(range(0, counts[partition], size), 1):
                name = f"trashcan-{SHA_PLAN_APPROUVE[:16]}-{methode}-{partition}-{index:03d}"
                all_batches[name] = (methode, min(size, counts[partition] - offset))
    if not known <= all_batches.keys():
        raise ValueError("L’inventaire contient des lots étrangers au plan.")
    selected = {name for name, (methode, _) in all_batches.items() if methode in METHODES}
    total = sum(n for m, n in all_batches.values() if m in METHODES)

    def count(names):
        return sum(all_batches[name][1] for name in names)

    first = count(selected & known)
    started = monotonic()
    control = display(HTML(""), display_id=True)

    def progression(etape):
        done = count(selected & known)
        produced = done - first
        elapsed = monotonic() - started
        projection = plan["estimated_resources"]
        seconds_per_image = ((projection["seconds_generation"] + projection["seconds_png"])
                             / plan["planned_images"] if not produced else elapsed / produced)
        remaining = timedelta(seconds=round((total - done) * seconds_per_image))
        overall = count(known)
        progress = 100 * done / total
        control.update(HTML(
            f'<b>{escape(etape)}</b> '
            f'<progress value="{done}" max="{total}"></progress> '
            f'{done:,}/{total:,} ({progress:.1f} %) · reste estimé {remaining}'
            f'<br>Projet complet : {overall:,}/{plan["planned_images"]:,} '
            f'({overall / plan["planned_images"]:.1%})'
        ))

    if SAUVEGARDER_SEULEMENT:
        for methode in METHODES:
            for partition in PARTITIONS:
                sauvegarder_partition(OUTPUT, SHA_PLAN_APPROUVE, methode, partition)
        return

    progression("Reprise vérifiée")
    for methode in METHODES:
        for partition in PARTITIONS:
            prefix = f"trashcan-{SHA_PLAN_APPROUVE[:16]}-{methode}-{partition}-"
            expected = {name for name in all_batches if name.startswith(prefix)}
            if expected - known:
                command = [*base, "generate", *opts, "--confirm-full", "GENERER_TRASHCAN",
                           "--method", methode, "--partition", partition, "--limit", str(len(expected))]
                with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True) as process:
                    try:
                        for line in process.stdout:
                            print(line, end="", flush=True)
                            if line.startswith("Lot vérifié à sauvegarder : "):
                                name = Path(line.split(" : ", 1)[1].split(" | ", 1)[0]).stem
                                if name not in expected:
                                    raise ValueError(f"Lot retourné hors partition : {name}")
                                known.add(name)
                                progression(f"{methode} / {partition}")
                    except BaseException:
                        if process.poll() is None:
                            process.send_signal(SIGINT)
                        raise
                    if process.wait():
                        raise RuntimeError(f"Production interrompue : {methode}/{partition}.")
            if not expected <= known:
                raise ValueError(f"Lots manquants : {methode}/{partition}")
            sauvegarder_partition(OUTPUT, SHA_PLAN_APPROUVE, methode, partition)
        progression(f"Méthode {methode} terminée")


if LANCER_GENERATION or SAUVEGARDER_SEULEMENT:
    produire()
else:
    print("Cellule prête. Activer LANCER_GENERATION pour produire les méthodes choisies.")
