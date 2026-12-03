"""Contrôles d'intégrité et extraction des archives originales."""

import hashlib
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import zipfile


ARCHIVES = {
    "uieb_raw": "UIEB/raw-890.rar",
    "uieb_reference": "UIEB/reference-890.rar",
    "trashcan": "TrashCan/dataset.zip",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(raw_root):
    records = {}
    problems = []
    for key, relative in ARCHIVES.items():
        path = raw_root / relative
        if not path.is_file():
            problems.append(f"Archive introuvable : {path}")
            continue
        size = path.stat().st_size
        if not size:
            problems.append(f"Archive vide (0 octet) : {path}")
            continue
        records[key] = {"path": relative, "bytes": size}
    if problems:
        raise ValueError("\n".join(problems))

    for record in records.values():
        relative, size = record["path"], record["bytes"]
        print(f"{relative} : {size:,} octets — calcul SHA-256", flush=True)
        record["sha256"] = sha256(raw_root / relative)
    return records


def check_space(path, required):
    free = shutil.disk_usage(path).free
    print(f"Espace dans {path} : {free:,} octets libres, {required:,} requis", flush=True)
    if free < required:
        raise ValueError(f"Espace insuffisant dans {path}")


def check_member(name):
    path = PurePosixPath(name.replace(chr(92), "/"))
    if path.is_absolute() or ".." in path.parts or ":" in name or not path.parts:
        raise ValueError(f"Chemin d’archive dangereux : {name}")


def archive_size(path, password=None):
    """Contrôle les entrées et calcule l'espace décompressé annoncé."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            for member in members:
                check_member(member.filename)
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError("Lien symbolique ZIP refusé")
                if member.flag_bits & 1:
                    raise ValueError("ZIP protégé par mot de passe")
            return sum(member.file_size for member in members)

    import rarfile

    with rarfile.RarFile(path) as archive:
        archive.setpassword(password)
        members = archive.infolist()
        if not members:
            raise ValueError("RAR vide, protégé ou illisible")
        for member in members:
            check_member(member.filename)
            if not (member.is_file() or member.is_dir()) or member.file_redir:
                raise ValueError(f"Entrée RAR spéciale refusée : {member.filename}")
        return sum(member.file_size for member in members)


def unpack(raw_root, work, records, passwords, reserve_bytes):
    """Copie en zone temporaire après contrôle, puis extrait et vérifie les CRC."""
    sizes = {}
    for key, record in records.items():
        path = raw_root / record["path"]
        try:
            sizes[key] = archive_size(path, passwords.get(key))
        except Exception as error:
            raise ValueError(f"Inventaire impossible pour {path.name} : {error}") from error

    check_space(work, sum(item["bytes"] for item in records.values())
                + 2 * sum(sizes.values()) + reserve_bytes)
    roots = {}
    for key, record in records.items():
        original = raw_root / record["path"]
        copied = work / original.name
        destination = work / key
        destination.mkdir()
        print(f"Copie et extraction de {original.name}", flush=True)
        shutil.copyfile(original, copied)
        if sha256(copied) != record["sha256"]:
            raise ValueError(f"Copie incomplète ou archive modifiée : {original.name}")
        try:
            if copied.suffix == ".zip":
                with zipfile.ZipFile(copied) as archive:
                    archive.extractall(destination)
            else:
                password = passwords.get(key)
                option = f"-p{password}" if password else "-p-"
                result = subprocess.run(
                    ["unrar", "x", "-o-", option, str(copied), str(destination) + "/"],
                    capture_output=True, text=True,
                )
                if result.returncode:
                    raise ValueError(f"unrar code {result.returncode}\n{result.stdout[-2000:]}\n"
                                     f"{result.stderr[-2000:]}")
        except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as error:
            raise ValueError(
                f"Extraction impossible ({original.name}). Vérifier intégrité, mot de passe "
                f"et présence de l’outil unrar. Détail : {error}"
            ) from error
        roots[key] = destination
    return roots
