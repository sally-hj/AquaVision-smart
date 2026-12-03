"""Vérifie les imports, le stockage et un calcul PyTorch sans données."""
import argparse
import importlib
from importlib.metadata import version
from pathlib import Path
import platform
import shutil
import sys

PACKAGES = {
    "torch": "torch",
    "torchvision": "torchvision",
    "numpy": "numpy",
    "pandas": "pandas",
    "opencv-python": "cv2",
    "matplotlib": "matplotlib",
    "scikit-image": "skimage",
    "ultralytics": "ultralytics",
}


def check_packages():
    """Affiche la version de chaque dépendance et signale les imports cassés."""
    success = True
    for distribution, module in PACKAGES.items():
        try:
            importlib.import_module(module)
            print(f"{distribution} {version(distribution)}")
        except Exception as error:
            print(f"{distribution} : {error}", file=sys.stderr)
            success = False
    return success


def check_device(requested):
    """Exécute un calcul et son gradient sur le matériel demandé."""
    import torch

    device = requested
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA indisponible. Sélectionner un GPU dans Colab avant l'entraînement.")
        properties = torch.cuda.get_device_properties(0)
        print(f"GPU CUDA : {properties.name}, {properties.total_memory / 2**30:.1f} Gio")

    values = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
    loss = values.square().sum()
    loss.backward()
    if loss.item() != 5.0 or values.grad.tolist() != [2.0, 4.0]:
        raise RuntimeError(f"Calcul ou gradient inattendu sur {device}")
    print(f"Calcul et gradient vérifiés sur {device}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--storage", type=Path, default=Path.cwd(),
                        help="Dossier existant sur le volume à contrôler")
    args = parser.parse_args()
    if not args.storage.is_dir():
        parser.error(f"Dossier introuvable : {args.storage}")

    print(f"Python {platform.python_version()} | {sys.executable}")
    print(f"{platform.system()} {platform.release()} | {platform.machine()}")
    free = shutil.disk_usage(args.storage).free
    print(f"Stockage libre dans {args.storage.resolve()} : {free / 2**30:.1f} Gio")
    if not check_packages():
        return 1
    try:
        check_device(args.device)
    except Exception as error:
        print(f"Échec du contrôle PyTorch : {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
