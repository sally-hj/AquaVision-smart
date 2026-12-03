# Phase 0 — Environnement et protocole

## Objectif

Préparer un environnement gratuit sur Mac et un contrôle réutilisable sur Colab. Définir les comparaisons et les règles de partition avant de manipuler les données. Le train sert à apprendre les poids, la validation à choisir la configuration, et le test à mesurer la performance finale. Un groupe est une scène ou une séquence dont les images doivent rester ensemble.

## Fichiers et fonctions

| Fichier | Entrée, traitement et sortie |
| --- | --- |
| `requirements/phase_00.txt` | Liste les dépendances directes. Pip résout les versions pour le système courant. |
| `scripts/check_environment.py` | Reçoit un dossier existant via `--storage` et une cible via `--device`. Affiche Python, l'architecture, le stockage libre, les bibliothèques et le résultat du contrôle PyTorch. Un code de sortie non nul indique un échec. |
| `docs/protocol.md` | Traduit l'objectif en comparaisons, règles de gel des partitions et critères d'évaluation proposés. Liste les points à confronter à la fiche originale. |
| `docs/progress.md` | Sépare les vérifications techniques des expériences et du travail restant. |

`main()` lit les options et lance les contrôles. `check_packages()` importe chaque bibliothèque et affiche la version installée pour repérer un import cassé. `check_device()` exécute le contrôle sur CPU par défaut et exige un GPU disponible si `--device cuda` est demandé. Sur le matériel sélectionné, le script calcule la somme des carrés de 1 et 2 (5), puis vérifie que les gradients valent 2 et 4. Ce calcul vérifie une opération de base utilisée lors de l'apprentissage.

## Exemple avec une image

Supposons que `plongee_07/image_042.jpg` de TrashCan soit dans le test. Toutes les vues de `plongee_07` y restent. Après le gel des partitions et une fois les réglages arrêtés, la restauration produit une version liée au même identifiant. Si le cadrage et les dimensions sont conservés, la même boîte de référence entoure le déchet. En P1, le même détecteur traite les deux images. En P2, la version restaurée est évaluée par une nouvelle instance adaptée sur le train restauré. Cet exemple est fictif.

## Commandes Mac

Depuis la racine du dépôt, avec Python 3.12. Exécuter la première commande seulement si l'environnement virtuel manque.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
export YOLO_CONFIG_DIR="$PWD/.venv/ultralytics"
export MPLCONFIGDIR="$PWD/.venv/matplotlib"
python -m pip install -r requirements/phase_00.txt
python -m pip check
python scripts/check_environment.py --storage .
```

Pour conserver l'environnement d'une expérience future, archiver la sortie de `python -m pip freeze` avec sa configuration. La liste de phase 0 laisse pip résoudre les versions pour fonctionner sur les deux plateformes.

## Déroulement prévu des notebooks Colab

1. Ouvrir un notebook gratuit, sélectionner un GPU pour l'entraînement et monter Drive. Choisir les racines de stockage. Drive conserve les archives et les résultats. Le disque temporaire sert de zone de travail.
2. Récupérer le dépôt GitHub à un SHA complet, vérifier le commit et installer les dépendances compatibles avec le runtime. Depuis la racine de cette copie, le contrôle ci-dessous affiche le GPU et sa mémoire. Un échec arrête la cellule et doit bloquer le lancement d'entraînement.
3. Vérifier la présence des archives que l'utilisateur aura importées selon la [checklist](../deliverables.md). Comparer l'espace nécessaire et l'espace libre avant toute copie ou extraction. Garder les archives originales intactes.
4. Appeler les scripts du commit avec les chemins et la configuration choisis. Sauvegarder régulièrement les checkpoints et les résultats dans Drive. En cas d'interruption, relancer la même configuration et reprendre depuis le dernier checkpoint complet du run.

Exemple de cellule de contrôle, après installation des dépendances :

```python
import subprocess
import sys

subprocess.run([sys.executable, "scripts/check_environment.py",
                "--device", "cuda", "--storage", "/content"], check=True)
```

Le contrôle affiche l'espace libre du volume désigné. L'estimation de la taille à copier et de la place après extraction sera faite dans le flux de préparation. Les notebooks sont prévus pour les phases correspondantes. [FAQ de Google Colab](https://research.google.com/colaboratory/faq.html)

## Vérifications et limites

- Sur Mac arm64, installation terminée dans le venv Python 3.12.16. `pip check` ne signale aucune dépendance cassée. Les huit imports passent, avec PyTorch 2.15.0, torchvision 0.29.2, NumPy 2.5.5, pandas 3.1.2, OpenCV 5.1.0.95, matplotlib 3.11.2, scikit-image 0.26.0 et Ultralytics 8.4.225.
- Le nouveau contrôle par défaut valide le calcul et le gradient sur CPU. Forcer CUDA sur ce Mac échoue avec un message indiquant de sélectionner un GPU Colab. Le contrôle historique sur MPS précédait le choix CPU uniquement.
- `py_compile` réussit. Un chemin de stockage inexistant est rejeté par le script.
- Colab et CUDA restent à vérifier. Les partitions réelles, les essais sur données et les entraînements restent à faire lors des phases autorisées. Le protocole a été confronté aux pages 1–2 et 12–13 du PDF dans `docs/source/`, extraites avec PDFKit. Les points à confirmer figurent dans le protocole.

## Trois questions

1. Pourquoi deux images d'une même plongée doivent-elles rester dans la même partition ?
2. Quel rôle la validation joue-t-elle dans le choix d'un checkpoint ?
3. Si P1 s'améliore sur les images restaurées, qu'a-t-on gardé fixe dans la comparaison ? Qu'est-ce qui change en P2 ?
