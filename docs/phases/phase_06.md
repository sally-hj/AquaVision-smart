# Phase 6 · Remise et vérification locale

## Éditions retenues

Le dossier privé `~/Documents/AquaVision-Submission/` comprend le notebook académique exécuté, la source IEEE illustrée, son ZIP autonome et le PDF de cette édition. L’[index des notebooks](../../notebooks/README.md) permet de retrouver les recettes techniques par phase. Les copies antérieures utiles se trouvent sous `~/Documents/AquaVision-Archives/2026-12-15/`. Les données, les poids et les sorties individuelles restent en stockage contrôlé. Le [notebook académique](../../presentation/AquaVision_Smart_FINAL_ACADEMIC.ipynb) est inclus dans la copie préparée pour un accès privé autorisé.

## Vérification des données

L’archive UIEB téléchargée a le SHA-256 `2643879a51a4ead86fa988b08a62016dba753ff21bce4b5675fb18f694f7f240`. Les 900 PNG sont répartis en 150 identifiants appariés, avec géométrie RGB de 128 × 128. Les six conditions couvrent Original, Reference, Classic et les trois CycleGAN. Le ZIP et les copies de la remise ont été contrôlés avec le manifeste officiel. La commande d’importation est reproductible depuis la racine du dépôt.

```bash
python scripts/archive_uieb_submission.py --import-delivery \
  "$HOME/Downloads/AquaVision_UIEB_Test_Reference100_PRIVATE.zip" \
  "$HOME/Documents/AquaVision-Submission/04_Generated_Datasets/UIEB_Restored"
```

Les 12 ZIP TrashCan et les 124 lots internes réutilisent les octets certifiés lors de l’audit de phase 4, avec 5 048 images train, 1 082 validation et 1 082 test par méthode. Total des restaurations officielles : 450 CycleGAN UIEB, 21 636 CycleGAN TrashCan et 7 362 Classic. Les planches de validation CycleGAN et les archives de développement sont conservées à part. Les archives RAR UIEB complètes, le ZIP brut TrashCan et les JSON COCO d’origine restent à récupérer du stockage source pour compléter les données initiales.

## Contrôle de la présentation

Le ZIP de l’article illustré a recompilé localement en TeX à partir de ses sources autonomes. Les 29 modules Python se sont importés sur le Mac. La suite CPU exécutée lors du rangement contient 46 tests, 42 réussis et 4 ignorés faute de checkout amont dans le runtime de test. Les 18 notebooks techniques déplacés sont identiques octet pour octet. Les 20 fichiers de configurations et de chiffres scientifiques comparés sont inchangés. Les huit JPEG des planches de détection intégrées dans le notebook académique correspondent aux planches du ZIP officiel. Ces vérifications travaillent avec les artefacts et les fixtures existants.

Voir les [conditions de partage et d’accès](../data_submission/README.md), la [fiche des données](../data_card.md) et le [protocole](../protocol.md).
