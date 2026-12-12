# Phase 4 — Pilote de restauration de TrashCan sur Kaggle

## Conditions à produire

La Fiche 09 demande un détecteur entraîné sur les originaux puis gelé pour P1, et le même type de détecteur réentraîné sur les images restaurées pour P2. Le projet retient l’ablation A/B/C et le comparateur gray world + CLAHE. P1 évaluera les cinq conditions sur le même test. Pour P2, je propose une condition par variante V1/V2/V3 et une condition classique de contrôle, avec la brute P1 comme référence commune. La fiche décrit P2 sur les images restaurées. Elle ne nomme pas séparément un P2 classique. La validation correspond à la condition d’entraînement. Un minimum de trois graines par condition s’appliquera au détecteur en phase 5. [Fiche 09 et consignes générales](../source/Fiches_Projets_IA_pages_01-02_12-13.txt) · [Protocole](../protocol.md)

| Condition | P1 | P2 proposé | Nouveaux fichiers image |
| --- | --- | --- | ---: |
| Originale | Train et validation originaux, test original | Référence partagée | 0 |
| Classique | Test 1 082 | Train 5 048, validation 1 082, réutilisation du test P1 | 7 212 |
| V1 officielle | Test 1 082 | Train 5 048, validation 1 082, réutilisation du test P1 | 7 212 |
| V2 officielle | Test 1 082 | Train 5 048, validation 1 082, réutilisation du test P1 | 7 212 |
| V3 officielle | Test 1 082 | Train 5 048, validation 1 082, réutilisation du test P1 | 7 212 |
| **Total proposé** | | | **28 848** |

Le test seul représente 4 328 dérivés pour P1. Les 24 520 dérivés supplémentaires permettent P2, y compris le contrôle classique. Si le calendrier impose un arbitrage, décider avant tout usage du test applicatif si le P2 classique est reporté. Le classique de P1 reste alors présent et le total descend à 22 718. Le choix découle du budget et de la portée de la comparaison, en conservant les trois variantes CycleGAN. Les scores UIEB ne servent pas à en éliminer une.

## Géométrie et annotations

Le manifeste TrashCan comporte 3 967 images de 480 × 270 et 3 245 de 480 × 360. Le plan proposé garde exactement les dimensions et le système de coordonnées de chaque original. Pour les trois générateurs A→B, utiliser des tuiles natives de **128 × 128 avec pas 96 et recouvrement 32 px**. Compléter les marges par réflexion, assembler avec des poids de fusion dégressifs et ramener la sortie au cadre d’origine. Les tuiles conservent la taille en pixels des petits déchets, tout en respectant la taille d’entrée d’apprentissage. La fusion réduit le risque de raccord visible, mais des changements de teinte entre tuiles, de la trame ou la disparition d’un détail restent possibles. Appliquer le classique à l’image complète en conservant les réglages gray world et CLAHE, et documenter que les tuiles CLAHE couvrent davantage de pixels à cette résolution.

Le pilote produit les sorties pour **30 sources**, 15 du train et 15 de la validation. Le tirage déterministe privilégie la diversité des séquences, des deux formats, des classes, des petits objets ainsi que des contrastes et luminances. Ces deux dernières mesures servent d’indicateurs de visibilité. Pour V1, V2 et V3, il compare les tuiles à l’inférence directe à résolution native, avec padding miroir jusqu’au multiple de 4 et retrait exact du padding. Le classique est calculé une fois sur l’image entière. Si les deux stratégies aboutissent, cela donne **210 PNG** répartis sur sept conditions. Les planches montrent des vignettes dans les deux modes et les boîtes YOLO superposées. Examiner les contours, les raccords, le flou, les halos, les trames et la visibilité des petits déchets. Arrêter la stratégie d’inférence sur ce retour visuel avant le test.

Les labels YOLO de la phase 1 gardent les mêmes classes, identifiants et coordonnées normalisées. Les associer aux PNG restaurés par identifiant et copier les octets des labels lorsque le chargeur YOLO exige l’arborescence `images/` et `labels/`. Vérifier leur hash et les cas à label vide. Par exemple, une image de 480 × 270 ressort en 480 × 270, et une boîte de son label se retrouve au même emplacement. Vérifier automatiquement dimensions, unicité des ID, groupes de séquence, partition et cohérence des labels, puis examiner des surimpressions avant/après. Un déplacement apparent d’objet créé par le GAN reste un défaut de restauration à consigner.

## Calcul, stockage et reprise

- Les quatre séries représentent **12,9 Go de pixels RGB non compressés**. Drive dispose de **5,69 Go libres** d’après l’état communiqué. Les transferts s’écrivent dans le stockage temporaire Colab, et les résultats s’archivent sur le Mac et, pour la reprise, en datasets Kaggle privés. Le temps et le stockage de production seront évalués à partir du pilote avec les tailles PNG réelles, ventilées par stratégie, méthode, partition et format. Le test est estimé à partir des observations train et validation du même format. L’estimation de ZIP ajoute les labels et une marge de 2 Kio par fichier image pour l’index et les métadonnées. Les bornes calculées avec les minima et maxima du pilote sont des scénarios indicatifs. Les sorties réelles peuvent dépasser cette plage.
- **Kaggle GPU gratuit en premier**. Le classique utilise le CPU et chaque CycleGAN passe à tour de rôle sur le GPU. Le pilote mesure les temps d’inférence synchronisés, le temps d’encodage PNG, la mémoire CUDA maximale allouée et réservée et la place libre sur le volume Kaggle. La mémoire réservée inclut le cache de PyTorch. Le rapport laisse la place Drive indéfinie depuis Kaggle. Les durées projetées couvrent l’inférence et l’encodage. Il faut ajouter le transfert et la validation des archives. [Documentation Kaggle](https://www.kaggle.com/docs/notebooks)
- Chaque ZIP indépendant couvre au plus **250 images**, pour une méthode et une partition. Les dossiers de travail n’existent que pendant la fabrication du lot. Après vérification du ZIP, leurs copies de travail sont libérées. Télécharger chaque lot validé au fur et à mesure et garder les ZIP sur le Mac, hors d’un dossier synchronisé avec Drive. Une nouvelle session peut rattacher ces lots dans un dataset Kaggle privé, qui peut contenir les ZIP ou leurs contenus décompressés. Rassembler une méthode par dataset ou dossier distinct, sans superposer ses images à celles d’une autre méthode. Le script recalcule les hashes des images et des labels avant de passer au prochain lot. Une coupure dans un lot est reprenable image par image tant que le volume local subsiste. Après perte de session, les ZIP sauvegardés servent de points durables et le lot inachevé resté seulement en local peut être à refaire.

## Fichiers et livrables

| Fichier | Rôle |
| --- | --- |
| `configs/phase_04.json` | Gel, effectifs, paramètres du pilote, tuiles, PNG et nombre d’images par lot. Les sélections des checkpoints et les réglages classiques sont repris de la phase 3. |
| `scripts/export_trashcan_phase_04.py` | Création et contrôle des ZIP, extraction côté Kaggle, transfert des seuls fichiers nécessaires. |
| `src/aquavision/generation/trashcan.py` | Vérifie le gel, les labels, les images source et choisit les 30 identifiants. |
| `src/aquavision/generation/restoration.py` | Normalisation RGB, padding, fusion des tuiles et mesures synchronisées. |
| `src/aquavision/generation/pilot.py` | Génère les conditions du pilote, planches, boîtes, tableau visuel et projections. |
| `src/aquavision/generation/batches.py` | Sauvegarde chaque image complétée, assemble les ZIP et vérifie les reprises. |
| `scripts/generate_trashcan.py` | Orchestre le pilote, le plan approuvé, la production par lots et l’inventaire. |
| `notebooks/04_transfert_trashcan_colab.ipynb` | Colab CPU, lecture Drive et téléchargement des ZIP temporaires. |
| `notebooks/04_generation_trashcan.ipynb` | Interface Kaggle GPU pour le pilote, les lots après accord et les vérifications. |
| `tests/test_phase_04.py` | Géométrie, échantillonnage hors test, estimation, corruption et reprise. |

Dans Drive ou un espace privé autorisé, livrer les PNG par méthode et partition, les labels et configurations consommables par YOLO, un manifeste par lot et un manifeste global. Chaque ligne doit conserver ID, séquence, partition, chemin et hash de l’original, du label et de la sortie, dimensions, méthode, paramètres d’inférence, commit et checkpoint. Ajouter un README, un résumé des volumes et durées, les contrôles d’intégrité et les planches annotées de vérification. Déclarer les sources TrashCan et JAMSTEC. Publier seulement les métadonnées et figures dont le partage est autorisé. [Checklist de remise](../deliverables.md)

L’inférence fait passer des pixels dans le générateur A→B dont les poids sont déjà sélectionnés. Les poids ne sont pas mis à jour. Pour un original de 480 × 270, les deux approches rendent 480 × 270. Le même label peut être recopié octet pour octet, et une boîte autour d’un petit déchet garde les mêmes coordonnées.

## Publication Git

```bash
cd ~/MyProjects/AquaVision-smart
git add -- README.md docs/data_card.md docs/deliverables.md docs/progress.md docs/protocol.md \
  docs/phases/{phase_03,phase_04}.md report/outline.md report/sections/resultats_uieb.tex \
  configs/phase_04.json notebooks/{04_transfert_trashcan_colab,04_generation_trashcan}.ipynb \
  scripts/{export_trashcan_phase_04,generate_trashcan}.py \
  src/aquavision/generation/{__init__,trashcan,restoration,pilot,batches}.py tests/test_phase_04.py
git diff --cached --check &&
  git commit -m "Préparer le pilote et la reprise de la phase 4 TrashCan" &&
  git push -u origin HEAD &&
  git rev-parse HEAD
```

La commande inclut le bilan de phase 3 et la section IEEE qui étaient prêts localement.

## Exécution autorisée du pilote

1. **Colab CPU, cellules 1 et 2.** Renseigner le SHA Git. Garder `DRIVE = /content/drive/MyDrive/AquaVision-smart`. `FROZEN` pointe vers le dossier figé de phase 1. `RUNS` pointe vers `Drive/AquaVision-smart/runs/phase_02_reference` avec les dossiers `uieb-100-01`, `uieb-100-v2-01`, `uieb-100-v3-01`.
2. **Colab, cellules 3 et 4.** Produire puis télécharger `trashcan-pilote-entrees.zip` et `trashcan-poids-reference.zip` depuis `/content/transfert-trashcan-phase04/`. Le premier contient les 30 images et leurs labels, le manifeste complet comme métadonnée, `FROZEN.json`, les noms de classes et la sélection. Le second contient pour chaque variante `best_psnr.pt`, `history.json`, `summary.json` et `verified.json`. La cellule 5 reste désactivée.
3. **Kaggle privé, cellules 1 à 3.** Utiliser deux datasets privés et les rattacher avec Add Input. Kaggle peut décompresser un ZIP importé. Renseigner `DATA_INPUT` et `WEIGHT_INPUT` avec les fichiers sous `/kaggle/input` ou les dossiers décompressés. Activer GPU et Internet et renseigner le même `COMMIT`. La cellule 3 contrôle les entrées et l’espace local.
4. **Kaggle, cellules 4 et 5.** Mettre `LANCER_PILOTE = True` et exécuter la cellule 4. Exécuter la cellule 5, ouvrir quelques planches puis télécharger `/kaggle/working/aquavision-phase04/trashcan-pilote-rapport.zip`. Transmettre ce ZIP en privé. Il comprend le rapport dont le SHA-256 est affiché, la sélection, les tailles, temps, pics GPU et la revue visuelle à compléter. Garder les cellules **6 à 8 désactivées**. [Création et accès aux datasets privés Kaggle](https://www.kaggle.com/docs/datasets)

## Production et reprise après décision

Après revue et accord, récupérer `pilot_selection.json` dans le ZIP du rapport et utiliser la cellule 5 de Colab pour préparer `trashcan-fige-complet.zip` dans `/content`. Le télécharger et l’attacher en privé. Remplacer l’entrée du pilote dans Kaggle par cette entrée complète, puis rejouer les cellules 1 à 3. En cellule 6, renseigner le rapport du pilote, son SHA approuvé, la stratégie retenue et le motif visuel. Garder `P2_CLASSIQUE = True` pour les 28 848 sorties, ou le désactiver si le report a été décidé à l’avance.

Conserver `plan.json`, `plan.sha256` et `dataset.yaml` sur le Mac. Après approbation du nouveau SHA, la cellule 7 reçoit ce plan et la méthode, la partition et le nombre de nouveaux lots souhaités. Après chaque lot, télécharger le ZIP validé, dont le SHA est affiché. Après une interruption, rattacher les lots validés et le plan au notebook. Renseigner `LOTS_DURABLES` avec les dossiers privés qui contiennent les ZIP ou leurs contenus décompressés, puis réutiliser le même plan et le même SHA. En cas de verrou résiduel, vérifier qu’aucun processus n’écrit avant de retirer ce verrou vide. La cellule 8 contrôle les lots disponibles et produit le manifeste global, l’inventaire des lots manquants et la fiche du dataset. Aucun entraînement YOLO n’est associé à ces cellules.

## Vérifications et questions

Les 25 tests CPU passent. Ils vérifient notamment la restitution exacte d’une image par un modèle identité, l’absence de test dans la sélection, la conservation des labels, l’estimation de stockage, la reprise après interruption et la détection d’un ZIP corrompu. Un transfert et un pilote artificiels ont vérifié 28 sorties sur quatre sources, avec les planches. Les trois vrais checkpoints ont été rechargés sur CPU et ont rendu 480 × 270 dans les deux modes à partir d’une entrée artificielle. Le pilote réel GPU et ses chiffres restent à produire avant toute autorisation de production.

1. Pourquoi les boxes YOLO restent-elles valables après la fusion des tuiles ?
2. Qu’apporte l’inférence native au contrôle des raccords ?
3. Quels fichiers faut-il garder pour reprendre une session perdue ?
