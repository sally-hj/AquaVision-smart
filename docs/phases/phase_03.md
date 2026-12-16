# Phase 3 — Évaluation finale UIEB

Cette phase mesure sur les images de test la proximité des restaurations aux références UIEB et décrit leurs propriétés visuelles. Une référence UIEB est une amélioration sélectionnée. Elle ne représente pas nécessairement les couleurs physiques de la scène. La validation a servi à choisir les checkpoints puis sert ici uniquement à calibrer le seuil de proximité. Les images du test sont ouvertes après validation du plan. Aucune conclusion sur YOLO ne peut être tirée de cette évaluation.

## Entrées vérifiées et géométrie

Le script recoupe les 150 identifiants du manifeste figé et refuse un fichier manquant ou dont le SHA-256 diffère. Pour chaque `best.pt` de phase 2, il compare identité, configuration et provenance aux journaux sur 9 600 pas, vérifie la série des validations et la sélection du meilleur pas, puis charge strictement les poids de G_AB. Les pas retenus sont V1 9 280, V2 5 760, V3 7 680. Les empreintes de poids et de journaux sont mesurées à la préparation puis revérifiées avant le test. Aucune empreinte du poids provenant d’un archivage indépendant n’a été fournie. L’inférence est exécutée en mode évaluation, sans gradients.

Comme en validation, charger en RGB et redimensionner directement à 128 × 128 par Pillow BICUBIC, avec le filtrage de réduction intégré à Pillow et sans passe d’antialiasing supplémentaire. Le rapport d’aspect peut changer et la transformation est commune aux cinq conditions et à la référence. Le générateur reçoit les tenseurs `[1,3,128,128]` en [−1,1]. Après inférence, borner, ramener à [0,255] et arrondir aux entiers 8 bits. Les scores portent sur les **pixels mêmes qui sont exportés** en PNG sans perte. Pas de traitement spécifique à une variante. Exemples de chemins : `images/V1/<id>.png` et `images/reference/<id>.png`.

## Comparateur et métriques

Gray world calcule la moyenne de chaque canal RGB, puis multiplie chaque canal par la moyenne des trois moyennes divisée par sa propre moyenne. Un canal de moyenne inférieure à 1 sur [0,255] garde un gain de 1. Borner chaque gain à [0,5 ; 2] limite l’amplification du bruit et la saturation. Arrondir et saturer en RGB 8 bits, convertir en Lab 8 bits OpenCV puis appliquer CLAHE sur L uniquement, avec une limite 2 et une grille 8 × 8, soit des tuiles de 16 px. Retour en RGB. Le contraste est ainsi traité localement et séparément de la chrominance. Le filtre s’applique **après** le redimensionnement. Ces réglages ont été fixés a priori, sans recherche d’hyperparamètres. [Documentation CLAHE](https://docs.opencv.org/4.x/d6/db6/classcv_1_1CLAHE.html)

| Mesure | Définition utilisée |
| --- | --- |
| PSNR | Principal. `10 log10(255² / MSE)`, avec MSE sur tous les pixels et canaux RGB. Une égalité exacte donne +∞. |
| SSIM | Similarité locale de structure par canal RGB, puis moyenne. scikit-image, plage 255, fenêtre gaussienne de sigma 1,5, covariance avec dénominateur N. |
| UIQM | Convention du code d’évaluation FUnIE-GAN, dérivée des trois termes de Panetta. RGB 8 bits converti en flottant, couleur en axes R−G et (R+G)/2−B, netteté Sobel/EME, contraste de Michelson RGB sans PLIP. Tuiles entières 10 × 10, bord résiduel ignoré, pondération par nombre de tuiles. L’adaptation utilise des indices entiers et une contribution nulle pour les gradients plats et les rapports indéfinis. Ce score ne doit pas être comparé numériquement à une implémentation utilisant le contraste PLIP de l’article. |
| UCIQE | Formule de Yang et Sowmya. Lab D65 scikit-image, même facteur 1/100 pour L*, a*, b*. Pondère l’écart-type de la chroma, l’écart des quantiles 99 et 1 % de L et la moyenne de C / √(C² + L²), avec saturation nulle en cas de dénominateur nul. |

Références et conventions numériques. [SSIM](https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf) · [scikit-image](https://scikit-image.org/docs/stable/api/skimage.metrics.html) · [UIQM de Panetta et al.](https://doi.org/10.1109/JOE.2015.2469915) · [Convention FUnIE-GAN, MIT](https://github.com/xahidbuffon/FUnIE-GAN/blob/master/Evaluation/uqim_utils.py) · [UCIQE](https://doi.org/10.1109/TIP.2015.2491020)

UIQM et UCIQE sont descriptifs. Un contraste plus fort ou des couleurs plus saturées ne signifient pas nécessairement une meilleure image. Les valeurs non finies et leur cause restent dans le CSV. Une série qui contient une valeur non finie a une moyenne et, pour PSNR, un intervalle indisponibles dans le JSON. Aucun calcul sur un sous-ensemble filtré ne remplace la série complète.

## Bootstrap et analyse visuelle

Pour chaque réplique, tirer autant de groupes que de groupes présents, uniformément et avec remise. Prendre toutes les images des groupes tirés. Diviser la somme des scores par le nombre d’images tirées, y compris leurs répétitions. Chaque image contribue avec le même poids dans la réplique. Les mêmes 2 000 tirages, graine 42, servent à toutes les méthodes et aux différences traitement moins brute pour un même identifiant. IC percentile aux quantiles 2,5 et 97,5 %. Ces intervalles décrivent l’incertitude liée aux images évaluées, avec un seul entraînement par variante.

La planche représentative utilise six identifiants tirés sans remise avec graine 42, indépendamment des scores. Les planches extrêmes sélectionnent par traitement jusqu’à deux gains et deux baisses de PSNR, avec départage par identifiant. Examiner couleurs, détails, contours artificiels et objets altérés après exécution, sans modifier le pipeline. Les cas non finis sont signalés dans le CSV et le fichier de sélection des planches.

L’analyse des voisins utilise des descripteurs HOG en niveaux de gris (9 orientations, cellules 16 × 16, blocs 2 × 2, L2-Hys), normalisés L2 et comparés par distance euclidienne. La galerie contient les 320 brutes et 320 références réellement utilisées pour apprendre. Le seuil est le quantile 1 % des distances au plus proche voisin des 200 images de validation (100 brutes et 100 références). Sur test, calculer pour chaque condition la distance, le voisin et le taux de signalement. Montrer jusqu’à huit signalements les plus proches. Une proximité HOG demande une lecture visuelle. Elle ne prouve pas une fuite, et des scènes similaires peuvent échapper à ce contrôle. Aucun exemple signalé n’est retiré du test.

## Fichiers et exécution

- `src/aquavision/evaluation/image_quality.py` calcule le comparateur et les scores sur les tableaux RGB. L’adaptation des conventions métriques et le code de la phase ont été rédigés avec l’assistance de Codex.
- `group_statistics.py` exige la grille complète des identifiants et méthodes et calcule les IC par groupes. `uieb.py` vérifie les entrées, exécute les générateurs et produit les exports.
- `scripts/evaluate_uieb.py` expose préparation, test explicite et vérification. `configs/phase_03.json` décrit les choix scientifiques. `requirements/phase_03.txt` fixe Pillow, NumPy et scikit-image. Le plan enregistre aussi les versions de PyTorch, OpenCV et SciPy.
- `notebooks/historical/03_evaluation_uieb.ipynb` appelle le script. `tests/test_phase_03.py` couvre les cas artificiels.

```sh
git diff --check
git add configs/phase_03.json requirements/phase_03.txt notebooks/historical/03_evaluation_uieb.ipynb \
  scripts/evaluate_uieb.py src/aquavision/evaluation/{image_quality,group_statistics,uieb}.py \
  tests/test_phase_03.py docs/{progress,protocol}.md docs/phases/phase_03.md report/references.bib
git commit -m "Préparer l’évaluation finale UIEB"
git push -u origin HEAD
git rev-parse HEAD
```

Dans Colab, choisir un runtime CPU gratuit. Coller le SHA dans `COMMIT` et vérifier `FROZEN`, `RUNS` et `OUTPUT`. Utiliser un dossier de sortie neuf. Exécuter 1 à 6. Après conflit Pillow ou NumPy, redémarrer la session et reprendre 1 à 3 avant de continuer. Examiner `configuration.json` et `prepared.json` avant d’activer la cellule 7 avec l’empreinte du plan affichée. La cellule 8 vérifie et affiche les résultats. Un lancement interrompu peut laisser un dossier partiel sans `COMPLETE.json`. Conserver ce dossier et diagnostiquer l’arrêt avant d’envisager une réexécution avec le même plan.

À transmettre depuis Drive : `prepared.json`, `configuration.json`, `execution.json`, `statistics.json`, `scores.csv`, `neighbors.csv` et les planches en privé. L’export complet conserve également les 900 PNG, leur manifeste, leurs empreintes et la sélection des exemples.

## État et questions

Le code et le notebook sont implémentés. Les 12 tests locaux sont passés, dont quatre nouveaux tests artificiels. La commande de test sans autorisation a été rejetée. Le chargement des poids réels, la calibration sur Colab et le test final restent à exécuter. Aucun score UIEB de test n’a été produit. La génération TrashCan et YOLO sont réservés aux phases suivantes.

1. Pourquoi les mêmes identifiants sont-ils utilisés pour toutes les méthodes ?
2. Pourquoi rééchantillonner des groupes plutôt que des images isolées ?
3. Pourquoi un meilleur score UIQM ne prouve-t-il pas une meilleure détection ?

## Résultats reçus et diagnostic initial

Le run Colab exporte 150 paires, 750 scores et 900 PNG, avec zéro ligne non finie d’après `execution.json`. Les six JSON reçus passent leur contrôle SHA-256 et les 900 lignes du manifeste ont été recoupées avec le manifeste figé. Les CSV et images restent nécessaires pour la contre-vérification indépendante des scores individuels et de l’aspect visuel.

| Condition | PSNR moyen (dB) | IC 95 % PSNR (dB) | Δ PSNR vs brute et IC 95 % (dB) | SSIM | UIQM | UCIQE |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| Brute | 17,735 | [16,951 ; 18,658] | Référence | 0,763 | 2,775 | 0,322 |
| Classique | 16,329 | [15,843 ; 16,811] | −1,407 [−2,362 ; −0,533] | 0,818 | 3,280 | 0,308 |
| V1 | 18,106 | [17,712 ; 18,511] | +0,371 [−0,514 ; +1,184] | 0,617 | 3,242 | 0,388 |
| V2 | 17,711 | [17,340 ; 18,094] | −0,024 [−0,912 ; +0,764] | 0,572 | 3,300 | 0,382 |
| V3 | 17,894 | [17,480 ; 18,307] | +0,159 [−0,721 ; +0,958] | 0,603 | 3,279 | 0,399 |

Les trois IC appariés CycleGAN incluent zéro. Le classique réduit le PSNR moyen et présente le SSIM moyen le plus élevé. Les mesures sans référence ne suffisent pas à juger le naturel des couleurs ou des textures. Pour `756_img_`, la sélection exportée indique −31,55 dB en V1 et environ −30,5 à −31,3 dB dans les autres conditions traitées. Le calcul des scores absolus nécessite `scores.csv` et les PNG natifs brute, V1 et référence. Conserver cette évaluation avec sa provenance. Toute future adaptation doit se faire sur train/validation et toute nouvelle mesure sur le même test doit être signalée comme postérieure à sa consultation.

## Proposition de réévaluation de la série officielle

Les consignes générales et la Fiche 09 demandent des comparaisons à budget égal, des partitions figées, un IC bootstrap à 95 % pour la métrique principale, une recherche des plus proches voisins du train dans un espace de caractéristiques, des réussites, des échecs et une analyse des artefacts. Pour AquaVision, la fiche demande les trois variantes à 128 px, gray world + CLAHE, PSNR et SSIM sur UIEB, et UIQM/UCIQE à interpréter avec prudence. Cette proposition traite la restauration UIEB. L’utilité sur TrashCan se mesurera séparément avec les protocoles applicatifs de la fiche. [Consignes générales et Fiche 09](../protocol.md#exigences-confirmées)

1. Préserver les poids de la série préliminaire de 30 époques et les artefacts de son évaluation, exécutée au commit `212109bfb0f90b4f25f073f69ec5c4ec7c5ae0ba`. Garder le plan, les scores, les intervalles, les figures et les empreintes. Réserver un dossier de sortie et un profil distincts à la série officielle de 100 époques. Inscrire dans le plan et le rapport « réévaluation sur le même test UIEB après consultation antérieure ». Les nouveaux poids ont été choisis sur validation.
2. Une fois le plan approuvé, adapter le chargeur d’évaluation à l’architecture officielle au commit `2a7afba2895d52556dd5dfe07e8555ef657ced6f`. Garder le chargement de l’ancien profil. Le script actuel attend l’architecture AquaVision et les journaux de 9 600 pas. Avant d’ouvrir le test, vérifier les poids réels du tableau, leurs identités, le gel, le maximum de PSNR dans chaque journal et le chargement strict de G_AB. Vérifier le décodage et la géométrie sur validation. Fixer les dépendances, le plan et leurs empreintes.
3. Reprendre les mêmes 150 paires et groupes figés, la géométrie RGB bicubique 128 × 128, le comparateur gray world + CLAHE et les conventions de métriques archivées. Produire brute, classique, V1, V2, V3 et référence. Rapporter PSNR principal, SSIM, UIQM et UCIQE. Utiliser 2 000 rééchantillonnages conjoints par groupe, graine 42, pour les IC 95 % de PSNR, en incluant les écarts traités − brute et les contrastes d’ablation V2 − V1 et V3 − V2.
4. Fixer la calibration HOG et les règles de figures avant la réévaluation. Revenir à la galerie des images réellement utilisées dans le train et au seuil défini par validation. Rapporter les distances, taux de signalement, planche des voisins, exemples représentatifs et extrêmes, avec lecture de la couleur, du flou, des trames, des contours et des zones sombres. Laisser tous les cas dans les calculs. Sauvegarder plan, configuration, CSV, statistiques, figures, manifeste et PNG dans le nouveau dossier. Déclarer la limite d’une seule graine générative et l’exposition antérieure au test.
5. Présenter la comparaison V1/V2/V3 de la série officielle à budget commun comme l’ablation principale. Le résultat initial reste une référence historique. Les écarts entre séries mêlent la durée, l’architecture et le calendrier d’apprentissage. Utiliser le test uniquement pour rapporter les résultats de la réévaluation.

| Modèle officiel | Époque | Pas | SHA-256 de `best_psnr.pt` |
| --- | ---: | ---: | --- |
| V1 `uieb-100-01` | 37 | 11 840 | `18ee092e07863587a388968775534bf487ad2d1a0b467dc7d901d964fefb03e8` |
| V2 `uieb-100-v2-01` | 26 | 8 320 | `9a5a640196e8bd818977360ef872dee2a5b8b659f4dbc8c78d748e58a19208f4` |
| V3 `uieb-100-v3-01` | 25 | 8 000 | `aa72670df80bdd5d9be4c10ff0d056303369bf153a6a33ac4b88d31d2bce42ea` |

Proposition consignée le 12 décembre 2026. L’adaptation et la réévaluation attendent l’accord de l’utilisateur.

## Mode d’emploi du profil officiel à 100 époques

Implémentation autorisée. Le [notebook Colab CPU](../../notebooks/03_evaluation/03_evaluation_uieb_reference.ipynb) prépare le nouveau profil `reference-100`. La cellule d’évaluation est désactivée par défaut et attend l’approbation du plan par SHA-256. Le profil et les résultats historiques de la série de 30 époques restent archivés. La réévaluation utilise les mêmes 150 paires après consultation antérieure du test.

| Fichier | Rôle |
| --- | --- |
| `configs/phase_03_reference.json` | Fige les trois poids, leurs pas, leurs empreintes et les contrastes de la série officielle. Les réglages de géométrie, de métriques et de bootstrap viennent de `phase_03.json`. |
| `src/aquavision/evaluation/reference_models.py` | Vérifie les fichiers de provenance, les 32 000 pas, le meilleur PSNR, le SHA-256 et la compatibilité des poids. Instancie seulement le générateur officiel G_A, dans le sens A→B, sur CPU et en mode évaluation. |
| `scripts/reevaluate_uieb_reference.py` | Sépare préparation, test autorisé, vérification et archivage. Associe les résultats partiels à l’empreinte du plan. |
| `src/aquavision/evaluation/uieb.py` | Réutilise le décodage, le classique, les métriques et HOG. En mode reprise, valide les PNG déjà écrits avant de réutiliser les mesures d’une paire. |
| `src/aquavision/evaluation/group_statistics.py` | Applique les mêmes tirages de groupes aux conditions et à leurs écarts. Ajoute au nouveau profil l’écart-type et les taux par image. |
| `src/aquavision/evaluation/uieb_report.py` | Export des tableaux, écarts par image, planches d’ablation, grille de revue et graphiques PNG et PDF. |
| `requirements/phase_03_reference.txt` | Ajoute Matplotlib aux dépendances historiques. |
| `tests/test_phase_03_reference.py` | Vérifie les comparaisons, le verrou d’autorisation, les graphiques et la reprise sur données artificielles. |

Les cinq méthodes reçoivent la même brute redimensionnée, et les comparaisons avec référence utilisent la même version redimensionnée de sa référence UIEB. Par exemple, pour une paire, la brute fournit les entrées du classique et des trois générateurs. Les six PNG sont conservés, puis on obtient cinq lignes dans `scores.csv`, chacune portant le même identifiant et le même groupe. Le plan sélectionne les six identifiants représentatifs avant ouverture des images de test. La configuration fixe aussi les règles des planches extrêmes, qui sont remplies après les mesures.

- **PSNR** mesure l’erreur pixel par pixel face à la référence. Un PSNR plus élevé correspond à une erreur quadratique plus faible. **SSIM** compare luminance, contraste et structure locale, toujours face à la référence.
- **UIQM** et **UCIQE** décrivent chacune des propriétés des seules sorties. UIQM combine couleur, netteté et contraste. UCIQE combine dispersion chromatique, contraste de luminance et saturation. Un score plus élevé peut correspondre à une augmentation indésirable de saturation ou de contraste.
- **Écarts et incertitude.** Rapporter la moyenne et l’écart-type d’échantillon, sur les images, puis les IC percentiles à 95 % du PSNR après 2 000 tirages de groupes entiers avec la graine 42. Utiliser les mêmes tirages pour toutes les conditions et les contrastes. Les pourcentages décrivent la hausse, la baisse et l’égalité numérique à `1e-12` près, avec une catégorie indéfinie. Une égalité de pixels produit un PSNR infini et reste dans le CSV. Les résumés non finis restent indisponibles, et les graphiques signalent le nombre de valeurs hors distribution finie.
- **Contrôle visuel.** Les planches combinent six exemples fixes, les gains et dégradations extrêmes face à la brute, les contrastes V2 − V1 et V3 − V2 et les voisins du train. La grille à remplir documente contours, perte de détails, flou, trames, halos, teintes et zones sombres. Une proximité HOG est un signal à examiner visuellement. Les exemples signalés restent dans les calculs.

### Placer les entrées dans Drive

Sous `Mon Drive/AquaVision-smart/`, conserver le dossier de phase 1 `data/prepared/phase_01/fige-4e198c6dfda3f7ec53fd65b9ff3f48045a1c0a19e55eab8b9d7ea31be273dca4/` avec `FROZEN.json`, `uieb_manifest.json` et les images UIEB aux chemins du manifeste.

| Dossier sous `runs/phase_02_reference/` | Fichiers à déposer |
| --- | --- |
| `uieb-100-01/` | `best_psnr.pt`, `history.json`, `summary.json`, `verified.json` |
| `uieb-100-v2-01/` | `best_psnr.pt`, `history.json`, `summary.json`, `verified.json` |
| `uieb-100-v3-01/` | `best_psnr.pt`, `history.json`, `summary.json`, `verified.json` |

Extraire les poids des ZIP complets privés. Prendre les journaux dans le ZIP du même run. Les autres checkpoints servent à l’archivage des entraînements. Garder dossiers et poids privés, en dehors de Git.

### Publier puis exécuter sur Colab

```bash
cd ~/MyProjects/AquaVision-smart
git add -- README.md docs/deliverables.md docs/protocol.md docs/progress.md \
  docs/phases/phase_02.md docs/phases/phase_03.md report/README.md \
  configs/phase_03_reference.json requirements/phase_03_reference.txt \
  notebooks/03_evaluation/03_evaluation_uieb_reference.ipynb scripts/evaluate_uieb.py \
  scripts/reevaluate_uieb_reference.py src/aquavision/evaluation/group_statistics.py \
  src/aquavision/evaluation/uieb.py src/aquavision/evaluation/reference_models.py \
  src/aquavision/evaluation/uieb_report.py tests/test_phase_03_reference.py
git diff --cached --check &&
  git commit -m "Préparer la réévaluation UIEB des modèles officiels" &&
  git push -u origin HEAD &&
  git rev-parse HEAD
```

1. Importer le nouveau notebook dans Colab privé avec un runtime CPU. Cellule 1, renseigner `COMMIT`, puis vérifier `FROZEN`, `RUNS` et `OUTPUT`. La sortie par défaut est `results/phase_03/uieb-reference-100-01/`.
2. Exécuter les cellules **2 à 5** pour installer, contrôler les versions, monter Drive et lancer les tests artificiels.
3. Exécuter la cellule **6**. Vérifier les trois époques et les empreintes, le seuil HOG, les identifiants prédéfinis et la mesure CPU sur trois paires de validation. Pour un contrôle avant accord, transmettre `prepared.json`, `prepared.sha256` et `configuration.json`.
4. Après approbation du plan, saisir son SHA dans `SHA_PLAN_APPROUVE` et mettre `EXECUTER_TEST = True` en cellule **7**. Après une interruption, conserver le même commit, dossier, versions et SHA. Rejouer 1 à 4 puis 7. Chaque paire achevée est réutilisée après vérification de ses six PNG. Si `test/.running` subsiste, confirmer l’arrêt du processus avant de retirer ce répertoire vide.
5. Exécuter **8**, puis **9**. Les résultats sont dans `test/` et les deux ZIP dans `exports/`, sous le dossier de sortie. Transmettre en privé `uieb-reference-100-01-leger.zip`, qui contient les tableaux, la provenance, les figures et `COMPLETE.json`. Conserver le ZIP complet privé pour les 900 PNG. Si la grille visuelle est annotée, transmettre une copie à part pour préserver les empreintes de l’export.

### Vérifications locales et éléments pour le rapport IEEE

Le nouveau chargeur a vérifié et rechargé le vrai checkpoint V2 au pas et à l’empreinte attendus, puis produit des sorties finies de forme 128 × 128 sur CPU avec une entrée artificielle. Huit inférences ont pris en moyenne environ 35 ms par image sur le Mac, hors lecture, mesures et sauvegarde. La cellule 6 mesure les trois générateurs dans l’environnement Colab. Les 21 tests locaux passent et couvrent notamment métriques, compatibilité historique, statistiques, interruption, corruption d’un PNG et production des graphiques. Un essai séparé de bout en bout avec 150 paires et trois modèles artificiels a vérifié 900 PNG, 750 lignes et les deux ZIP. L’exécution réelle sur les 150 paires UIEB reste en attente d’approbation.

Dans le rapport, décrire la géométrie commune, l’ablation V2 − V1 et V3 − V2 et les contrôles HOG. Présenter le PSNR avec son IC et les écarts appariés, la graine unique, la nature des références UIEB et la consultation antérieure du test. Utiliser les PDF vectoriels pour les graphiques et légender les planches avec les règles de sélection.

1. Pourquoi le bootstrap tire-t-il des groupes entiers ?
2. Pourquoi un meilleur UIQM peut-il accompagner un halo plus visible ?
3. Que prouve l’empreinte approuvée avant ouverture du test ?

## Résultats de la réévaluation officielle et clôture

Le run `uieb-reference-100-01` a terminé sur Colab CPU au commit `b3e78d6650a4c4532d62e1b2c3088a590488517b`. L’inférence et l’export ont pris 267,3 s selon `execution.json`. Le ZIP léger comporte 27 entrées dont 26 artefacts vérifiés par SHA-256 contre `COMPLETE.json`. Le plan et la configuration sont identiques à ceux approuvés. Les empreintes des trois poids archivés V1, V2 et V3 ont aussi été recalculées localement.

Le manifeste de sortie contient exactement les 150 identifiants du test figé et six entrées par identifiant. Les groupes, sources, références, dimensions et checkpoints correspondent au plan et au manifeste UIEB. Les 750 lignes de scores contiennent une ligne finie par couple image–méthode. Les quatre métriques ont été recalculées sur les 150 comparaisons affichées dans les planches, répétitions comprises. La cellule 8 a vérifié les empreintes des 900 fichiers natifs dans Drive. Les PNG natifs individuels ne figurent pas dans le ZIP léger.

### Scores et écarts appariés

| Condition | PSNR moyen ± é.-t. (dB) | IC 95 % PSNR (dB) | SSIM moyen ± é.-t. | UIQM moyen ± é.-t. | UCIQE moyen ± é.-t. |
| --- | ---: | ---: | ---: | ---: | ---: |
| Brute | 17,735 ± 5,381 | 16,951 à 18,658 | 0,7627 ± 0,1393 | 2,7754 ± 0,6948 | 0,3220 ± 0,0778 |
| Gray world + CLAHE | 16,329 ± 3,105 | 15,843 à 16,811 | **0,8183** ± 0,0765 | 3,2798 ± 0,3557 | 0,3080 ± 0,0686 |
| V1 officielle | 18,750 ± 2,680 | 18,340 à 19,189 | 0,6460 ± 0,1267 | 3,4277 ± 0,1633 | **0,3852** ± 0,0326 |
| V2 officielle | 19,028 ± 2,752 | 18,595 à 19,486 | 0,7017 ± 0,0829 | 3,4259 ± 0,1738 | 0,3737 ± 0,0279 |
| V3 officielle | **19,222** ± 2,716 | 18,785 à 19,674 | 0,7080 ± 0,0808 | **3,4703** ± 0,1408 | 0,3739 ± 0,0282 |

Les cellules du tableau suivant donnent l’écart moyen et la part des images en hausse et en baisse entre parenthèses. Le PSNR inclut l’IC 95 % de l’écart. Il n’y a aucune égalité ni valeur indéfinie dans ces contrastes. Pour UIQM et UCIQE, une hausse indique un changement numérique de l’indice.

| Contraste | Δ PSNR dB (↑ % / ↓ %) et IC 95 % | Δ SSIM (↑ % / ↓ %) | Δ UIQM (↑ % / ↓ %) | Δ UCIQE (↑ % / ↓ %) |
| --- | --- | --- | --- | --- |
| Classique − brute | −1,4066 (39,3 / 60,7), −2,362 à −0,533 | +0,0557 (65,3 / 34,7) | +0,5044 (90,0 / 10,0) | −0,0140 (40,7 / 59,3) |
| V1 − brute | +1,0151 (65,3 / 34,7), 0,116 à 1,792 | −0,1166 (24,0 / 76,0) | +0,6523 (93,3 / 6,7) | +0,0633 (75,3 / 24,7) |
| V2 − brute | +1,2925 (67,3 / 32,7), 0,370 à 2,119 | −0,0610 (31,3 / 68,7) | +0,6504 (96,0 / 4,0) | +0,0517 (72,0 / 28,0) |
| V3 − brute | +1,4870 (72,0 / 28,0), 0,558 à 2,315 | −0,0546 (35,3 / 64,7) | +0,6949 (93,3 / 6,7) | +0,0520 (72,0 / 28,0) |
| V1 − classique | +2,4217 (74,0 / 26,0), 1,792 à 3,067 | −0,1723 (3,3 / 96,7) | +0,1479 (64,0 / 36,0) | +0,0772 (88,7 / 11,3) |
| V2 − classique | +2,6991 (76,7 / 23,3), 2,076 à 3,320 | −0,1167 (7,3 / 92,7) | +0,1460 (68,0 / 32,0) | +0,0657 (84,7 / 15,3) |
| V3 − classique | +2,8936 (77,3 / 22,7), 2,303 à 3,526 | −0,1103 (8,0 / 92,0) | +0,1905 (69,3 / 30,7) | +0,0659 (87,3 / 12,7) |
| V2 − V1 | +0,2774 (60,7 / 39,3), 0,069 à 0,483 | +0,0556 (86,7 / 13,3) | −0,0018 (53,3 / 46,7) | −0,0116 (24,0 / 76,0) |
| V3 − V2 | +0,1945 (67,3 / 32,7), 0,037 à 0,367 | +0,0064 (58,7 / 41,3) | +0,0444 (70,7 / 29,3) | +0,0002 (50,7 / 49,3) |

Le recalcul indépendant utilise les mêmes 2 000 tirages à la graine 42 sur les 150 groupes du test, chacun représenté par une image. Les intervalles portent sur les écarts appariés observés sur ce test, avec une graine par générateur et sans correction de comparaisons multiples. L’intervalle de V3 − V2 exclut zéro sur le PSNR, avec un effet de taille modeste et des régressions individuelles. Sur validation, l’écart V3 − V2 était de −0,076 dB et le SSIM moyen était presque identique. Les deux partitions donnent des résultats différents sur ce contraste. Les indices UIQM et UCIQE n’évaluent directement ni la fidélité d’une teinte ni la détectabilité d’un déchet.

Les 750 couples image–méthode coïncident avec la première évaluation, et les scores individuels de la brute et du classique sont identiques. Par rapport aux modèles de 30 époques, les modèles officiels gagnent en moyenne 0,644, 1,317 et 1,328 dB pour V1/V2/V3, et 0,0286, 0,1297 et 0,1051 de SSIM. UIQM augmente de 0,186, 0,126 et 0,191 et UCIQE diminue de 0,0027, 0,0085 et 0,0248. Architecture, durée, calendrier et procédure d’optimisation ont changé entre les deux séries. Ces écarts historiques décrivent l’ensemble de ces changements.

### Lecture des planches

- Sur `136_img_`, V2 conserve mieux les contours fins de la structure que V1 et atténue une partie de sa texture artificielle. Des reflets artificiels persistent. Sur `906_img_`, V2 réduit la dominante verte et retrouve des tons proches de la référence, mais adoucit les détails du visage.
- Sur `5830`, V3 améliore le PSNR et le SSIM face à V2 et réduit la teinte rouge du plongeur. Sur `374_img_`, elle produit une dominante jaune sur l’animal et perd 2,48 dB face à V2. Sur `614_img_`, les poissons sont plus proches de la référence avec V3 et une ombre marquée reste visible sous eux.
- Sur `98_img_` et `15003`, une trame apparaît dans les zones lisses des sorties CycleGAN et les détails se fondent. Sur `203_img_`, la brute est déjà proche de sa référence et le plongeur devient plus sombre, bruité ou entouré d’un halo. Sur `756_img_`, la brute vaut 50,90 dB et 0,999 de SSIM. Les sorties V2 et V3 adoucissent le bord de la raie et donnent 18,19 et 18,79 dB.
- Sur `98_img_`, V2 passe de 17,13 à 23,82 dB face à la brute alors que le SSIM descend de 0,864 à 0,817. Une couleur globale plus proche peut réduire l’erreur quadratique tout en dégradant des contrastes et formes locaux, ici sur la silhouette et le fond. Le classique garde souvent plus de détails et peut pousser les teintes vers le rose, par exemple sur `579_img_`.
- Au seuil HOG de 0,320553, les signalements sont brute 1/150, classique 2/150, V1 2/150, V2 0/150 et V3 0/150. Les cinq lignes concernent quatre sources. Les rapprochements de `243_img_` et `539_img_` avec `775_img_` partagent surtout des textures de récif. Les groupes figés et les empreintes des sources diffèrent. La grille ne confirme aucun doublon visuel évident. HOG peut laisser échapper des similarités de scène ou des détails locaux.

**Phase 3 clôturée.** L’export se conserve avec le plan approuvé et le premier résultat historique. Il s’agit d’une réévaluation après consultation antérieure du même test UIEB. Le [texte IEEE](../../report/sections/results_en.tex) reprend les résultats et leurs limites. Le [plan TrashCan](phase_04.md) est soumis à accord.
