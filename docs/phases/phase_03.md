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
- `notebooks/03_evaluation_uieb.ipynb` appelle le script. `tests/test_phase_03.py` couvre les cas artificiels.

```sh
git diff --check
git add configs/phase_03.json requirements/phase_03.txt notebooks/03_evaluation_uieb.ipynb \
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
