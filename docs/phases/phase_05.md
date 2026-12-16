# Phase 5A · Préparation et essai technique YOLO sur TrashCan

**Phase 5A clôturée.** Les quatre conditions restaurées ont été assemblées et vérifiées sur CPU. Le run technique Kaggle a atteint deux époques après une reprise. La suite officielle a été autorisée après revue de la graine 42 et du pilote Mosaic.

## Exigences de la fiche

La Fiche 09 demande un détecteur préentraîné ou initialisé depuis zéro, séparé de CycleGAN, un protocole avec détecteur gelé et un protocole avec réentraînement sur les images restaurées. Elle exige mAP et rappel sur TrashCan et une analyse de la visibilité et des couleurs des déchets. Les consignes générales demandent au moins trois graines pour le détecteur, moyenne et écart-type, IC de la métrique principale, scores par classe et exemples de réussites et d’échecs. Les cinq conditions sont la brute, Gray World + CLAHE et les trois variantes CycleGAN. Les 312 groupes, les 14 classes et toutes les annotations restent ceux du gel. [Consignes p. 1–2 et Fiche 09](../protocol.md#exigences-confirmées) · [Protocole du projet](../protocol.md)

## Modèles et comparaisons

YOLOv8n Detection est cohérent avec le protocole. Cette version compacte, d’environ 3,2 millions de paramètres sur COCO, limite le coût de 15 entraînements. Chaque run repart d’une même copie de `yolov8n.pt` préentraînée sur COCO, avec une sortie adaptée aux 14 classes et transfert des poids de forme compatible. Le poids initial COCO et Ultralytics 8.3.228 sont épinglés dans la configuration de phase 5. Le préentraînement concerne uniquement le détecteur. [Modèles YOLOv8](https://docs.ultralytics.com/models/yolov8) · [Protocole du projet](../protocol.md)

| Expérience | Entraînement par graine | Sélection du poids | Évaluation de test par graine |
| --- | --- | --- | --- |
| P1 | Un détecteur sur les 5 048 originales | 1 082 originales de validation | Cinq passages sur les mêmes 1 082 identifiants, une fois par condition |
| P2 | Quatre détecteurs indépendants, un par méthode restaurée | 1 082 dérivés de validation de la méthode correspondante | Quatre passages, chacun dans le domaine de son train |

Les graines retenues sont 42, 43 et 44 pour chacun des cinq apprentissages. Un modèle P1 reste gelé pendant ses cinq évaluations. P2 partage le résultat original de P1 comme témoin. Cela donne **15 entraînements et 27 évaluations distinctes du test** (15 en P1 et 12 supplémentaires en P2), en plus des validations par époque. Pour mesurer l’effet de l’adaptation au domaine, comparer par exemple P2 V2 et P1 V2 sur les mêmes images V2.

## Budget et réglages retenus

| Paramètre | Valeur commune | Justification |
| --- | --- | --- |
| Durée officielle | 50 époques, arrêt anticipé désactivé (`patience=0`) | Budget identique, suivi à chaque époque |
| Géométrie | `imgsz=640`, mise à l’échelle avec marges, évaluation sur toile fixe | Conserver les proportions et appliquer la géométrie aux boîtes |
| Lot | 16, AMP sur CUDA, un GPU | Débit et mémoire. Si le contrôle initial échoue faute de mémoire, figer 8 pour tous les runs avant le lancement officiel |
| Optimiseur | AdamW, `lr0=0.001`, `lrf=0.1`, cosinus, warmup 3 époques, `weight_decay=0.0005`, `nbs=batch` | Règle commune et explicite |
| Aléatoire | `seed=42/43/44`, `deterministic=True` | Comparaisons appariées par graine. Documenter les limites de reproductibilité GPU |
| Augmentation | Retournement horizontal 0,5 au train, boîtes retournées avec l’image | Même probabilité partout. Désactiver les variations HSV, le mélange d’images, le multi-échelle et les affines supplémentaires |
| Validation | À chaque époque sur le domaine d’entraînement | Sélectionner le maximum de mAP50–95, départager les ex æquo par la première époque |

Fixer la recette complète, y compris les transformations éventuellement activées par défaut par la version choisie. L’image 480 × 270 est agrandie proportionnellement à 640 × 360 avant l’ajout des marges. Les prédictions sont remappées à la géométrie native et comparées aux boîtes du gel. Valider la sélection du checkpoint selon la mAP50–95 choisie, indépendamment du score composite que la bibliothèque peut appeler `fitness`. La durée de 50 époques pour YOLO est le choix validé en phase 5A. Le lot nominal est égal au lot réel, 16 ou 8, pour réaliser une mise à jour à chaque batch et disposer d’un état complet en fin d’époque. [Paramètres d’entraînement Ultralytics](https://docs.ultralytics.com/modes/train)

Le run technique dure deux époques avec validation à chaque époque. Le code s’arrête après la première, sauvegarde, puis reprend à la seconde. Avec un warmup de trois époques conservé, l’essai vérifie le démarrage et la reprise pendant le warmup. Le calendrier officiel de 50 époques utilisera le cosinus après cette phase de démarrage. Les poids techniques restent séparés des 15 runs officiels. Si le lot 16 dépasse la VRAM, utiliser un nouveau dossier technique avec le lot 8 et retenir un lot commun avant les runs officiels.

## Mesures et incertitude

- **mAP50–95 principale.** Moyenne de la précision moyenne (AP) des classes, calculée sur des seuils d’IoU de 0,50 à 0,95 par pas de 0,05. Une IoU élevée exige une localisation plus précise. **mAP50** rapporte cette métrique au seuil 0,50. Les tableaux donneront aussi l’AP par classe, les nombres de boîtes et de groupes. Prévoir un même évaluateur COCO versionné, avec ses conventions de filtrage et de limite de détections. [Évaluateur de référence COCO](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)
- **Précision, rappel et F1.** Calculer à confiance 0,25 et IoU 0,50, par appariement un-à-un dans la même classe. La précision est la proportion de détections correctes. Le rappel est la proportion d’objets annotés retrouvés. Le F1 est la moyenne harmonique de la précision et du rappel. Donner le détail par classe, la moyenne macro et la matrice de confusion avec une case de fond pour les erreurs et omissions. Pour l’AP, conserver dès 0,001, avec NMS 0,70, au plus 300 prédictions exportées par image et plafond de l’AP COCO à 100. Les métriques de validation natives d’Ultralytics servent à la sélection. L’évaluateur COCO à version figée sera implémenté et vérifié avant le test.
- **Variabilité.** Donner les scores des 3 graines puis moyenne ± écart-type d’échantillon. Pour chaque score principal et chaque écart apparié, IC percentile à 95 % par 2 000 tirages avec remise des 79 groupes de test, à la graine 42. Réutiliser les mêmes groupes tirés dans toutes les conditions et pour les trois graines. Recalculer l’AP sur les détections mises en commun dans chaque tirage et donner un identifiant distinct aux copies d’un groupe tiré plusieurs fois. Faire la moyenne des trois scores à l’intérieur d’un tirage. Ces IC décrivent la variabilité des séquences pour les graines observées.
- **Contrastes.** Pour chacune des quatre restaurations, calculer P1 transformé − P1 original, P2 transformé − P1 original et P2 transformé − P1 transformé. Rapporter les écarts en points avec leurs IC de mAP50–95. Un IC large ou couvrant zéro rend la direction du gain incertaine. Lire l’ensemble des contrastes en tenant compte de leur multiplicité. Les classes absentes d’un tirage ont une AP indéfinie. Les omettre du macro de ce tirage avec le même masque dans les conditions comparées et publier leur taux d’absence. Présenter les IC par classe avec leur support et signaler leur caractère conditionnel lorsqu’une classe manque dans certains tirages. `trash_cup` est présente dans deux groupes de test, ce qui réduit fortement la portée d’un résultat pour cette classe.
- **Revue visuelle.** Fixer avant test une grille appariée avec boîtes annotées et prédictions, même échelle et même seuil. Sélectionner des identifiants reproductibles, notamment ceux avec petites boîtes (aire native sous 1 024 px²). Ajouter des exemples identifiés par des règles symétriques de réussite et d’échec, avec boîtes et scores. Documenter faux positifs, objets manqués, confusions, trames, flou et changements de couleur. Les images sans objet retenu restent dans l’évaluation.
- **Fuites résiduelles.** Reprendre le contrôle de groupes et d’empreintes de TrashCan, et le contrôle de voisins HOG déjà réalisé sur UIEB. Pour les scènes TrashCan proches entre vidéos, proposer un contrôle descriptif sur les originaux par voisins HOG du train, avec seuil calibré sur train et validation, taux de rapprochements et grille de cas. Présenter ce contrôle comme complément de la séparation par groupes. Ses résultats sur le test seront documentés avec les métriques finales et ne déclencheront aucun réglage du détecteur.

## Stockage privé, calcul et reprise

1. Préparer cinq entrées Kaggle **privées**, une par condition. Chaque racine a `images/{train,val,test}/`, `labels/{train,val,test}/` et `dataset.yaml`. Pour l’original, partir de `trashcan-fige-complet.zip`. Pour chaque dérivé, prendre les trois paquets vérifiés de cette méthode et extraire uniquement ses images, labels et métadonnées. Garder les archives du Mac comme sauvegarde. Conserver des versions d’entrées et des empreintes liées au plan et au gel. Fabriquer au besoin le YAML d’exécution avec la racine Kaggle réelle. Attacher seulement les entrées nécessaires à l’entraînement ou au lot d’évaluation. Les contrôles recoupent chemin, SHA, classe, ID, groupe et dimensions. [Données Kaggle](https://www.kaggle.com/docs/datasets)
2. Utiliser un GPU CUDA gratuit de Kaggle. Chaque run entraîne 252 400 images-époques et valide 54 100 images-époques. Les mesures techniques de 205,424 s puis 63,413 s par époque produisent deux scénarios de planification, **13,8 à 28,0 h** pour les 15 entraînements avec validation. Le pipeline 5B mesure aussi la validation séparément. Consulter le budget détaillé et vérifier le quota disponible. Les bootstrap se calculent en CPU à partir des prédictions exportées. [Accélérateurs et quotas Kaggle](https://www.kaggle.com/docs/notebooks)
3. Les archives dérivées observées occupent 7,177 Go et l’original compressé environ 0,185 Go. Prévoir 6 à 8 Go de travail en préparant une condition à la fois et en évitant les caches d’images. Prévoir initialement 1 à 3 Go durables pour 15 derniers checkpoints, 15 meilleurs et quelques instantanés, plus prédictions et journaux. Relever tailles et espace libre lors du premier run. Les sauvegardes restent sur le Mac et dans des versions Kaggle privées.
4. L’essai sauvegarde chaque époque. Pour l’étape officielle, retenir le dernier snapshot, le meilleur selon la validation et des copies périodiques avec une rétention à préciser selon la mesure de taille. Garder configurations, provenance, métriques par époque et empreintes. Exporter un snapshot privé après un run ou à une pause avant échéance et vérifier que le téléchargement contient les sorties. Si la session disparaît, rattacher le snapshot, contrôler poids, paramètres, versions et SHA des données, copier le run dans `/kaggle/working` et reprendre depuis le dernier état complet qui conserve l’optimiseur et l’époque. Vérifier le calendrier et tester la reprise sur un essai technique avant les runs officiels. Conserver la distinction entre poids d’inférence et état de reprise. [Reprise Ultralytics](https://docs.ultralytics.com/modes/train) · [Sauvegarde de versions Kaggle](https://www.kaggle.com/docs/notebooks)

## Feu vert et livrables

Après revue du run 5A et accord, préparer le lancement des 15 runs dans des dossiers séparés par méthode et graine. La phase d’évaluation figera et signera le plan, les poids sélectionnés sur validation, l’évaluateur, les seuils et les comparaisons avant le test. Le test reste réservé à la mesure finale. Livrer alors les 15 journaux et poids privés, les prédictions par graine, les tableaux de métriques et d’IC, les visuels et la section IEEE avec les limites.

## Fichiers de 5A

| Fichier | Rôle |
| --- | --- |
| `configs/phase_05.json` | Poids COCO, SHA du gel et du plan de production, paramètres, budget technique et règles de la future évaluation |
| `scripts/prepare_yolo_datasets.py` et `src/aquavision/detection/dataset.py` | Vérifient le gel et assemblent une méthode à partir de ses trois ZIP groupés |
| `scripts/train_yolo.py` et `src/aquavision/detection/training.py` | Servent de point d’entrée pour l’essai Kaggle et adaptent le trainer Ultralytics à la géométrie, au contrôle des arguments et à la reprise |
| `src/aquavision/detection/checkpoints.py` | Conserve poids et métriques ensemble, actualise `last.pt` et `best.pt`, vérifie et restaure les ZIP |
| `requirements/phase_05.txt` | Version Ultralytics et dépendances ajoutées sur Kaggle sans réinstaller PyTorch et torchvision CUDA |
| `notebooks/05_detection/05a_yolo_trashcan_kaggle.ipynb` | Appelle les scripts dans l’ordre, de l’installation à l’export final |
| `tests/test_phase_05.py` | Vérifie les labels vides, l’isolement train/validation, les entrées des ZIP, la sélection et les sauvegardes sur données artificielles |
| `report/sections/methods_en.tex` | Décrit le protocole de détection et les réglages de la phase 5A |

### Géométrie et augmentations

Pour un original de 480 × 270, le chargeur conserve les proportions, agrandit l’image à 640 × 360 et complète le cadre de 640 × 640 avec 140 pixels de marge en haut et en bas. Les coordonnées des boîtes suivent cette opération. Au train, le retournement horizontal est la seule augmentation aléatoire, à probabilité 0,5. Au chargement, la liste des transformations est explicite. Les variations de teinte, saturation, luminosité, permutation de canaux et transformations implicites via Albumentations sont désactivées. Ces variations pourraient effacer ou accentuer l’effet des corrections colorimétriques que le projet compare. Les mosaïques, mélanges et affines aléatoires sont également désactivés. La validation applique uniquement le cadrage et la mise en tenseurs.

### Choix de `best.pt` et reprise

Dans la distribution épinglée, `fitness` pondère à 1 la mAP50–95 et à 0 la précision, le rappel et la mAP50. Le code compare ces deux valeurs à chaque validation. Il sélectionne lui-même `best.pt` depuis le journal, en gardant la première époque en cas d’égalité. Le journal d’Ultralytics affiche le progrès par batch. Le script ajoute l’avancement par époque et le temps restant estimé. [Code du trainer épinglé](https://github.com/ultralytics/ultralytics/blob/v8.3.228/ultralytics/engine/trainer.py) · [Calcul de fitness épinglé](https://github.com/ultralytics/ultralytics/blob/v8.3.228/ultralytics/utils/metrics.py)

Le dossier `epochs/001` contient le premier checkpoint complet et ses métriques. Le modèle d’entraînement en pleine précision, l’EMA utilisée pour la validation, l’optimiseur, le scaler AMP, le scheduler et les états aléatoires sont enregistrés à une frontière d’époque. Le chargeur est réamorcé avec une graine calculée à partir de la graine du run et de l’époque. Le script vérifie la reprise à partir de l’époque suivante et consigne l’état de l’optimiseur. Les alias `last.pt` et `best.pt` pointent vers les checkpoints correspondants, ce qui économise de la place. Un run terminé reste protégé. En cas de coupure au milieu d’une époque, seule la dernière époque entièrement sauvegardée peut être reprise. L’égalité bit à bit sur GPU n’a pas été vérifiée.

### Provenance et droits

Ultralytics YOLOv8, Glenn Jocher, Ayush Chaurasia et Jing Qiu, 2023. Le projet utilise le paquet `ultralytics==8.3.228` et le poids COCO `yolov8n.pt` publié parmi les assets v8.3.0. Le SHA-256 vérifié est `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`. Ultralytics publie YOLOv8 sous AGPL-3.0 et propose une licence Enterprise. La phase est réalisée sous le régime AGPL-3.0 avec le code du pipeline et sa provenance déclarés. Les données, visuels privés et poids ne sont pas ajoutés au dépôt. Respecter également les conditions TrashCan et créditer ses auteurs et JAMSTEC. [Citation et licence YOLOv8](https://docs.ultralytics.com/models/yolov8/#citations-and-acknowledgments) · [Poids source](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) · [Licence TrashCan](https://conservancy.umn.edu/server/api/core/bitstreams/7d6d9dbc-ee9f-4078-877a-19fc7037035f/content)

## Assemblage depuis le Mac

Réutiliser le dataset privé original `salmaaithaji/aquavision-trashcan-complet`. Les quatre autres entrées privées seront `aquavision-trashcan-classic`, `aquavision-trashcan-v1`, `aquavision-trashcan-v2` et `aquavision-trashcan-v3`. L’essai 5A n’a besoin que des originaux. Les dossiers assemblés sur ce Mac après vérification sont dans `/private/tmp/aquavision-phase05-assembly/`. Si ce dossier temporaire a disparu, le recréer avec les commandes ci-dessous. La destination doit être vide pour chaque méthode. Le script lit un lot à la fois et écrit uniquement les fichiers utiles. Il ajoute le YAML, l’audit, le plan et le manifeste de provenance.

```sh
cd "$HOME/MyProjects/AquaVision-smart"
BASE="$HOME/Documents/AquaVision-Data"
READY="$BASE/yolo-private"
SOURCE="$HOME/Downloads/trashcan-fige-complet.zip"
REPORT="data/processed/phase_04d-84d8b81d/rapport-verification.json"
for METHOD in classic V1 V2 V3; do
  PYTHONPATH=src .venv/bin/python scripts/prepare_yolo_datasets.py \
    --method "$METHOD" --source "$SOURCE" --grouped "$BASE/$METHOD" \
    --plan "$BASE/plan/plan.json" --report "$REPORT" --output "$READY/$METHOD" || break
done
```

Pour le transfert, ouvrir le dossier de la méthode et créer un ZIP avec `dataset.yaml`, `images/`, `labels/` et `provenance/` à la racine. Une commande possible depuis ce dossier est `zip -q -0 -r ../trashcan-classic-yolo.zip dataset.yaml images labels provenance`. Adapter le nom à la méthode et utiliser un nom neuf pour chaque transfert. Charger ce ZIP dans **New Dataset** avec la visibilité **Private**, vérifier dans la liste de fichiers que les dossiers sont accessibles, puis noter la version exacte de l’entrée. Les fichiers `audit.json` permettent de recouper 5 048 / 1 082 / 1 082 images, 14 classes et 152 / 81 / 79 groupes, ainsi que les 2 150 labels vides dans chaque condition. Les ZIP initiaux restent la sauvegarde de phase 4. [Datasets Kaggle](https://www.kaggle.com/docs/datasets)

## Publication du code et exécution Kaggle

```sh
cd "$HOME/MyProjects/AquaVision-smart"
git status --short
git add README.md docs/phases/phase_05.md docs/progress.md docs/protocol.md \
  configs/phase_05.json requirements/phase_05.txt \
  src/aquavision/detection/__init__.py src/aquavision/detection/dataset.py \
  src/aquavision/detection/checkpoints.py src/aquavision/detection/training.py \
  scripts/prepare_yolo_datasets.py scripts/train_yolo.py tests/test_phase_05.py \
  notebooks/05_detection/05a_yolo_trashcan_kaggle.ipynb \
  report/references.bib report/sections/methods_en.tex
git diff --cached --stat
git commit -m "Prépare le pipeline YOLO et l’essai Kaggle de phase 5A"
git push -u origin HEAD
git rev-parse HEAD
```

Le README, le protocole et l’avancement contiennent aussi les mises à jour de clôture précédentes. Les commandes ajoutent les chemins listés et laissent les autres modifications de phase 4 dans la copie de travail.

Importer `notebooks/05_detection/05a_yolo_trashcan_kaggle.ipynb` dans Kaggle en privé. Activer GPU et Internet. Attacher l’entrée originale existante. La colonne **Réglage** indique les valeurs à saisir.

| Cellule | Étape | Réglage |
| --- | --- | --- |
| 1 | Chemins | `COMMIT` = SHA Git complet publié, `SOURCE = Path("/kaggle/input/datasets/salmaaithaji/aquavision-trashcan-complet")`, `BATCH = 16`, `RUN_ID = "tech-original-s42-01"` |
| 2 | Installation | Conserver PyTorch et torchvision de Kaggle |
| 3 | GPU et poids COCO | Vérifier CUDA, NMS et le SHA du poids |
| 4 | Données de développement | Vérifier 6 130 couples image/label train et validation |
| 5 | Première époque | `LANCER_PREMIERE = True`, `ZIP_REPRISE = ""`, `SHA_REPRISE = ""` |
| 6 | Sauvegarde | Télécharger le ZIP de pause depuis **Output** et noter son SHA |
| 7 | Reprise | `REPRENDRE = True`, vérifier la reprise à l’époque 2 |
| 8 | Contrôle final | Télécharger le ZIP final, regarder les prédictions de validation et l’estimation |

En cas d’interruption de session, rattacher le ZIP de pause en entrée privée, garder le SHA et le `RUN_ID` du run, réexécuter 1 à 4 puis mettre en cellule 5 `LANCER_PREMIERE = False`, `ZIP_REPRISE` égal au fichier rattaché et `SHA_REPRISE` égal au SHA sauvegardé. Vérifier que le dossier de run a été restauré puis passer à la cellule 7. Si le dossier est encore accessible en session, passer directement à 7 après les cellules de préparation. Un verrou `.running` restant après arrêt forcé doit faire l’objet d’une vérification de processus avant intervention manuelle. En cas de VRAM insuffisante pendant le premier essai, utiliser `BATCH = 8` et `RUN_ID = "tech-original-s42-batch8-01"` pour repartir du poids COCO dans un nouveau dossier.

Transmettre les deux ZIP techniques et leurs SHA, ou au minimum `summary.json`, `resume.json`, `execution.json`, `dataset-audit.json`, `results.csv` et les prédictions de validation. Conserver les checkpoints dans les ZIP privés. Pour une erreur, joindre le premier message du script au-dessus du `CalledProcessError` et la sortie de la vérification GPU.

## Vérifications réalisées et points à observer

L’assemblage des quatre conditions sur le Mac a vérifié 28 848 couples image/label depuis les 124 lots. Sur l’entrée originale, le script a vérifié 5 048 paires au train et 1 082 en validation. Le chargeur Ultralytics épinglé a retrouvé 4 152 et 947 boîtes, ainsi que 1 579 et 284 labels vides, respectivement. Les effectifs du test proviennent du manifeste figé dans l’essai. Le SHA du poids COCO a été recalculé. Un essai d’intégration CPU artificiel avec Ultralytics 8.3.228 a exécuté une époque, créé un ZIP, déplacé le run, repris à l’époque 2 et rechargé `best.pt` pour une prédiction. La suite CPU a compté 27 tests réussis et quatre tests historiques ignorés faute de checkout CycleGAN officiel déclaré. Les mesures obtenues dans Kaggle figurent au bilan ci-dessous.

1. Pourquoi la validation reste-t-elle dans le même domaine que le train pour P2 ?
2. Pourquoi désactiver les augmentations de couleur dans cette comparaison ?
3. Que permet de récupérer le checkpoint de reprise en plus des poids du détecteur ?

## Clôture 5A · Essai réel sur Tesla T4

Le run `tech-original-s42-01` a utilisé le commit `a09cc03d45de2c5ddaff21b1a9701301e554dd16`, le lot 16, AMP et la graine 42. Le chargeur consigne bien 5 048 images et 4 152 boîtes au train, puis 1 082 images et 947 boîtes en validation. Le YAML d’exécution correspond au parcours de développement. Le test n’a pas servi à l’audit de détection.

| Contrôle | Résultat |
| --- | --- |
| ZIP final | SHA-256 `569ae85dcf3ff422196b0bc5aa7eb1a123ad142f1b08dc9487ada39c5f1e65fd`, identique à la cellule 8. Les 17 membres indexés correspondent à leurs empreintes. |
| ZIP de pause | SHA-256 recalculé `fce074f758bb8eac4935b4b529040be87c458992c9943fdea0a8ed29d4a347a6`. Les 8 membres indexés correspondent à leurs empreintes. La sortie transmise affichait deux fois l’empreinte du ZIP final. |
| `best.pt` | Époque 1. SHA-256 `13ff43d399837774048e6dd61d7c2025b7018d3ce7b4ed05405b7779fda8e10b`. Le checkpoint de cette époque est identique dans les deux ZIP et a été rechargé sur CPU. |
| `last.pt` | Époque 2. SHA-256 `0c6b4b8a020e28c5feeb9196c58f5fe2ffc6b4cf86ebeebad479d651c1760ad8`. Rechargé sur CPU avec poids, optimiseur, EMA, scheduler, scaler et états aléatoires. |

La reprise commence à l’époque 2, avec 183 entrées d’état AdamW, un scheduler à l’indice 0 et une EMA à 316 mises à jour. À la fin, le scheduler est à l’indice 1 et l’EMA à 632. Le compteur des pas AdamW passe de 307 à 623. La première époque compte ainsi neuf mises à jour sautées au démarrage en AMP, cohérentes avec le scaler descendu à 128. La deuxième époque enregistre 316 pas supplémentaires avec une échelle stable. Les paramètres et états AdamW vérifiés sont finis et le nouveau journal 5B consignera ces compteurs à chaque époque.

| Mesure Kaggle | Époque 1 | Époque 2 |
| --- | ---: | ---: |
| Pertes train box / cls / dfl | 1,38073 / 4,54496 / 1,34342 | 1,28594 / 2,65341 / 1,27084 |
| Pertes validation box / cls / dfl | 1,83903 / 3,56187 / 1,78878 | 1,74208 / 3,54413 / 1,60588 |
| mAP50–95 | 0,01703 | 0,01369 |
| mAP50 | 0,03285 | 0,02535 |
| Précision | 0,33770 | 0,46462 |
| Rappel | 0,10886 | 0,06632 |
| Durée train + validation | 205,424 s | 63,413 s |
| Pic mémoire allouée | 1,951 Go | 1,950 Go |
| Pic mémoire réservée | 2,525 Go | 2,624 Go |

Les deux époques restent dans le warmup. La baisse des pertes ne garantit pas une hausse de l’AP ou du rappel. La précision et le rappel affichés par Ultralytics sont calculés au seuil qui maximise son F1 moyen sur la validation. Le seuil fixe de 0,25 sert au visuel et aux mesures futures prévues. L’époque 1 a le meilleur score de validation. Deux époques sur une seule graine suffisent pour vérifier le pipeline et la reprise. Les comparaisons scientifiques utiliseront les runs officiels. [Calcul des métriques Ultralytics](https://github.com/ultralytics/ultralytics/blob/v8.3.228/ultralytics/utils/metrics.py)

Un recalcul indépendant des métriques d’inférence sur les 1 082 originaux de validation confirme le classement. En CPU FP32 autonome, la mAP50–95 est de 0,01652 puis 0,01378, et la mAP50 de 0,03207 puis 0,02550. La précision est de 0,33755 puis 0,46386, et le rappel de 0,10622 puis 0,06875. Le GPU Kaggle effectuait la validation pendant l’entraînement avec AMP. Les petits écarts sont compatibles avec cette différence de parcours. Les pertes ci-dessus proviennent des journaux signés et recoupés avec le CSV.

Les six JPEG exportés proviennent du même groupe de validation. Le préfixe `train/` dans l’identifiant source vient de la partition officielle d’origine. Le manifeste figé indique `val` pour chacune des six images. Deux images ont un label vide et quatre contiennent chacune une boîte `trash_unknown_instance`. Aucune boîte n’est affichée au seuil 0,25, et une nouvelle prédiction CPU avec `best.pt` donne également zéro boîte sur ces six images. Cette planche montre surtout un objet peu contrasté répété dans le temps. Elle illustre le fonctionnement de l’export et une omission locale, avec une diversité limitée.

Le lot 16 est retenu pour les trois graines. Le pic réservé représente 16,8 % des 15,636 Go de l’appareil. Les deux durées mesurées diffèrent d’un facteur 3,24. Le journal ne sépare pas la lecture, l’entraînement et la validation, ni n’établit la cause du premier passage plus lent. Le périmètre et les hypothèses de budget sont détaillés dans le [guide 5B](phase_05b.md).
## Suite officielle

- [P1 sur les originaux, graines 43 et 44](phase_05b.md#suite-officielle-sur-kaggle--graines-43-et-44)
- [Bilan du pilote Mosaic clôturé à 25](phase_05b_mosaic.md)
- [P2 sur les quatre domaines restaurés et plan d’évaluation finale](phase_05c.md)
