# Phase 5B · Pilote correctif Mosaic

**Pilote clôturé à l’époque 25.** La recette officielle reste sans Mosaic. Les ZIP de la pause, du contrôle apparié et le SHA de la pause sont archivés localement sous `data/processed/phase_05b-mosaic-archive/`, hors Git.

| Validation à l’époque 25 | Référence | Mosaic |
| --- | ---: | ---: |
| mAP50–95 | 5,92 % | 3,22 % |
| mAP50 | 10,35 % | 4,99 % |
| Rappel micro à confiance 0,25 et IoU 0,50 | 17,00 % | 12,04 % |
| Vrais positifs / faux positifs / faux négatifs | 161 / 411 / 786 | 114 / 427 / 833 |

L’écart principal est de −2,70 points, IC 95 % [−5,52 ; +0,15] par bootstrap de 81 groupes. Les trois critères échouent. Le recalcul CPU sur les mêmes 1 082 images et l’échantillon antérieur de 602 vues du train confirme la conclusion. Sur l’échantillon train, la mAP50–95 baisse de 90,33 % à 85,13 % avec Mosaic. Le recul des scores train et validation ne démontre aucune amélioration de la généralisation. Les planches montrent notamment des objets mieux localisés avec la mauvaise classe et des petits objets manqués par les deux modèles. Les recadrages et les changements de contexte sont des explications possibles, avec une recette et une graine étudiées. L’IC traversant zéro limite la portée du résultat. [Analyse IEEE](../../report/sections/methods_en.tex)

Les instructions ci-dessous documentent l’exécution historique du pilote.

Le détecteur P1 de référence a atteint 5,864 % de mAP50–95 de validation sur Kaggle à l’époque 25. Son évaluation autonome en CPU FP32 obtenait 90,39 % sur l’échantillon de train et 5,91 % sur la validation. L’hypothèse du pilote est que la variation du contexte autour des objets réduit cet écart. La Fiche 09 demande un détecteur comparable entre conditions, P1/P2, mAP et rappel. Les trois graines restent exigées pour les comparaisons officielles. Ce pilote porte sur une seule graine de développement.

## Réglages et données

`configs/phase_05b_mosaic.json` contient le complément du pilote. `configs/phase_05.json` contient toujours les paramètres officiels de référence. Le pilote reprend le même YOLOv8n COCO, la graine 42, le lot 16, la toile 640 × 640, AdamW, le LR initial 0,001, le warmup de trois époques, le cosinus sur 50 époques et le retournement horizontal à 0,5. Les paramètres d’augmentation couleur restent à zéro.

Dans `TrashCanDataset.build_transforms()`, la branche de train active le Mosaic officiel d’Ultralytics avec une probabilité de 0,5 par appel. Trois vues supplémentaires sont tirées dans le train à l’aide du générateur du worker. Quatre tuiles donnent une toile intermédiaire de 1 280 × 1 280. Un recadrage central la ramène à 640 × 640. Le même déplacement et le même recadrage s’appliquent aux boîtes. Les boxes d’aire nulle disparaissent avec leur classe, tandis que les fragments visibles gardent leur classe et leur intersection avec le cadre. Un tirage sans Mosaic passe par le LetterBox de référence. Le train et la validation reçoivent des transformations séparées. Une éventuelle évaluation future du test suivra le chemin sans augmentation. [Mosaic Ultralytics](https://docs.ultralytics.com/guides/yolo-data-augmentation)

L’aperçu utilise les 5 048 originaux du train et produit une planche de quatre mosaïques et deux exemples de cadrage simple avec annotations. Les 1 082 originaux de validation servent au choix et à la comparaison. Le test est exclu des listes d’images effectivement chargées.

## Dossiers et sauvegardes

Le run neuf s’appelle `pilot-mosaic-original-s42-01`. Son dossier Kaggle est `/kaggle/working/aquavision-mosaic-pilot/runs/pilot-mosaic-original-s42-01`. Les poids initiaux proviennent du fichier COCO contrôlé. Le premier lancement s’arrête volontairement à 25 avec un calendrier construit dès le départ sur 50. Le processus archive l’état complet aux époques 10, 20 et 25. Une poursuite explicitement autorisée reprend le même run et produit les jalons 30, 40 et 50. L’époque 25 demeure disponible dans les sauvegardes ultérieures. Chaque ZIP porte un SHA-256 et contient les états. `checkpoint-aliases.json` indique où trouver le meilleur et le dernier poids.

Le journal complet est `train.log`. Dans le dossier du run, `progression.json` est réécrit atomiquement environ toutes les 15 secondes pendant les batches, au début de la validation et après la sauvegarde d’une époque. Il indique la dernière validation disponible, l’époque, le batch et le temps estimé jusqu’à la pause. `results.csv` conserve tous les points par époque. La première estimation de temps exploitable est disponible après une époque complète. Les blocs et les exports utilisent le stockage de session. Télécharger les ZIP et leurs SHA au fil du calcul ou vérifier leur présence dans une version Kaggle privée avant d’arrêter la session. [Notebooks Kaggle](https://www.kaggle.com/docs/notebooks)

## Comparaison préétablie

`scripts/audit_yolo_mosaic.py compare` vérifie le SHA du ZIP officiel de référence et du ZIP du pilote, recoupe les paramètres communs et charge les deux fichiers `epochs/025/checkpoint.pt`. Les checkpoints exacts sont utilisés même si une autre époque obtient un meilleur score. Les quatre passages utilisent le même évaluateur Ultralytics 8.3.228 et les mêmes réglages FP32, sur le même appareil. Ils couvrent la validation de 1 082 images et l’échantillon historique du train de 602 images issu de 152 groupes. Le SHA de la liste ordonnée d’IDs garantit la reproduction de cet échantillon.

La collecte AP utilise confiance 0,001, NMS 0,70 et au plus 300 détections par image. Les erreurs opérationnelles utilisent confiance 0,25 et IoU 0,50 avec appariement de même classe en priorité. Les boîtes restantes permettent de compter les confusions de catégories. Les panneaux reprennent les six identifiants de référence avec les prédictions effectivement utilisées dans l’audit, à confiance 0,25. L’amorçage statistique tire 2 000 fois avec remise parmi les 81 groupes. À chaque tirage, les deux détecteurs partagent les mêmes groupes et l’AP est recalculée sur leurs détections. Une classe absente d’un tirage est exclue du dénominateur commun. Le rapport compte ces absences pour aider l’interprétation.

Le pilote est prometteur si les trois critères sont satisfaits ensemble.

1. Gain de mAP50–95 d’au moins **2 points de pourcentage**.
2. Borne inférieure de l’IC apparié à 95 % **strictement positive**.
3. Rappel micro **maintenu ou amélioré** au seuil fixe de 0,25 et à IoU 0,50.

Les sorties comportent `decision.json`, les métriques globales, `par-classe.csv`, les matrices de confusion, les écarts train/validation, les différences bootstrap et les six panneaux. Le rapport de décision garde les SHA des deux checkpoints. Un résultat prometteur à 25 ouvre une revue avant poursuite à 50. Si la recette est adoptée, chaque chiffre des comparaisons P1/P2 devra provenir des runs utilisant cette même recette et les mêmes partitions. La graine 42 d’origine reste archivée séparément.

## Publier et lancer

```sh
cd "$HOME/MyProjects/AquaVision-smart"
git add configs/phase_05b_mosaic.json notebooks/historical/05b_yolo_mosaic_pilote_kaggle.ipynb \
  scripts/train_yolo.py scripts/audit_yolo_mosaic.py \
  src/aquavision/detection/checkpoints.py src/aquavision/detection/training.py \
  src/aquavision/detection/mosaic.py src/aquavision/detection/comparison.py \
  tests/test_phase_05.py tests/test_yolo_mosaic.py \
  docs/phases/phase_05b_mosaic.md docs/progress.md docs/protocol.md
git diff --cached --stat
git commit -m "Implémente le pilote correctif YOLO Mosaic"
git push -u origin HEAD
git rev-parse HEAD
```

Importer `notebooks/historical/05b_yolo_mosaic_pilote_kaggle.ipynb` dans un notebook privé avec GPU et Internet. Rattacher `aquavision-trashcan-complet` et le ZIP exact `official-original-s42-01-epoque-050.zip` depuis un input privé. Le script vérifie son SHA `4a3fbb3caa37eea43d60b61c783271ae427b1f17aa3242cbc9a4c40623b4a4de`. Si Kaggle affiche seulement le contenu décompressé, rattacher une entrée qui contient le ZIP comme fichier. Pour l’importer sans altérer le ZIP, on peut l’inclure dans une archive externe avec `zip -0 reference-input.zip official-original-s42-01-epoque-050.zip` depuis son dossier local et faire exposer le ZIP interne dans l’entrée privée.

| Cellule | Action et paramètres |
| --- | --- |
| 1 | Coller le nouveau SHA dans `COMMIT`. Laisser `RUN_ID = "pilot-mosaic-original-s42-01"` et le chemin original prérempli. Laisser `REFERENCE_ZIP = ""` si un seul ZIP du nom attendu apparaît dans Input, sinon indiquer son chemin exact. |
| 2 | Installer Ultralytics épinglé sans réinstaller PyTorch CUDA. |
| 3 | Contrôler le GPU, le poids COCO et le ZIP de référence. |
| 4 | Afficher la planche d’augmentation et contrôler les boîtes. |
| 5 | Garder `ZIP_REPRISE = ""` et `SHA_REPRISE = ""` lors du premier démarrage. |
| 6 | Saisir `AUTORISATION = "LANCER_PILOTE_MOSAIC"`. Le run s’arrête à 25. Télécharger les ZIP et sidecars de sauvegarde. |
| 7 | Garder `PILOTE_25 = ""` et `SHA_PILOTE_25 = ""` si le ZIP de 25 est dans le dossier de la session. Sinon, fournir le chemin du ZIP rattaché et son SHA. Exécuter la comparaison et télécharger son ZIP. |
| 8 | Laisser `AUTORISATION_SUITE = ""` en attendant la revue. Pour une poursuite autorisée, saisir `REPRENDRE_MOSAIC_50`. Si la session a changé, fournir le `decision.json` sauvegardé dans `DECISION_REPRISE`. |

En cas de perte de session, rattacher le dernier ZIP du pilote en privé et reprendre les cellules 1 à 5 avec le même commit et le même nom de run. Renseigner le chemin et le SHA dans la cellule 5. Reprendre avec la cellule 6 jusqu’à 25 ou avec la cellule 8 après accord, selon l’échéance. En session intacte, la dernière époque complète est reprise depuis le dossier local. Après un arrêt forcé, vérifier que le processus est terminé avant toute intervention sur le verrou.

Transmettre le ZIP `pilot-mosaic-original-s42-01-epoque-025.zip` avec son fichier `.zip.sha256`, le ZIP `pilot-mosaic-original-s42-01-comparaison-e025.zip` et le journal en cas d’erreur. Prévoir environ 30 à 40 min GPU pour le premier segment et quelques minutes pour la comparaison, à confirmer sur Kaggle.

### Compréhension

1. Pourquoi les deux checkpoints doivent-ils correspondre exactement à l’époque 25 ?
2. Pourquoi une boîte partiellement recadrée garde-t-elle sa classe et des coordonnées modifiées ?
3. Pourquoi les tirages bootstrap doivent-ils utiliser les mêmes séquences pour les deux détecteurs ?

## Vérifications locales

L’aperçu a été produit sur les vrais originaux du train. Les tests d’augmentation vérifient les deux branches, les classes, les coordonnées des fragments de boîtes, le retrait des boîtes sans surface, les images sans labels et la collation des deux branches dans le même lot. Une exécution CPU sur images artificielles a produit des poids finaux identiques avec et sans reprise dans le même calendrier. Sur 22 images réelles de validation, le code a produit une évaluation et les panneaux. Sur les prédictions de la référence déjà figurées dans l’audit de validation, l’AP reconstruite concorde avec Ultralytics et les 2 000 tirages identiques donnent un IC nul. Ces contrôles ne mesurent pas le gain du pilote. L’entraînement Kaggle reste à exécuter.
