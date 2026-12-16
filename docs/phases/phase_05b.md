# Phase 5B · Trois détecteurs P1 sur les originaux

**Phase 5B clôturée.** Les graines 42, 43 et 44 ont chacune terminé 50 époques sur Kaggle. Les trois meilleurs checkpoints de validation sont prêts pour les futures évaluations P1. La phase 5C peut commencer par le domaine classique. [Mode d’emploi P2](phase_05c.md)

## Bilan final des trois graines P1

Les trois ZIP finaux et leurs empreintes externes sont archivés sous `~/Documents/AquaVision-Data/YOLO/phase_05B/seed{42,43,44}/`. L’audit a restauré les ZIP en dossier temporaire, vérifié les empreintes internes, rapproché les 150 lignes CSV des journaux d’époque et retrouvé les maxima de mAP50–95 de validation. Les résumés Kaggle séparés des graines 43 et 44 concordent avec leurs ZIP.

Les six états `best.pt` et `last.pt` ont été rechargés avec Ultralytics 8.3.228 sur CPU. Les tenseurs, les sorties pour 14 classes et les états de reprise ont été contrôlés. L’inférence des trois `best.pt` au seuil de 0,25 sur les six images de validation fournies retrouve les comptes de prédictions exportés.

| Graine | Meilleure époque | mAP50 | mAP50–95 | Précision | Rappel | Durée sur T4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 25 | 10,343 % | 5,864 % | 17,785 % | 13,367 % | 2 924,154 s |
| 43 | 28 | 6,689 % | 4,312 % | 8,622 % | 10,274 % | 2 897,429 s |
| 44 | 16 | 7,271 % | 4,715 % | 6,140 % | 10,661 % | 2 835,216 s |
| Moyenne ± écart-type | 23,00 ± 6,24 | 8,101 ± 1,963 pts | 4,964 ± 0,805 pt | 10,849 ± 6,134 pts | 11,434 ± 1,685 pts | 2 885,600 ± 45,634 s |

Toutes les métriques d’une ligne correspondent au checkpoint de la meilleure époque selon la mAP50–95 sur les 1 082 images originales de validation. Précision et rappel proviennent du point de fonctionnement choisi par Ultralytics à partir du F1 moyen sur la validation. Les planches utilisent le seuil fixe de confiance 0,25. L’écart-type est l’écart-type d’échantillon sur trois graines. Le temps mesuré cumule l’entraînement et la validation par époque, soit 2 h 24 min 17 s au total pour P1. [Calcul Ultralytics 8.3.228](https://github.com/ultralytics/ultralytics/blob/v8.3.228/ultralytics/utils/metrics.py)

| Graine | SHA-256 du ZIP final | SHA-256 du `best.pt` P1 |
| --- | --- | --- |
| 42 | `4a3fbb3caa37eea43d60b61c783271ae427b1f17aa3242cbc9a4c40623b4a4de` | `ad66995b4adacea6b23ea78cc79fd2074f1ab7938f549a040ccf8b12c5d66ac0` |
| 43 | `82f2fc1aa6fbc7ff951111e7496ecf4686262707d1bc32d040ba07fb9f816494` | `42aa832c1011efe62e97daf7c84326cbd98e7a7e9c4a183718dbbd33afca554f` |
| 44 | `e6d12d1a7bf76e410c8ec99c4a74ce64e0f7a699bb6d77d9fb23aa845c198973` | `a84878e4ca04ea7bea184ccce40971348b6b574555d29e9c15fa1dea0f1e9c6d` |

La provenance concorde avec la recette originale. La graine 42 utilise le commit `11d6813b015576be5fae4d6c7e22a3da92f04b02`. Les graines 43 et 44 utilisent `83e65c87385c2328967df33c06b7013bf6cc3722`, qui référence le commit initial. Les trois journaux attestent des runs neufs et des mêmes poids COCO, réglages, 50 valeurs de calendrier, runtime Ultralytics 8.3.228, Tesla T4 et entrées de développement. Chaque run charge 5 048 images de train et 1 082 de validation, avec 14 classes et des groupes disjoints. Les contenus contrôlés appartiennent au train ou à la validation. Chaque run journalise 15 800 mises à jour tentées et 12 sauts AMP. Les pertes et métriques sont finies.

Les courbes montrent des pertes train en baisse et une perte de classification en validation qui augmente après les meilleures époques. Entre le meilleur checkpoint et l’époque 50, la mAP50–95 descend à 4,114 %, 2,873 % et 3,225 % pour 42, 43 et 44. Ce profil est compatible avec du surapprentissage sur les séquences vues. Les meilleures époques varient de 16 à 28 et la précision varie davantage que le rappel. Les trois graines restent nécessaires pour mesurer l’effet de la restauration.

Sur les six exemples fixes de validation, les trois détecteurs omettent notamment les objets annotés des séquences `vid_000089` et `vid_000030` ainsi que la branche de `vid_000182` au seuil de 0,25. Pour `vid_000025`, les trois placent une boîte près du récipient et le classent `trash_unknown_instance`. Pour `vid_000005`, 43 et 44 localisent le vêtement avec la même confusion de classe, tandis que 42 n’affiche aucune boîte. Sur `vid_000087`, 44 encadre l’épave avec une classe erronée, tandis que 42 et 43 encadrent un autre objet en bas de l’image. Le préfixe historique `train/` des identifiants est distinct du champ `partition` du gel, qui vaut `val` pour ces six images.

La Fiche 09 autorise les poids préentraînés du détecteur et prévoit son entraînement sur les originaux, puis son gel en P1. Les consignes générales demandent trois graines par condition. P1 réutilisera ces mêmes trois poids sur les cinq versions du test, avec un poids fixe par graine. Les métriques applicatives, les IC par séquence et les contrastes P1/P2 sont réservés au plan final après entraînement P2. [Consignes générales et Fiche 09](../protocol.md#exigences-confirmées) · [Plan d’évaluation](phase_05c.md#évaluation-finale-à-préparer-après-entraînement)

L’[audit complémentaire](phase_05b_audit_trashcan.md) vérifie la redondance temporelle et documente Freeze10 avec l’analyse de Mosaic. Ces essais restent distincts des trois entraînements officiels.

## Suite officielle sur Kaggle · graines 43 et 44

Procédure conservée pour la reproductibilité des runs terminés.

Le ZIP final de la graine 42 a été vérifié. Son commit d’entraînement est `11d6813b015576be5fae4d6c7e22a3da92f04b02`, son SHA-256 est `4a3fbb3caa37eea43d60b61c783271ae427b1f17aa3242cbc9a4c40623b4a4de`. Son meilleur checkpoint est l’époque 25. Le nouveau commit apporte le suivi, la séquence de runs et l’entrée P2. `configs/phase_05.json` et les dépendances restent identiques à la graine 42. Le code refuse une recette ou un gel différents. Mosaic reste à zéro et le chemin d’augmentation est LetterBox puis retournement horizontal au train.

Importer [05b_yolo_p1_graines_kaggle.ipynb](../../notebooks/05_detection/05b_yolo_p1_graines_kaggle.ipynb), choisir une Tesla T4 si disponible, activer Internet et laisser le notebook privé. Rattacher `aquavision-trashcan-complet`. Le ZIP officiel graine 42 reste archivé sur le Mac. Le nouveau notebook limite P1 aux graines 43 et 44.

| Cellule | Paramètres et action |
| --- | --- |
| 1 | Coller le nouveau SHA Git dans `COMMIT`. Garder `CONDITION = "original"`, `SERIE = "01"`, `GRAINES = [43, 44]` et `SOURCE = Path("/kaggle/input/datasets/salmaaithaji/aquavision-trashcan-complet")`. On peut mettre `[43]` ou `[44]`. |
| 2 | Charger le commit et les dépendances épinglées. La distribution PyTorch CUDA de Kaggle est conservée. |
| 3 | Vérifier CUDA, la version d’Ultralytics et l’empreinte des poids COCO. |
| 4 | Laisser `REPRISE = {}` au premier démarrage. |
| 5 | Saisir `APPROBATION = "AUTORISER_PHASE_5B"`. La graine suivante démarre après vérification du ZIP et des checkpoints finaux de la précédente. |
| 6 | Vérifier les meilleurs checkpoints et télécharger les sorties finales. |

Le run écrit `/kaggle/working/aquavision-phase05-officielle/runs/official-original-s43-01/progression.json` et le chemin équivalent pour 44. Dans Output, actualiser ce fichier pour lire l’heure du dernier signal, l’époque, le batch, les dernières métriques et `remaining_seconds`. L’estimation devient disponible après la première époque complète. Le fichier `official-original-s43-01.log` dans `aquavision-phase05-officielle/` garde la sortie complète. Les ZIP vérifiés et leurs SHA-256 apparaissent dans `aquavision-phase05-officielle/exports/original/` à 10, 20, 30, 40 et 50. Chaque ZIP final contient le journal des époques, les courbes et les panneaux de validation, le meilleur état et le dernier état. Le contrôle final apparaît dans `controle-original-s43-01.json` et le fichier équivalent pour 44.

Si la session est encore accessible, arrêter le processus si nécessaire et relancer la cellule 5 avec le même commit, la même série et `REPRISE = {}`. Le dossier local fournit l’état de la dernière époque sauvegardée. Un verrou persistant signale un risque de processus concurrent. Vérifier que ce processus est terminé avant de retirer uniquement le verrou vide.

Après perte de session, rattacher le dernier ZIP vérifié comme entrée privée. Puis exécuter les cellules 1 à 4 avec les mêmes valeurs et adapter la cellule 4, par exemple `REPRISE = {43: ("/kaggle/input/.../official-original-s43-01-epoque-020.zip", "<SHA-256 du ZIP>")}`. Exécuter 5 puis 6. Le code relève la provenance et restaure l’état au prochain numéro d’époque. Une reprise demande le même environnement que le run précédent. Si la graine 43 a déjà un ZIP final, le renseigner dans `REPRISE` pour la vérifier et passer à 44, ou lancer seulement `GRAINES = [44]`. Kaggle peut exposer seulement les fichiers décompressés lors de l’import d’un ZIP. Pour une reprise, on peut placer le ZIP vérifié dans une archive externe avant de créer l’entrée privée, afin de rendre le ZIP d’origine accessible comme fichier.

Télécharger les deux `official-original-s43-01-epoque-050.zip` et `official-original-s44-01-epoque-050.zip`, leurs `.zip.sha256`, les rapports `controle-*.json` et les journaux. Sauvegarder les jalons pendant la session. Les deux nouveaux runs représentent environ 1 h 37 en reprenant le temps observé sur la graine 42, avec une marge pour les exports, les chargements et les interruptions.

## Budget révisé à partir de 5A

- **Entraînements avec validation.** En prenant 205,424 s au démarrage, puis 63,413 s pendant 49 époques, un run vaut environ 55 min. Cela donne environ 2 h 46 pour les trois runs 5B et 13 h 48 pour les 15 runs. En appliquant la moyenne brute de 134,418 s par époque, on obtient environ 1 h 52 par run, 5 h 36 pour trois et 28 h pour quinze. Ce sont des scénarios de planification. Les reprises, chargements, délais de session et différences de débit entre JPG et PNG peuvent changer ces durées. Aucun coût en MAD n’est engagé. Contrôler le quota Kaggle disponible. [Documentation Kaggle](https://www.kaggle.com/docs/notebooks)
- **Évaluations finales.** Les 27 passages portent sur 29 214 images au total. Faute de mesure GPU isolée de validation en 5A, utiliser provisoirement 15 à 65 s par passage, soit environ 7 à 29 min de calcul. Le haut de cette hypothèse correspond à l’ordre de grandeur d’une époque chaude entière, incluant le train. Prévoir 30 à 90 min pour l’évaluation avec chargements, vérifications et exports. Le pipeline 5B mesure chaque validation séparément pour recalibrer ce budget. L’agrégation du bootstrap se fera sur CPU à partir des prédictions. Ces calculs utilisent les effectifs et les mesures de validation, sans évaluer les images de test.
- **Sauvegardes.** Le plus gros checkpoint observé pèse 48,87 Mo. Garder deux états complets pour 15 runs représente environ 1,47 Go, ou 2,20 Go avec un troisième état distinct par run. Les trois exports finaux de 5B pèseront au plus environ 0,30 Go au format actuel. Si les cinq ZIP d’étape de chacun des 15 runs sont tous conservés, compter jusqu’à environ 7,4 Go d’archives de reprise. Prévoir environ 1 Go supplémentaire pour les exports des prédictions et rapports, selon le format et le volume de détections. Garder le Mac comme stockage durable et prévoir 6 à 8 Go de travail pour les étapes multi-conditions, une condition à la fois.

## Recette et garde-fous

| Élément | Choix fixé |
| --- | --- |
| Dossiers distincts | `official-original-s42-01`, `official-original-s43-01`, `official-original-s44-01` |
| Entrées | 5 048 originaux de train, 1 082 originaux de validation, 14 classes et labels figés |
| Initialisation | Même SHA du YOLOv8n COCO épinglé, avec adaptation aux 14 classes. Nouvel optimiseur pour chaque graine |
| Durée | 50 époques, validation à chaque époque et arrêt anticipé désactivé |
| Paramètres | Ultralytics 8.3.228, CUDA avec AMP, lot 16, toile 640 × 640, retournement horizontal 0,5, AdamW, LR initial 0,001, warmup 3 époques et décroissance cosinus |
| Sélection | Maximum de mAP50–95 sur validation originale, première époque en cas d’égalité |
| Reprise | Même commit, poids COCO, configuration, gel, graine, lot et environnement. Dernier checkpoint complet |
| Réserve | Les poids de 5A et d’une autre graine sont exclus de toute initialisation |

Le CLI `official-original` demande la valeur `AUTORISER_PHASE_5B`. Le lancement recommandé fait tourner **une seule instance du trainer pendant 50 époques**. Chaque époque écrit le checkpoint complet et son journal. Aux époques 10, 20, 30 et 40, le trainer s’arrête brièvement au point de sauvegarde, produit le ZIP et son fichier SHA-256, puis continue dans le même processus. L’export de l’époque 50 inclut en plus les visuels finaux. Le calendrier de LR reste calculé sur 50 époques, y compris si une échéance intermédiaire est choisie. Le ZIP en cours de création est publié après vérification de ses membres.

Le run conserve les poids distincts du meilleur, du dernier et du jalon de dix époques le plus récent. Les journaux des 50 époques et les ZIP de jalon sont conservés. Les alias `best.pt` et `last.pt` sont disponibles dans `weights/`. Le ZIP conserve les états une seule fois, le fichier `checkpoint-aliases.json` indique ceux qui font office de meilleur et de dernier, et la restauration recrée les alias. En cas de perte de session, reprendre depuis le dernier ZIP sauvegardé sur le Mac ou dans une version Kaggle privée vérifiée. Un dossier terminé ou verrouillé est protégé.

Les courbes montrent les pertes de localisation, de classification et DFL au train et en validation, la mAP50, la mAP50–95, la précision et le rappel. Les journaux affichent la progression par batch et le temps restant estimé à chaque époque terminée. `results.csv` rapporte le compteur AdamW, le nombre d’essais d’optimisation via le compteur EMA, l’écart de pas quand les compteurs AdamW concordent, et l’échelle AMP. Le contrôle journalise ces écarts par époque et interrompt proprement si une perte devient non finie.

La sélection visuelle est fixée avant apprentissage depuis les annotations de validation. Elle couvre six groupes distincts et, sur le gel actuel, dix classes annotées. À la fin, `best.pt` produit les six panneaux annotations/prédictions en CPU FP32 au seuil fixe de 0,25. Le manifest `validation-examples.json` identifie ces vues. Les panneaux illustrent les détections de validation, tandis que le meilleur poids est déterminé par la mAP50–95 sur toute la validation.

## Notebook et déroulement de la graine 42

Ouvrir `notebooks/historical/05b_yolo_p1_original_kaggle.ipynb` en privé sur Kaggle, activer GPU et Internet et rattacher les originaux. Publier d’abord les changements de 5B pour disposer du SHA Git complet.

```sh
cd "$HOME/MyProjects/AquaVision-smart"
git add scripts/train_yolo.py src/aquavision/detection/checkpoints.py \
  src/aquavision/detection/training.py src/aquavision/detection/dataset.py \
  src/aquavision/detection/reporting.py tests/test_phase_05.py \
  notebooks/historical/05b_yolo_p1_original_kaggle.ipynb docs/phases/phase_05.md \
  docs/phases/phase_05b.md docs/progress.md docs/protocol.md report/sections/methods_en.tex
git diff --cached --stat
git commit -m "Prépare le run P1 graine 42 avec exports automatiques"
git push -u origin HEAD
git rev-parse HEAD
```

1. Dans la cellule 1 renseigner le SHA Git complet, `GRAINE = 42`, `SERIE = "01"` et `SOURCE = Path("/kaggle/input/datasets/salmaaithaji/aquavision-trashcan-complet")`. Exécuter les cellules 1, 2 et 3 pour charger le code, vérifier CUDA et contrôler les originaux.
2. Lors du premier démarrage, exécuter la cellule 4 avec `ZIP_REPRISE = ""` et `SHA_REPRISE = ""`. Les renseigner uniquement pour récupérer un ZIP après perte de session.
3. En cellule 5, saisir `APPROBATION = "AUTORISER_PHASE_5B"` et conserver `JUSQUA_EPOQUE = 50`. Exécuter la cellule une fois. Les cinq ZIP apparaissent dans `/kaggle/working/aquavision-phase05b/exports/`, avec leur fichier `.zip.sha256`. Télécharger des jalons pendant le calcul ou les conserver dans une version Kaggle privée dont les sorties ont été vérifiées.
4. Après l’époque 50, exécuter la cellule 6. Télécharger `official-original-s42-01-epoque-050.zip` et son `.zip.sha256`. Le ZIP contient `summary.json`, `results.csv`, les journaux par époque, les empreintes, les checkpoints, les courbes et les six panneaux. Transmettre ce ZIP final et son SHA. En cas d’anomalie ou d’arrêt, joindre le dernier ZIP disponible, sa somme SHA et la sortie Kaggle pertinente.
5. Si la session reste accessible après un arrêt, vérifier que le processus est terminé et réexécuter la cellule 5 avec les mêmes paramètres. Si un verrou reste après une coupure forcée, vérifier l’arrêt avant de retirer uniquement le répertoire de verrou vide. Si la session est perdue, rattacher le dernier ZIP vérifié comme entrée privée, réexécuter les cellules 1 à 3 avec la même graine et le même commit, puis indiquer dans la cellule 4 le chemin Kaggle du ZIP et son SHA. Exécuter 4 puis 5. Le trainer repart à l’époque suivant celle du ZIP. Une interruption après l’époque 26 avec le dernier ZIP externe à 20 reprendra à l’époque 21.
6. Arrêter après la vérification de la graine 42. La suite des graines et l’évaluation du test seront traitées séparément.

Le parcours continu, l’export pendant le run, les courbes et panneaux de validation ainsi que la restauration d’un jalon ont été vérifiés sur images artificielles CPU. Le parcours continu et le parcours repris ont produit des poids finaux identiques dans cet essai CPU. L’identité bit à bit sur GPU reste à établir. La sélection d’exemples a été vérifiée sur les originaux de validation. Le run officiel Kaggle et ses mesures restent à exécuter par l’utilisateur.

### Vérifier sa compréhension

1. Pourquoi le calendrier de LR reste-t-il construit sur 50 époques quand le premier ZIP sort à l’époque 10 ?
2. Quels états faut-il restaurer en plus des poids du réseau pour reprendre le même run ?
3. Pourquoi le meilleur checkpoint peut-il provenir d’une époque antérieure à la dernière ?
