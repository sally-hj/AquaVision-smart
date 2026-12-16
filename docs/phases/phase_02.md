# Phase 2 — CycleGAN, essai court et reprise

## Objectif et parcours

Le domaine A est constitué de brutes et B de références de scènes disjointes. Une brute A passe dans G_AB et devient une image synthétique qui devrait ressembler au domaine B. D_B compare le réalisme local des images synthétiques et des vraies B. G_BA tente de retrouver la brute à partir de cette sortie. Le trajet inverse B → A synthétique → B reconstruit fonctionne de la même façon, avec D_A. La référence UIEB de la brute correspond à une image améliorée préexistante. La sortie G_AB est une prédiction du réseau et peut introduire des artefacts.

Pendant l'entraînement, les deux images tirées sont non appariées et les poids changent. En validation, les paires réservées permettent de comparer une sortie et une référence sans mise à jour des poids. En inférence de restauration, on utilise G_AB. Le test est réservé à l'évaluation finale.

## Fichiers

| Fichier | Utilité |
| --- | --- |
| `src/aquavision/data/cyclegan.py` | Vérifie le SHA-256 du manifeste UIEB contre le marqueur et l'empreinte approuvée, puis contrôle les groupes, effectifs et empreintes des images train/validation. Ignore les chemins d'images de test. |
| `src/aquavision/models/cyclegan.py` | Construit les deux générateurs et les deux discriminateurs avec initialisation aléatoire. |
| `src/aquavision/losses/cyclegan.py` | Calcule les pertes et active les termes de V1/V2/V3. |
| `src/aquavision/training/cyclegan.py` | Optimise les quatre réseaux, contrôle pertes et gradients, valide et enregistre les checkpoints. |
| `configs/phase_02.json`, `requirements/phase_02.txt` | Paramètres communs et empreinte du gel approuvé. Pillow fixé à 12.0.0, comme en phase 1. PyTorch CUDA fourni par Colab. |
| `scripts/train_cyclegan.py`, `notebooks/historical/02_cyclegan.ipynb` | Commandes de contrôle, essai, reprise et entraînement CUDA. Le notebook affiche le commit et appelle le script du dépôt. |
| `tests/test_phase_02.py` | Contrôles sur CPU avec exemples artificiels. |

## Entrées et architecture

Les 320 images A et les 320 images B sont mélangées séparément avec des permutations déterministes par époque. Chaque fichier est décodé en RGB, redimensionné par interpolation bicubique à 128 × 128, converti en tenseur et normalisé par `x / 127,5 - 1`. Un lot a la forme `[N, 3, 128, 128]`. L'affichage applique l'opération inverse, avec arrondi et bornage en 8 bits. Le redimensionnement direct peut modifier le rapport hauteur/largeur. La validation applique la même géométrie à la brute et à la référence. Aucun filtre préalable ni augmentation aléatoire. Drive est lu directement et reçoit les sorties.

Chaque générateur réduit 128 → 64 → 32, puis applique six blocs résiduels à 32 × 32 avec 128 canaux. Deux remontées par plus proche voisin suivies de convolutions ramènent à 128 × 128, avec une sortie RGB bornée par tanh. Chaque discriminateur PatchGAN émet une carte 14 × 14, avec un champ réceptif de 70 px. La configuration contient 1 965 059 paramètres par générateur et 694 241 par discriminateur. La largeur réduite à 32 canaux, l'absence de tampon d'anciennes images synthétiques et le taux fixe sont des choix de cette implémentation inspirée de l'article CycleGAN. Toutes les variantes partagent ces choix. Aucun code externe n'a été copié et aucun poids externe n'est chargé. [Article et architecture CycleGAN](https://junyanz.github.io/CycleGAN/)

## Pertes et variantes

Les consignes indiquent A, puis B avec les contours, puis C avec une faible régularisation colorimétrique. Le protocole validé interprète cette progression comme cumulative. Les coefficients ci-dessous sont des choix expérimentaux communs, pas des valeurs imposées par la fiche.

| Terme | Formule et rôle | Coefficient |
| --- | --- | ---: |
| Adversarial | G minimise la moyenne de (D(fake) − 1)² pour chaque direction. Chaque D minimise la demi-somme de (D(real) − 1)² et D(fake)². Encourage le réalisme du domaine cible. | 1 |
| Cycle | Moyenne absolue de G_BA(G_AB(A)) − A, plus celle du cycle inverse partant de B. Préserve le contenu nécessaire à la reconstruction. | 10 |
| Identité | L1 entre G_AB(B) et B, plus L1 entre G_BA(A) et A. Limite les changements sur une image déjà dans le domaine cible. | 5 |
| Contours | Moyenne des différences absolues entre gradients de luminance horizontaux et verticaux de l'entrée et de sa traduction. Somme des deux directions. Préserve le placement des contours avec une contrainte aussi sur leur contraste. | 1 |
| Couleur | L1 entre les moyennes RGB centrées par leur moyenne commune de la sortie et celles du lot cible non apparié, dans les deux directions. Encourage une chrominance globale plausible, sans alignement spatial. Avec un lot de taille 1, le signal dépend du tirage B ou A du pas. | 0,1 |

V1 utilise les trois premiers termes, V2 ajoute les contours et V3 ajoute la couleur. Chaque variante repart de zéro. Le comparateur gray world + CLAHE est une condition distincte.

## Validation, sauvegarde et reprise

Sélectionner le `best.pt` au **PSNR moyen maximal sur validation**, calculé en espace RGB mis à l'échelle [0,1]. En cas d'égalité, garder le premier. Examiner les planches pour comprendre les artefacts, le PSNR n'évalue pas toutes les qualités visuelles. Sur un run complet, les 100 paires sont lues à chaque fin d'époque. L'essai court utilise quatre paires fixes pour le contrôle du pipeline.

Le dossier Drive distingue mode, variante et identifiant. Le script refuse de recréer un dossier existant et contrôle l'identité du checkpoint à la reprise. `latest.pt` contient les quatre réseaux, les deux Adam, les états aléatoires Python/PyTorch/CUDA, l'historique, la configuration et le compteur qui permet de reconstruire le lot suivant. Il n'y a pas de scheduler. Les écritures passent par un fichier temporaire avant publication. Reprendre le même commit et le même gel. Une autre attribution de GPU est consignée dans l'historique des sessions. La reproductibilité bit à bit n'est vérifiée que pour le court scénario CPU artificiel. Après une interruption brutale, si le verrou `.running` subsiste, vérifier que la session est effectivement arrêtée avant de retirer ce verrou dans ce run.

## Exécuter et transmettre

Sur le Mac, vérifier puis publier ces fichiers sur ta branche.

```sh
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
git diff --check
git add README.md configs/phase_02.json requirements/phase_02.txt docs/progress.md docs/phases/phase_02.md report/references.bib notebooks/historical/02_cyclegan.ipynb scripts/train_cyclegan.py src/aquavision/{data,models,losses,training}/cyclegan.py tests/test_phase_02.py
git commit -m "Implémenter CycleGAN et préparer les essais de reprise"
git push -u origin HEAD
git rev-parse HEAD
```

Dans Colab, ouvrir le notebook depuis le dépôt, coller le SHA et choisir un GPU gratuit. Exécuter les sections 1 à 8. La section 2 précède les imports. Après un conflit Pillow, redémarrer le runtime et relancer 1 à 3 avant de continuer. Après la section 8, transmettre les `summary.json` et `history.json` des trois variantes, et les planches privées si utile. Garder les images et checkpoints dans Drive. La section 9 reste désactivée jusqu'à autorisation.

Le budget complet de 30 époques à lot 1 est une **hypothèse de configuration**, soit 9 600 mises à jour par variante, à revoir après mesure. L'estimation utilise la durée moyenne des pas après le premier et inclut la lecture des lots. Avec six mesures et caches variables, elle reste approximative. Elle exclut les passes de validation, l'audit préalable des données, les écritures de checkpoints et les interruptions Colab. À budget constant, comparer les variantes sur le même protocole.

## Vérifications exécutées

Sur Mac CPU, les huit tests du dépôt passent. Les tests de phase 2 vérifient les formes, les pertes finies et les gradients des pertes additionnelles. Une mise à jour V3 artificielle passe aussi avec la largeur et les six blocs de la configuration. La commande d’entraînement refuse un environnement sans CUDA. Un scénario de trois mises à jour V3 compare les quatre réseaux et les deux optimiseurs entre une exécution continue et une reprise après le premier pas. Les états sont égaux bit à bit dans ce scénario. L'empreinte du manifeste réel est vérifiée contre le marqueur local. Le chargement des pixels du gel réel, les essais CUDA, la reprise Drive et la mesure du coût restent à effectuer dans Colab. Aucun entraînement complet et aucun test final n'ont été lancés.

## Trois questions de compréhension

1. Pourquoi G_BA reconstruit-il A après le premier passage dans G_AB ?
2. Pourquoi prendre A et B dans des groupes disjoints si nous avons des références appariées ?
3. Quel score décide du meilleur checkpoint et quel ensemble permet de le calculer ?

## Résultats techniques des essais Colab

Les six fichiers JSON du run `essai-01` au commit `e0ec535ad175ff09d976ae6966ef2b4d8b85918d` ont été vérifiés. Les trois variantes utilisent le même manifeste UIEB figé, la graine 42 et une Tesla T4. Chacune a enregistré les pas 1 à 6 et deux sessions démarrant aux pas 0 et 2. Toutes les pertes enregistrées sont finies. Les contours apparaissent sur V2 et V3, la couleur sur V3. Les fichiers attestent une reprise fonctionnelle. Les états des poids GPU n’ont pas été comparés bit à bit.

| Variante | Temps moyen par pas hors premier pas | Projection pour 9 600 pas | Pic mémoire allouée par PyTorch sur la reprise |
| --- | ---: | ---: | ---: |
| V1 | 0,312 s | 50,0 min | 373,9 Mio |
| V2 | 0,317 s | 50,7 min | 374,3 Mio |
| V3 | 0,313 s | 50,0 min | 374,3 Mio |

Total projeté : environ 2 h 31 pour les trois variantes, hors audit initial, validation, sauvegardes et interruptions. Le premier pas de reprise est plus lent que les trois suivants dans chaque run. En extrapolant seulement les pas 4 à 6, on obtient environ 31 min par variante. Cet écart illustre la sensibilité de l’estimation au démarrage et à la reprise. Il ne fournit pas un intervalle de confiance. Le PSNR a été calculé sur quatre paires de validation après deux et six mises à jour pour vérifier le pipeline. Il ne permet pas de classer les variantes. Les entraînements complets restent en attente d’accord.

## Lancement autorisé des runs complets

Le budget confirmé est de 9 600 pas pour chaque variante, avec `batch_size = 1` et 320 pas par époque, soit exactement 30 époques. Chaque pas lit une image A et une image B, puis met à jour les générateurs et les discriminateurs. Le mode complet utilise les 100 paires de validation à chaque fin d'époque. Le test reste réservé à l'évaluation finale.

Publier ce notebook et `scripts/verify_cyclegan_run.py` avec le journal et le guide mis à jour. En Colab, renseigner le nouveau SHA du commit dans la section 1 et exécuter **1 à 5**, puis **9** pour V1. Laisser `REPRENDRE_LONG = False` et garder `RUN_ID = "protocole-01"` pour un dossier neuf. Mettre `AUTORISER_LONG = True` au lancement. Le script crée `full-V1-protocole-01`. Les essais courts 6 à 8 sont déjà validés. En cas d'interruption, reprendre avec `REPRENDRE_LONG = True`, même SHA et identifiant, si `latest.pt` existe et si le pas 9 600 n'a pas été atteint.

Le script sauvegarde `latest.pt` tous les 160 pas, à chaque fin d'époque ou après 30 minutes si ce seuil arrive plus tôt. Il met à jour `best.pt` quand le PSNR moyen de validation augmente. La cellule **10** recharge les états des quatre réseaux et des deux Adam sur CPU, rapproche les checkpoints des 9 600 lignes de pertes et des 30 résultats de validation, puis affiche les planches du dernier et du meilleur pas. Transmettre la sortie de cette cellule, `summary.json`, `history.json` et, si utile, les deux planches en privé. Vérifier V1 avant de lancer V2, puis vérifier V2 avant V3. Changer seulement la variante et utiliser un dossier complet distinct.

Si une anomalie exige de modifier le budget, les données, l’architecture ou un autre réglage commun, documenter l'écart avant la comparaison. Relancer les variantes déjà réalisées sous le nouveau protocole commun si elles doivent entrer dans la même ablation. Le contrôle des sauvegardes a réussi sur un run artificiel CPU et a rejeté un checkpoint corrompu. Les runs complets restent à exécuter sur Colab.

Si la cellule 9 s'arrête, relever le message du script affiché avant le code de sortie. Vérifier l'état de `full-V1-protocole-01` avant toute relance. Un dossier absent permet de refaire un premier lancement. Un checkpoint `latest.pt` présent appelle une reprise du même run avec son SHA initial si le budget n'est pas atteint et qu'aucun processus ne tourne. Si le dossier existe sans checkpoint, conserver le dossier et rechercher la cause avant de démarrer un nouvel identifiant.

### V1 complet

Les journaux du run `full-V1-protocole-01` confirment 9 600 mises à jour, 30 validations sur 100 paires et uniquement les pertes de V1. Le meilleur checkpoint est au pas 9 280 (époque 29, 18,4093 dB), contre 17,6466 dB à la dernière époque. Le temps journalisé sur Tesla T4 est de 29 min 30 s jusqu’au dernier point enregistré. La dernière ligne de la cellule 10 est rapportée par l’utilisateur. Cette ligne suit le rechargement et la vérification des checkpoints dans le notebook. Les poids eux-mêmes restent dans Drive.

### V2 complet

Le run `full-V2-protocole-01` confirme 9 600 pas et 30 validations sur 100 paires. Les journaux montrent le terme de contours à chaque pas et l’absence du terme de couleur. Le meilleur PSNR de validation est 18,2209 dB au pas 5 760 (époque 18), contre 17,6306 dB au dernier pas. Le temps journalisé sur Tesla T4 est de 29 min 44 s. La sortie de la cellule 10 indique que la vérification a atteint sa dernière instruction. Ces scores de validation servent à choisir les checkpoints.

### V3 complet et bilan

Le run `full-V3-protocole-01` a démarré au pas 0 au même commit, avec la même configuration commune et le même manifeste UIEB que V1 et V2. Les journaux couvrent 9 600 pas et 30 validations sur 100 paires. Les pertes sont finies et les termes de contours et de couleur sont présents à chaque pas. Le meilleur PSNR moyen de validation est de 18,4446 dB au pas 7 680 (époque 24), contre 17,9904 dB au dernier pas. Le temps journalisé sur Tesla T4 est de 31 min 30 s. La dernière ligne de la cellule 10 a été rapportée après le contrôle des checkpoints sur Colab.

Les checkpoints retenus pour l’évaluation ultérieure sont les `best.pt` de V1 (pas 9 280), V2 (pas 5 760) et V3 (pas 7 680). Les scores de validation servent à sélectionner ces checkpoints. L’évaluation finale sur le test et le volet YOLO restent à faire après autorisation.

## Série complémentaire à 100 époques

L’encadrante demande au minimum 50 époques et recommande 100, d’après la précision transmise par l’utilisateur. La fiche locale ne donnait pas ce budget. Les runs `full-{V1,V2,V3}-protocole-01` et l’évaluation UIEB de phase 3 sont des résultats préliminaires conservés. Le test a déjà été consulté. Une future mesure sur ce test sera signalée comme réévaluation. Le pilote nearest/bilinear attend.

Le profil `configs/phase_02_100_epochs.json` fixe 100 époques, 32 000 pas, lot 1, graine 42 et mêmes architecture, pertes et partitions. Les précédents runs utilisaient Adam à 2e-4 fixe. Pour la nouvelle série, conserver 2e-4 pendant les 50 premières époques, puis décroître linéairement jusqu’à zéro après l’époque 100. Le premier lot de l’époque 51 est encore à 2e-4, celui de l’époque 100 à 4e-6. La comparaison avec les runs préliminaires associe budget différent et scheduler différent. La validation utilise les 100 paires à chaque époque. Le PSNR moyen porte sur les tenseurs flottants ramenés en [0,1]. Le SSIM gaussien RGB (sigma 1,5, covariance population) porte sur ces mêmes tenseurs, indépendamment de l’export PNG. Les planches réemploient les quatre premiers identifiants de validation, dans l’ordre du manifeste. Le meilleur checkpoint est sélectionné uniquement par PSNR. En cas d’égalité, le plus ancien est conservé.

### Commandes de publication et Colab

```sh
git diff --check
git add configs/phase_02_100_epochs.json requirements/phase_02_100_epochs.txt \
  notebooks/historical/02_cyclegan.ipynb scripts/train_cyclegan.py scripts/verify_cyclegan_run.py \
  src/aquavision/training/cyclegan.py tests/test_phase_02.py \
  docs/protocol.md docs/progress.md docs/phases/phase_02.md
git commit -m "Préparer CycleGAN 100 époques et ses checkpoints"
git push -u origin HEAD
git rev-parse HEAD
```

Dans un runtime Colab GPU gratuit, exécuter 1 à 5 avec le SHA publié. Les cellules 6 à 8 concernent les anciens essais courts. Dans la cellule 9, choisir `AUTORISER_LONG = True`, `REPRENDRE_LONG = False`, `VARIANTE = "V1"` et `RUN_ID = "budget100-01"`. Vérifier que le budget affiché est 32 000 et que le nouveau dossier est `full-V1-budget100-01`. Le script refuse l’écrasement d’un dossier, contrôle l’espace Drive (minimum 1 Gio libre avant lancement et avant sauvegarde) et conserve les journaux. En cas d’erreur calculable, il s’arrête et écrit `diagnostics.jsonl` si Drive est disponible.

À la reprise, réutiliser mêmes SHA, profil, identifiant et variante avec `REPRENDRE_LONG = True`. Si `.running` subsiste, vérifier dans Colab que l’ancien runtime et son processus sont arrêtés avant de retirer uniquement ce dossier vide. Les poids, Adam, schedulers, états aléatoires et position du prochain lot sont restaurés. En cas de coupure entre écritures Drive, le script utilise le checkpoint cohérent le plus avancé parmi latest, best et les jalons. À la fin, la cellule 10 recharge `latest.pt`, `best.pt`, `epoch-050.pt` (16 000 pas) et `epoch-100.pt` (32 000 pas). Transmettre sa sortie, `summary.json` et `history.json` avant de lancer V2 et V3. Si une interruption survient juste après le dernier checkpoint et avant le résumé, reprendre pour finaliser les métadonnées.

Les durées précédentes sur T4 donnent par extrapolation environ 1 h 38 à 1 h 45 par run, avant l’éventuel surcoût du SSIM et des interruptions. Prévoir environ cinq heures cumulées dans des conditions similaires. Cent époques donnent davantage d’occasions de stabiliser l’apprentissage et de sélectionner un checkpoint. Le gain en fidélité visuelle, la disparition des artefacts et le gain de détection restent à démontrer.

## Pilote diagnostique V2 · poids de la perte de contours

Ce diagnostic est motivé par les défauts observés après la première consultation du test. Il utilise uniquement les partitions figées de train et validation. Les configurations officielles et les résultats existants sont conservés. Le pilote de cinq époques ne satisfait pas le budget des expériences finales. Une décision sur le protocole des runs complets demandera une validation explicite.

La perte de contours compare chaque entrée à sa traduction dans les deux directions, brute A et G_AB(A), référence B et G_BA(B). Elle calcule une luminance pondérée RGB (0,299 R + 0,587 G + 0,114 B) sur les tenseurs normalisés puis prend la moyenne des écarts absolus des différences horizontales et verticales. Les deux directions sont additionnées. La perte des générateurs ajoute ce terme à adversarial + 10 × cycle + 5 × identité, avec un poids de 1 en V2 actuelle. Le pilote compare 1 à 2. Aucune perte de couleur n’est active en V2.

La cellule 5 mesure trois lots du premier ordre d’entraînement sur les poids initiaux, sans optimiser. Elle rapporte chaque terme brut, pondéré et ses normes L2 de gradient sur les mêmes deux générateurs, avec une mesure séparée par direction. Doubler le coefficient double la contribution du gradient de contours à poids fixés. Cela ne double pas nécessairement la norme du gradient total, car les contributions sont des vecteurs qui peuvent s’opposer. Les quatre réseaux sont initialisés avec la graine 42 et leurs empreintes doivent coïncider au lancement de A et B. Les deux runs réutilisent la même permutation A/B, la même architecture et interpolation, le lot de 1 et le taux fixe 2e-4 pour les 1 600 pas. Les sauvegardes reprenables et les diagnostics restent ceux de phase 2.

### Exécution Colab

- `configs/pilot_v2_edges.json` fixe les deux poids, le budget, le tirage visuel et les seuils. `scripts/pilot_v2_edges.py` sauvegarde le plan, mesure les gradients, appelle le script d’entraînement et compare les deux `latest.pt` au même pas 1 600. Le script d’entraînement vérifie l’empreinte initiale fournie avant de lancer un run du pilote.
- Publier le commit du pilote avec `git push -u origin HEAD`. Dans `notebooks/historical/02_diagnostic_v2_contours.ipynb`, coller son SHA dans `COMMIT`, choisir un GPU Colab gratuit et exécuter 1 à 5. `FROZEN` pointe vers le gel UIEB et `PILOT` vers `Drive/AquaVision-smart/runs/diagnostic_v2_edges/pilot-01`.
- Activer `LANCER_A = True` en cellule 6 et `LANCER_B = True` en cellule 7 pour lancer explicitement chaque réglage. Cela crée `full-V2-edges1-seed42` et `full-V2-edges2-seed42` sous `PILOT`. En cas de coupure, garder le SHA, le dossier et le réglage, relancer 1 à 5, puis activer `REPRENDRE_A` ou `REPRENDRE_B` selon le cas. Si un verrou subsiste, vérifier que l’ancien runtime est arrêté avant de retirer le seul verrou vide. Aucun verrou n’est retiré automatiquement.
- La cellule 8 compare sur les 100 paires de validation les PNG RGB 128 × 128 de la brute, A et B à la référence commune. Elle exporte PSNR, SSIM, différences B−A et scores par image. Douze identifiants, tirés à la graine 42 avant entraînement, composent les planches. X/Y sont répartis en six positions de chaque sorte et mélangés à la graine 43.
- Remplir `grille_aveugle.csv` avant d’ouvrir les scores ou la clé. Pour détails et couleurs, noter X, Y ou égal selon la fidélité à la référence. Pour halos et bruit, noter X, Y, deux ou aucun selon la présence visible. Ajouter une note libre et la préférence globale. Après décodage, le critère visuel proposé demande que B préserve mieux les détails sur plus d’exemples que A, sans hausse du nombre de cas avec halos, bruit ou couleurs anormales. Envisager une étude longue si ce critère et les seuils numériques sont satisfaits : ΔSSIM moyen ≥ 0,02 et ΔPSNR moyen ≥ −0,25 dB. Ces seuils exploratoires ne démontrent pas une supériorité statistique.
- Transmettre `plan.json`, `probe_gradients.csv`, les deux journaux et résumés d’entraînement, `comparaison/{scores_par_image,grille_aveugle,cle_A_B_a_ouvrir_apres_revue}.csv`, le résumé et la provenance. Garder les planches dans Drive privé.

Un pilote de cinq époques avec une graine donne un signal de développement local. Les effets tardifs et la variabilité entre tirages ne sont pas estimés. Aucune ouverture du test ou modification des runs complets n’est prévue ici.

### Exécuter le même pilote sur Kaggle GPU

Utiliser le notebook privé `notebooks/02_cyclegan/02_diagnostic_v2_contours_kaggle.ipynb`. Le notebook Colab reste disponible. L’export contient les deux fichiers du gel inchangés et 840 images : 320 brutes A, 320 références B et 200 fichiers des 100 paires de validation. Le manifeste complet conserve ses lignes de test, tandis que l’archive ne contient aucune image de ce test, aucun fichier TrashCan et aucun checkpoint. Le chargeur contrôle les octets des images utilisées contre le manifeste original.

#### Export dans Colab CPU

Dans une session CPU, remplacer le SHA puis exécuter cette cellule. Le dossier figé reste en lecture seule pour le script.

```python
from pathlib import Path
import subprocess
import sys
from google.colab import drive, files

COMMIT = "COLLER_LE_SHA_PUBLIE"
drive.mount("/content/drive")
root = Path("/content/drive/MyDrive/AquaVision-smart")
frozen = root / "data/prepared/phase_01/fige-4e198c6dfda3f7ec53fd65b9ff3f48045a1c0a19e55eab8b9d7ea31be273dca4"
repo = Path("/content") / f"AquaVision-smart-{COMMIT}"
if not repo.exists():
    subprocess.run(["git", "clone", "--no-checkout",
                    "https://github.com/sally-hj/AquaVision-smart.git", str(repo)], check=True)
subprocess.run(["git", "-C", str(repo), "checkout", "--detach", COMMIT], check=True)
archive = Path("/content/uieb-pilote-prive.zip")
subprocess.run([sys.executable, str(repo / "scripts/export_uieb_pilot.py"),
                "--frozen", str(frozen), "--output", str(archive)], check=True)
files.download(str(archive))
```

Dans Kaggle, ouvrir **Datasets → New Dataset**, envoyer le ZIP et choisir **Private**. Importer le notebook comme notebook privé, puis **Add Input** et sélectionner la version de ce dataset privé. Vérifier que le sous-dossier `fige-…` et les chemins d’images ont été conservés. Si nécessaire, téléverser le dossier extrait en conservant cette arborescence. UIEB reste soumis à ses restrictions de redistribution. Garder les entrées et sorties privées. Depuis les paramètres du notebook, activer un GPU et activer Internet pour le clonage et l’installation si nécessaire. [Datasets Kaggle](https://www.kaggle.com/docs/datasets) · [Notebooks Kaggle](https://www.kaggle.com/docs/notebooks)

#### Cellules et sauvegardes

1. Cellule 1 : renseigner `COMMIT` et le chemin réel de `FROZEN` dans `/kaggle/input`. Garder `SAUVEGARDE = None` pour un nouveau pilote. Le dossier de sortie est `/kaggle/working/runs/diagnostic_v2_edges/pilot-01`.
2. Cellules 2 et 3 : installer les dépendances du pilote et vérifier le GPU et les imports. Le script d’installation ne réinstalle pas PyTorch. Les versions attendues de Pillow et scikit-image sont 12.0.0 et 0.26.0. En cas de modules déjà importés à une autre version, redémarrer avant de reprendre les cellules 1 à 3.
3. Cellules 4 et 5 : vérifier les empreintes, les images et les effectifs, puis préparer le plan et la mesure des gradients. Cellule 6 pour A, cellule 7 pour B. Activer explicitement `LANCER_A` ou `LANCER_B`. Lorsque les deux runs sont au pas 1 600, exécuter la cellule 8, puis noter les planches avant de lire la clé.
4. Cellule 9 : exporter un ZIP privé après l’arrêt d’un run, par exemple après A puis à la fin sous un nom distinct. Télécharger depuis les fichiers Kaggle et importer le ZIP dans Drive privé. Il contient le plan, les configurations, les checkpoints, les journaux, les diagnostics et, lorsqu’ils existent, la comparaison, les planches et la grille. Sauvegarder aussi la grille remplie à part si elle est éditée localement.
5. Dans Kaggle, pour conserver les sorties d’une session interactive choisir **Save Version → Quick Save** avec l’option de sauvegarde des fichiers de sortie si elle est proposée, puis vérifier leur présence dans l’onglet **Output** de la version. **Save & Run All** lance une nouvelle session et réexécute les cellules. Il ne capture pas le dossier de travail interactif. Récupérer l’archive avant de quitter la session si les sorties sauvegardées sont absentes. `/kaggle/working` ne constitue pas une sauvegarde durable. [Versions Kaggle](https://www.kaggle.com/docs/notebooks) · [Options de sauvegarde](https://www.kaggle.com/product-feedback/161328)
6. Pour la reprise, joindre les sorties sauvegardées ou un dataset privé contenant le ZIP extrait. Cellule 1 : utiliser le commit du `plan.json` et renseigner `SAUVEGARDE` avec le dossier `pilot-01` sous `/kaggle/input`. Relancer 1 à 5. La cellule 4 vérifie les configurations, le manifeste, les identités des checkpoints, leur pas et l’empreinte initiale avant de copier vers un emplacement neuf. En cellule 6 ou 7, activer le drapeau de reprise du réglage interrompu. Un réglage déjà au pas 1 600 passe directement à la comparaison une fois l’autre terminé. Si une sauvegarde contient un verrou, la cellule s’arrête. Vérifier la fin du processus source avant de préparer une nouvelle copie de la sauvegarde sans ce verrou.

Les règles scientifiques du pilote ne changent pas. La validation réelle sur Kaggle, les temps GPU et la persistance de la version restent à vérifier dans ton compte.

## Nouvelle série · V1 de référence officielle

Le nouveau run teste un ensemble de différences entre implémentations. Les anciens modèles et leurs scores restent archivés. Le pilote V2 a été préparé et son résultat détaillé n’a pas été reçu. Le test UIEB a déjà été consulté dans une expérience précédente. Cette série travaille sur train et validation, avec les mêmes partitions.

| Composant | V1 AquaVision | V1 de référence |
| --- | --- | --- |
| Générateurs | Largeur 32, six blocs à 32 × 32, remontée nearest suivie de convolution | ResNet officiel six blocs, largeur 64, convolutions transposées |
| Discriminateurs | PatchGAN, largeur 32 | PatchGAN `basic` (70 × 70), largeur 64 |
| Normalisation | InstanceNorm, sans dropout | InstanceNorm sans affine ni statistiques suivies, sans dropout |
| Pertes | LSGAN, cycles 10 et identité 5 par direction | LSGAN, `lambda_A=lambda_B=10` et `lambda_identity=0.5`, donnant 5 par direction |
| Images synthétiques pour D | Sorties courantes détachées | Deux mémoires de 50 images, tirage avec remplacement possible des entrées, détachement dans le calcul D |
| Optimisation | Gradients des deux objectifs calculés puis pas des deux Adam | `optimize_parameters()` officiel avance G puis D, à partir des sorties de départ et des mémoires pour D |
| Données | RGB, bicubique 128 × 128, [−1,1], permutations indépendantes A/B, sans augmentation | Même chargeur AquaVision pour garder géométrie et ordre comparables. Le chargeur standard upstream tire B avec remise et permet des transformations aléatoires. |

Ces écarts sont des choix d’implémentation. Aucun nouveau bug expliquant le flou n’a été démontré. Si les résultats changent, l’expérience ne permet pas d’isoler un effet de la largeur, de l’interpolation ou de la mémoire. Les validations doivent examiner les couleurs, les détails, le flou, les halos et les taches. Une hausse du PSNR seule ne montre pas que les artefacts ont disparu. [Code officiel épinglé](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/tree/2a7afba2895d52556dd5dfe07e8555ef657ced6f)

### Profil, validation et reprise

`configs/cyclegan_reference_v1.json` fixe l’amont exact et le profil. Deux générateurs et deux discriminateurs partent d’une initialisation normale d’écart-type 0,02, graine 42, RGB en entrée et sortie. Lot 1, 320 mises à jour par époque et 32 000 au total. Adam à 2e-4, β₁ = 0,5 et β₂ = 0,999. Le scheduler **officiel** utilise `n_epochs=50`, `n_epochs_decay=50`, `epoch_count=1`, avec mise à jour après chaque époque. Après 50 époques terminées, l’époque 51 utilise 2e-4 × 50/51. L’époque 100 utilise 2e-4 / 51, puis le taux passe à zéro. Ce calendrier est légèrement différent de celui du run AquaVision à 100 époques.

`src/aquavision/training/reference_cyclegan.py` adapte le modèle officiel au chargeur et au suivi AquaVision. Les usines de réseaux, l’initialisation et le scheduler viennent du dépôt officiel, ainsi que la boucle d’optimisation de chaque pas. L’adaptateur choisit explicitement le périphérique et rattache Adam aux paramètres déplacés avant la première mise à jour. Il ajoute des contrôles de pertes et de gradients. La sauvegarde standard upstream enregistre les poids par réseau. Le checkpoint AquaVision ajoute les deux Adam, leurs schedulers, les deux mémoires d’images, l’époque, le pas, l’historique et les états aléatoires Python, Torch et CUDA. Les permutations des lots sont déterministes. Un changement de matériel ou de noyaux CUDA peut changer la suite numérique.

`scripts/train_reference_v1.py` contrôle la provenance, entraîne, recharge les quatre checkpoints et permet la comparaison. `src/aquavision/training/cyclegan.py` fournit la validation et le suivi communs, avec un nom configurable pour le meilleur checkpoint. Chaque époque mesure PSNR et SSIM sur les 100 paires et produit une planche sur les quatre exemples de validation prédéfinis. `best_psnr.pt` maximise le PSNR moyen et garde le premier en cas d’égalité. Le SSIM correspondant figure dans l’historique et le contrôle final. Les jalons 50 et 100 contiennent 16 000 et 32 000 mises à jour. `latest.pt` est sauvegardé tous les 160 pas ou à une fin d’époque, avec un seuil temporel additionnel de 30 minutes.

La comparaison finale de validation traite les mêmes 100 paires à 128 px avec PSNR/SSIM sur les pixels RGB 8 bits. Elle affiche brute, classique gray world + CLAHE, V1 officielle et référence. Ajouter l’ancienne V1 via `ANCIEN_BEST` si disponible. Avec le checkpoint de 100 époques, la comparaison est plus proche en budget. L’ancienne V1 facultative doit être le `best.pt` retenu sur validation. Les métriques flottantes du journal peuvent légèrement différer de celles des pixels de la comparaison.

### Kaggle et fichiers à transmettre

1. Publier le code. Importer `notebooks/02_cyclegan/02_cyclegan_reference_v1_kaggle.ipynb` comme notebook privé et attacher le dataset UIEB privé déjà utilisé pour le pilote. En cellule 1, renseigner le commit AquaVision publié et le chemin de `FROZEN` sous `/kaggle/input`. Laisser `ANCIEN_BEST` et `SAUVEGARDE` vides pour démarrer.
2. Activer GPU et Internet. Relancer 1 à 3. Le notebook récupère les deux commits, garde le PyTorch CUDA Kaggle et contrôle l’environnement et les empreintes. La cellule 4 ne copie un ancien run que si `SAUVEGARDE` est fourni et compatible. La cellule 5, avec `LANCER_ESSAI=True`, vérifie deux pas dans un dossier indépendant. Consulter son `summary.json` et ses pertes. Cet essai ne fournit pas un résultat de restauration.
3. Cellule 6 : mettre `LANCER_LONG=True`, `REPRENDRE=False` pour un nouveau dossier. Après coupure, conserver nom, SHA et données. Si une sauvegarde durable est attachée, renseigner `SAUVEGARDE`, exécuter 1 à 4 et utiliser `REPRENDRE=True` en 6. Si un verrou reste présent, vérifier l’arrêt du processus avant de traiter le verrou. Aucun retrait automatique. Si le run est déjà complet, passer à 7.
4. Cellule 7 : vérifier les quatre checkpoints et comparer sur validation. Cellule 8 : produire deux ZIP uniques portant le pas, un léger et un complet avec les poids. Télécharger les ZIP depuis les sorties Kaggle et conserver le complet en privé dans Drive. La procédure de sauvegarde de version Kaggle décrite plus haut s’applique. Le stockage de session seul peut disparaître.
5. Transmettre le ZIP léger ou `run_identity.json`, `summary.json`, `history.json`, `verified.json`, les planches et les fichiers de comparaison. Conserver le ZIP complet pour la reprise.

Tests locaux contre le clone officiel : pas d’optimisation CPU artificiel, formes et pertes finies, calendrier, sauvegarde et reprise comprenant les mémoires, avec égalité des réseaux et mémoires dans le scénario CPU testé. Le run réel et le GPU Kaggle restent à vérifier. Aucun V2/V3, traitement TrashCan ou entraînement YOLO lancé.

Le profil officiel compte environ 7,84 M de paramètres par générateur et 2,76 M par discriminateur, contre 1,97 M et 0,69 M pour la V1 AquaVision. Un pas CPU artificiel a été vérifié aussi avec la largeur de production. Commande utilisée pour les 15 tests, dont deux contre l’amont :

```sh
AQUAVISION_UPSTREAM=/tmp/aquavision-cyclegan-upstream PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
```

### Résultat Kaggle · uieb-100-01

Le ZIP léger reçu s’ouvre et ses 107 fichiers passent le contrôle CRC. Le résumé et les journaux identifient le commit AquaVision `e05d5e11bf6d9455844d43c26d78f162a92da228` et le manifeste UIEB `8a94520ae731081ae9442f6cd0f7542296d04b3a17465cecf2a972981731e58b`. L’historique contient 32 000 pas consécutifs, des valeurs finies et une mesure PSNR/SSIM à chacune des 100 époques. Le run a démarré au pas 0 sur Tesla T4 et le résumé indique environ 2 h 25 jusqu’à la dernière mise à jour.

Le meilleur PSNR du journal est de 19,5467 dB à l’époque 37 (11 840 pas, SSIM 0,6928). À l’époque 50, les scores sont de 19,3362 dB et 0,6697. À l’époque 100, ils sont de 18,3198 dB et 0,5506. Le taux consigné commence à décroître à l’époque 51. La cellule 7 rapporte le rechargement de `latest.pt`, `best_psnr.pt`, `epoch-050.pt` et `epoch-100.pt`. L’empreinte du meilleur checkpoint est cohérente entre `verified.json` et le résumé de comparaison. La vérification indépendante des poids requiert le ZIP complet privé.

Les deux CSV de validation ont été joints par identifiant. Les 100 identifiants sont les mêmes et les scores de la brute coïncident à la précision numérique. Les colonnes « hausses » indiquent le nombre d’images qui dépassent la brute sur chaque métrique. Il n’y a aucune égalité pour ces méthodes.

| Méthode | PSNR moyen (dB) | SSIM moyen | Hausses PSNR / 100 | Hausses SSIM / 100 |
| --- | ---: | ---: | ---: | ---: |
| Brute | 17,9512 | 0,7879 | — | — |
| Gray world + CLAHE | 17,0223 | 0,8312 | 41 | 64 |
| V1 AquaVision, meilleur checkpoint sur 30 époques | 18,4088 | 0,6335 | 60 | 11 |
| V1 AquaVision, meilleur checkpoint sur 100 époques | 19,1602 | 0,6657 | 67 | 15 |
| V1 officielle, meilleur checkpoint sur 100 époques | 19,5462 | 0,6926 | 69 | 26 |

Les 12 couples PSNR/SSIM recalculés à partir des quatre exemples de la planche RGB à 128 × 128 correspondent au CSV. Les brutes et références de ces quatre exemples ont les mêmes pixels dans les deux archives. Sur `101_img_`, la V1 officielle atténue la dominante verte et présente une trame dans l’eau et un assombrissement en bas à droite. Sur `106_img_`, la diagonale ressort davantage que dans la V1 AquaVision et les détails fins restent moins définis que dans la brute. Sur `11064` et `11398`, la trame dans l’eau et les zones sombres persistent. Le classique préserve davantage les textures sur ces exemples et accentue parfois les tons chauds ou roses. La trame apparaît à la résolution de la planche. Son origine précise reste indéterminée.

Avec une seule graine et plusieurs écarts d’implémentation, le gain moyen de 0,386 dB et de 0,0269 en SSIM sur la V1 AquaVision de même budget ne permet pas d’isoler une cause. La V1 officielle conserve un écart de −0,0953 en SSIM moyen par rapport à la brute. Cette comparaison reste limitée à la validation. Le score de phase 3 et ses artefacts restent archivés.

### V2 officielle avec contrainte de contours

La Fiche 09 demande une variante avec constance des contours. Le coefficient **1** et la formule sont les choix déjà consignés dans AquaVision. La V2 charge le même profil que la V1 officielle dans `configs/cyclegan_reference_v1.json` et lit le coefficient dans `configs/phase_02.json`. Même commit amont, six blocs résiduels, largeur 64, convolutions transposées, graine 42, initialisation normale, entrées RGB bicubiques à 128 px et données figées. Même Adam à 0,0002 avec β₁ = 0,5 et β₂ = 0,999, même scheduler officiel sur 50 puis 50 époques. Le lot de 1 donne 320 pas par époque et 32 000 au total. Le gel et le chargeur imposent les deux domaines train disjoints et les 100 paires de validation.

Dans `src/aquavision/training/reference_cyclegan.py`, la V2 reprend les calculs amont adversariaux, de cycle et d’identité, puis ajoute `edge_loss(A, G_AB(A)) + edge_loss(B, G_BA(B))` avant la rétropropagation commune. La fonction `edge_loss` calcule la moyenne des écarts L1 entre différences horizontales et verticales de luminance. Les deux entrées utilisent des RGB normalisés dans [−1, 1]. Par exemple, si une transition claire vers sombre est franche dans A et lissée dans G_AB(A), le terme pénalise l’écart de pente. Les sorties générées gardent leur graphe de calcul. Chaque terme de contour agit sur le générateur du même sens. La boucle amont conserve l’ordre des mises à jour et les mémoires des discriminateurs.

`scripts/train_reference_v1.py --variant V2` entraîne depuis zéro dans un dossier distinct. Avant les mises à jour, il mesure sur le premier lot d’entraînement les deux termes pondérés et les normes L2 de leurs gradients, ainsi que les normes de l’objectif V1 sur chacun des deux générateurs. `contours_audit.json` rapporte ces valeurs et leur ratio. Un gradient de contours nul ou non fini arrête le départ. L’historique conserve `edges_AB` et `edges_BA` à chaque pas. Les 100 paires de validation et les planches fixes servent au suivi de fin d’époque. `best_psnr.pt` reste sélectionné par PSNR, avec SSIM complémentaire. `latest.pt` est sauvegardé tous les 160 pas ou lors des autres jalons du profil. Les jalons 50 et 100 et la reprise complète sont vérifiés par le même script.

Le test CPU à largeur réduite a vérifié l’égalité des poids initiaux, l’égalité des pertes communes au premier pas, la modification des deux générateurs et la reproduction exacte d’une mise à jour après rechargement d’un checkpoint V2. Sur un lot de tenseurs artificiels à largeur 64, la perte commune vaut 24,43 et les termes ajoutés valent 0,533 et 0,585. Sur cet exemple, les normes des gradients de contours valent environ 2,0 % et 3,0 % de celles de l’objectif de base dans les deux sens. Le contrôle sur des images UIEB sera produit par le notebook. Les 17 tests locaux passent, sans mesure de qualité UIEB pour la V2.

La comparaison utilise les deux meilleurs générateurs A→B en mode évaluation, avec la même entrée et la même référence pour chaque identifiant. La V1 doit correspondre à l’empreinte du run officiel archivé. `src/aquavision/evaluation/reference_comparison.py` produit `scores.csv`, `paired_deltas.csv` et un résumé des moyennes et proportions de hausses, baisses et égalités. Les écarts sont V2 − V1, V1 − brute et V2 − brute sur le PSNR et le SSIM. La planche `validation.png` reprend les quatre identifiants habituels. `extremes-psnr_db.png` et `extremes-ssim.png` montrent les deux écarts V2 − V1 les plus faibles puis les deux plus forts, avec identifiant comme départage. Utiliser `revue_visuelle.csv` pour noter contours, textures, trames, halos et zones sombres.

#### Exécuter sur Kaggle

1. Publier les modifications dans GitHub via le panneau Contrôle de code source de VS Code et copier le SHA complet du nouveau commit. Importer le [notebook de V2](../../notebooks/02_cyclegan/02_cyclegan_reference_v2_kaggle.ipynb) dans un notebook Kaggle privé, activer GPU et Internet, et attacher le même export UIEB privé. Privilégier la Tesla T4 si elle est disponible pour rapprocher l’environnement de celui de V1.
2. Cellule 1, renseigner `COMMIT` et `FROZEN` avec le chemin réel sous `/kaggle/input`. Garder `RUN = WORK / "runs/reference_v2/uieb-100-v2-01"` pour ce nouveau run et `SAUVEGARDE = None` au départ. Exécuter les cellules 1 à 4.
3. Cellule 5, régler `LANCER_ESSAI = True` une fois. Vérifier les deux pas et les deux normes de contours. Cellule 6, régler `LANCER_LONG = True` et `REPRENDRE = False`. Si la session s’interrompt, conserver le même commit et le même nom de run. Après rattachement éventuel du dossier provenant du ZIP complet V2 via `SAUVEGARDE`, refaire 1 à 4 et relancer 6 avec `REPRENDRE = True`. Examiner tout verrou présent avant de reprendre.
4. Après 32 000 pas, renseigner `V1_BEST` en cellule 1 avec le `best_psnr.pt` de la V1 officielle, extrait de son ZIP complet et accessible en privé. Exécuter 7 pour contrôler les quatre checkpoints et produire la comparaison. Exécuter 8 pour créer les deux ZIP. Télécharger le complet pour archivage privé dans Drive. Transmettre le léger et, si elle est remplie, la grille de revue. Le ZIP complet sert aussi à sauvegarder un run interrompu dont le dossier est encore accessible.

Le changement expérimental porte sur les contours. Les effets sur le flou et les trames restent à mesurer. La V1 officielle, ses sorties et le test préliminaire restent archivés. Aucun entraînement Kaggle n’a été lancé ici.

### Bilan Kaggle de la V2 officielle

Le ZIP léger de `uieb-100-v2-01` passe le contrôle CRC sur 113 fichiers. Le commit AquaVision est `32f419d4fd103575c3650a58675fe8e3844fcd6e`. Les configurations archivées de V1 et V2 diffèrent par `edge_weight = 1`. Les deux sessions V2 déclarent le même modèle de GPU, Tesla T4, et les mêmes versions logicielles. Le résumé rapporte environ 2 h 30 jusqu’à la dernière mise à jour cumulée.

Le diagnostic enregistre un `KeyboardInterrupt` pendant la rétropropagation, avec 25 693 pas terminés en mémoire. La reprise repart de 25 600, fin de l’époque 80, et rejoue les 93 pas terminés depuis la sauvegarde. Le journal consolidé va de 1 à 32 000 sans trou ni doublon, avec des pertes finies, 100 validations et la même suite de taux que V1. La transition 25 600 → 25 601 correspond au passage de 8,2353 × 10⁻⁵ à 7,8431 × 10⁻⁵. Les dernières pertes de la tentative interrompue diffèrent légèrement des valeurs rejouées. La continuité de l’état journalisé est vérifiée, et les deux tentatives ne sont pas identiques bit à bit. L’audit réel du premier lot confirme des normes de gradient contours égales à 1,78 % et 2,43 % de celles de l’objectif V1 dans les deux sens.

Le journal V2 donne son meilleur PSNR et son meilleur SSIM à l’époque 26, pas 8 320, avec 19,8022 dB et 0,7263 en flottant. Les scores aux époques 50 et 100 sont respectivement 19,3267 dB et 0,6868, puis 18,5264 dB et 0,5793. La cellule 7 consigne le rechargement des quatre checkpoints V2, avec les mêmes empreintes que `verified.json`. L’empreinte du meilleur checkpoint V2 concorde aussi avec celle du rapport de comparaison. Les quatre empreintes V1 ont été recalculées à partir du ZIP complet et concordent. Le ZIP léger V2 ne contient pas les fichiers `.pt` requis pour reproduire ce contrôle localement.

Les moyennes et les écarts appariés ont été recalculés depuis les 100 identifiants du CSV. Les scores par image de la brute et de V1 concordent avec l’export V1. Les 36 couples PSNR/SSIM recalculés sur les extraits RGB 128 × 128 des trois planches correspondent au CSV.

| Condition | PSNR (dB) | SSIM |
| --- | ---: | ---: |
| Brute | 17,9512 | 0,7879 |
| V1 officielle, époque 37 | 19,5462 | 0,6926 |
| V2 officielle, époque 26 | 19,8016 | 0,7261 |

V2 gagne 0,2553 dB et 0,0335 de SSIM sur V1. Le PSNR monte sur 59 images et baisse sur 41. Le SSIM monte sur 87 et baisse sur 13. Face à la brute, les deux modèles gagnent en PSNR sur 69 images. Le SSIM dépasse celui de la brute sur 26 images en V1 et 28 en V2. Une seule graine et les mêmes données ayant servi à la sélection des checkpoints, ces chiffres décrivent la validation.

Sur `106_img_`, la diagonale et le câble se distinguent mieux, avec des textures fines encore adoucies. Sur `473_img_` et `440_img_`, les silhouettes sont plus cohérentes et une partie de la texture artificielle recule. Sur `101_img_`, la trame de l’eau et l’assombrissement en bas persistent. Sur `11398`, la zone sombre autour de l’animal persiste et le SSIM baisse légèrement. Sur `314_img_`, le bord de l’épave ressort mais le SSIM recule et les ombres se creusent. Sur `912_img_`, V2 gagne en SSIM mais perd environ 2,01 dB. Le poisson reste trop sombre par rapport à la référence. La réduction de certains artefacts est locale. Ces planches montrent des changements de contours, mais le SSIM est une mesure structurelle générale et aucune mesure de contours indépendante n’a été calculée.

### Préparer V3 sur la même base officielle

V3 conserve la perte de contours à 1 et ajoute uniquement la régularisation colorimétrique existante à **0,1**. La Fiche 09 demande une régularisation faible. Cette formule et ce coefficient sont ceux de `configs/phase_02.json`. `color_loss` calcule les moyennes RGB sur chaque image puis soustrait leur moyenne commune. Elle compare ces trois valeurs globales de G_AB(A) à B et de G_BA(B) à A. Les images viennent des domaines de train non appariés. Les pixels et les références UIEB appariées ne sont pas alignés pour cette perte. Le but est d’étudier l’effet d’un léger rappel vers les couleurs globales du domaine cible.

Le profil officiel reste commun, avec la graine 42, la largeur 64, la géométrie bicubique de 128 px, le lot de 1, Adam et le calendrier déjà utilisés en V1 et V2. Le dossier neuf `uieb-100-v3-01` reçoit 100 époques et 32 000 pas à partir de l’initialisation normale. `couleur_audit.json` mesure la norme du gradient colorimétrique pondéré dans les deux générateurs face à celle de l’objectif V2. Les checkpoints, la règle de sélection par PSNR et les exemples fixes restent communs. La comparaison conserve les mêmes 100 paires pour la brute, V1, V2 et V3, avec écarts appariés et planches extrêmes V3 − V2. Les meilleurs poids de V1 et V2 sont vérifiés par SHA-256 et chargés uniquement à la comparaison.

Les 18 tests locaux passent sur CPU contre le commit officiel épinglé. Le cas V3 contrôle l’égalité des poids initiaux et des termes communs avec V2, les deux gradients de couleur et le rechargement de l’état sur données artificielles. Le chargeur de comparaison a aussi rechargé strictement le générateur A→B du vrai `best_psnr.pt` de V1 sur CPU. Les poids V2 restent nécessaires pour reproduire ce dernier contrôle sur V2.

Utiliser le [notebook Kaggle de V3](../../notebooks/02_cyclegan/02_cyclegan_reference_v3_kaggle.ipynb) après publication du commit. En cellule 1, renseigner le nouveau `COMMIT` et le même `FROZEN` privé. Garder `RUN = WORK / "runs/reference_v3/uieb-100-v3-01"` et `SAUVEGARDE = None` pour un run neuf. Les cellules 1 à 4 préparent l’environnement. L’essai de la cellule 5 utilise `LANCER_ESSAI = True` et journalise les deux audits. La cellule 6 lance un nouveau run avec `LANCER_LONG = True` et `REPRENDRE = False`, ou reprend le même run avec `REPRENDRE = True` et le même commit. La cellule 7 demande `V1_BEST` et `V2_BEST` pour comparer. La cellule 8 crée les ZIP léger et complet. Cette préparation n’a lancé aucun calcul GPU ni réouvert le test UIEB.

### Bilan V3 et clôture de la série officielle

Les 113 fichiers du ZIP léger V3 passent le contrôle CRC. Le run `uieb-100-v3-01`, commit `3a808db9127f7a5e46ab88acfb2dcb2a0d84e68d`, est parti du pas 0 et a repris au pas 15 840, à mi-parcours de l’époque 50. Les deux sessions déclarent une Tesla T4 et les mêmes versions. La durée cumulée jusqu’à la dernière mise à jour est d’environ 2 h 29. Le journal final contient exactement 32 000 pas numérotés, des pertes et métriques finies et 100 validations. Le taux est encore à 0,0002 après la reprise et suit la même suite que V1 et V2. La première baisse porte sur le pas 16 001, au début de l’époque 51. La comparaison des configurations confirme que seul le coefficient de couleur 0,1 s’ajoute entre V2 et V3.

Le total de la perte générateur est cohérent avec les composantes consignées à chaque pas, y compris les deux termes couleur pondérés. Sur le premier lot, leurs normes de gradient pondérées atteignent environ 0,46 % et 0,51 % de celles de l’objectif V2 dans les deux sens. Cela confirme que la régularisation agit dans le calcul des gradients. La qualité des couleurs se juge sur les sorties.

Le maximum de PSNR V3 est au pas 8 000, époque 25. Les scores de validation en flottant sont alors de 19,7258 dB et 0,7269 de SSIM. Ils descendent à 19,5065 dB et 0,6971 à l’époque 50, puis à 18,6861 dB et 0,5957 à l’époque 100. La cellule 7 confirme le rechargement de `latest.pt`, `best_psnr.pt`, `epoch-050.pt` et `epoch-100.pt`. Ses quatre empreintes concordent avec `verified.json`. Le rapport de comparaison réutilise les meilleurs points V1, V2 et V3 attendus et leurs empreintes. Le ZIP léger V3 ne contient pas les poids pour recalculer les SHA-256 sur le Mac. Les quatre fichiers V2 retrouvés localement ont été rechargés sur CPU. Leurs empreintes, pas, états d’optimiseurs, schedulers, mémoires et historiques concordent.

| Condition | PSNR moyen (dB) | SSIM moyen | Hausses PSNR face à la brute / 100 | Hausses SSIM face à la brute / 100 |
| --- | ---: | ---: | ---: | ---: |
| Brute | 17,9512 | 0,7879 | — | — |
| Gray world + CLAHE | 17,0223 | 0,8312 | 41 | 64 |
| V1 officielle, époque 37 | 19,5462 | 0,6926 | 69 | 26 |
| V2 officielle, époque 26 | 19,8016 | 0,7261 | 69 | 28 |
| V3 officielle, époque 25 | 19,7252 | 0,7266 | 69 | 32 |

Les cinq conditions portent sur les mêmes 100 identifiants RGB 8 bits à 128 × 128. Le classique provient de l’export V1 dont la géométrie et le SSIM coïncident avec l’export V3. Les moyennes et les écarts ont été recalculés depuis les CSV. Les métriques des 48 comparaisons affichées dans les trois planches V3 correspondent aux pixels des PNG. Entre V2 et V3, le PSNR baisse en moyenne de 0,0764 dB, avec 49 hausses et 51 baisses. Le SSIM augmente de 0,00051, avec 45 hausses et 55 baisses. V2 et V3 préservent mieux la structure que V1 selon le SSIM sur 87 et 90 images respectivement. La brute et le classique restent devant les trois variantes en SSIM moyen.

Sur `314_img_`, V3 rapproche la teinte de l’épave du jaune de la référence et retrouve une partie du relief perdu en V2. Sur `381_img_`, la dominante rouge s’atténue et plusieurs formes du récif ressortent. Sur `330_img_`, les halos et la texture ajoutée autour du petit objet clair brouillent davantage ses bords qu’en V2. Sur `473_img_`, le sujet devient plus pâle et son halo reste marqué. Sur `101_img_` et `11398`, la trame et les zones sombres restent visibles dans les vignettes à 128 px. Le classique conserve davantage les textures fines sur les exemples fixes, tout en accentuant parfois les teintes chaudes ou roses. Cette revue est qualitative. Le SSIM mesure la structure locale, et les CSV ne contiennent pas de métrique dédiée à la fidélité des couleurs. Sur cette validation et cette graine, V3 apporte des corrections locales de teinte sans amélioration globale démontrée par rapport à V2.

**Phase 2 clôturée pour la série officielle le 12 décembre 2026.** Les trois runs de 100 époques, leurs journaux et leurs sélections sont documentés. Conserver les ZIP complets en privé pour le prochain contrôle des poids. La [proposition de réévaluation](phase_03.md#proposition-de-réévaluation-de-la-série-officielle) attend l’accord de l’utilisateur.
