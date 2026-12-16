# Phase 1 — Préparation et vérification des données

## Objectif et état

Une partition est une liste fixe d'images pour apprendre, choisir les réglages ou évaluer. Une fuite se produit par exemple quand deux vues presque identiques d'une même vidéo se retrouvent dans le train et le test. La Fiche 09 impose aussi de tirer les deux domaines d'entraînement UIEB de sous-ensembles disjoints. TrashCan sert au détecteur. Cette phase produit les listes et les données préparées. Elle laisse l'entraînement, la restauration et le chargement à 128 px aux phases correspondantes.

Le code et le notebook sont prêts à essayer sur Colab CPU. Les trois archives dans ton Drive n'ont pas été lues depuis le Mac. Les effectifs réels, le format exact trouvé à l'extraction, les règles de regroupement finales et le gel sont à vérifier sur Colab.

## Fichiers et fonctions

| Fichier | Rôle |
| --- | --- |
| `src/aquavision/data/archives.py` | `inventory()` mesure et calcule les SHA-256. `unpack()` vérifie l'espace, copie, vérifie la copie et extrait dans un dossier jetable. |
| `src/aquavision/data/images.py` | `describe_image()` décode l'image, relève dimensions, mode et empreinte. `visual_candidates()` repère des images UIEB proches. |
| `src/aquavision/data/grouping.py` | `group_rows()` fusionne les identifiants reliés par leur scène, un doublon exact ou un lien visuel retenu. `assign_groups()` répartit des groupes entiers avec une graine fixe. `verify_groups()` contrôle la disjonction. |
| `src/aquavision/data/uieb.py` | `audit_uieb()` joint les cartes brute/référence par nom de base sans extension, signale les ambiguïtés et construit les propositions A/B. `export_uieb()` copie les fichiers et indique le chemin utilisable dans chaque domaine. |
| `src/aquavision/data/trashcan.py` | `audit_trashcan()` lit le README, trouve les annotations COCO et contrôle images, catégories et boîtes. `propose_partitions()` conserve les partitions compatibles et propose les partitions manquantes. `yolo_box()` normalise les coordonnées. `export_trashcan()` écrit les labels et copie les images. |
| `src/aquavision/data/preparation.py` | `prepare()` orchestre audit, figures et aperçu. `save_frozen()` exporte, puis `verify_exports()` vérifie les chemins, empreintes et labels avant d'écrire `FROZEN.json`. |
| `scripts/prepare_data.py` | Entrée en ligne de commande. Vérifie le SHA du checkout et importe le code depuis `src/`. |
| `configs/phase_01.json` et `requirements/phase_01.txt` | Graine et décisions révisables, versions des dépendances de préparation. Le notebook installe aussi `unrar`. |
| `notebooks/01_data/01_preparation_donnees.ipynb` | Récupère le dépôt, monte Drive, appelle le script et affiche l'audit, les catégories et les planches. |
| `tests/test_phase_01.py` | Exercices automatisés sur images et JSON artificiels. |
| `docs/data_card.md`, `docs/progress.md`, `docs/deliverables.md`, `README.md` | Sources et limites pour le rapport, état réel du projet, emplacement des livrables et déclaration de provenance. |

## UIEB, de la paire au domaine

Supposons que `042.png` dans les brutes et `042.jpg` dans les références partagent l'identifiant `042`. Le script décode les deux et signale une différence de dimensions éventuelle. Si trois paires appartiennent à la même scène, elles restent ensemble. Si cette scène va en train et au domaine A, seule sa brute alimente A. Si une autre scène va en B, seule sa référence alimente B. Les deux domaines alimenteront le même CycleGAN. Les paires de validation et de test conservent leurs deux images.

Les poids 640/100/150 visent des ensembles de développement assez grands et un test proche de l'exemple de la fiche. Les effectifs peuvent varier pour garder chaque groupe entier. Le train est ensuite partagé à parts visées égales entre A et B. Tout groupe déclaré dans `scene_groups` associe un identifiant de paire au nom de sa scène. La graine configurée est 42, avec 43 pour les domaines.

Pour repérer les quasi-doublons, dHash réduit une brute en une grille de gris 9×8 et compare les pixels voisins. La distance est le nombre de bits différents sur 64. La configuration signale jusqu'à 6 bits pour revue visuelle. Les rapprochements dHash seuls ne déclenchent aucune fusion. Vérifier les voisins et compléter `scene_groups` avant gel. Des images peu texturées peuvent se ressembler artificiellement et des changements de point de vue peuvent masquer le lien. Le test de mémorisation en espace de caractéristiques exigé pour les sorties restaurées appartient à une phase ultérieure.

## TrashCan, de la boîte COCO au label YOLO

Dans une image de 100×80 px, une boîte COCO `[10, 20, 20, 40]` commence en (10, 20). Son centre est (20, 40), donc le label serait `0 0.2 0.5 0.2 0.5` si la classe est associée à 0. Une planche redessine les boîtes avec leurs noms. La configuration approuvée autorise seulement un dépassement strictement inférieur à un pixel avec une intersection positive. `drop_invalid_boxes` reste désactivé. Le journal conserve les coordonnées COCO avant et après correction, ainsi que les coordonnées YOLO vérifiées. La planche affiche en cyan les boîtes corrigées et en jaune les autres.

Le notebook propose la taxonomie Instance et un ID distinct par catégorie dont le nom commence par `trash`, dans l'ordre alphabétique. Vérifier la table proposée et renseigner éventuellement `trashcan.classes` avec la liste exacte dans l'ordre voulu. Les catégories non retenues restent visibles dans l'inventaire. Les images sans objet retenu restent dans le jeu avec un label vide.

La séquence vient de `video_id`, `sequence_id` ou du préfixe `vid_…`. Le rapport compte les séquences inconnues et les conflits. `sequence_overrides` permet de déclarer les identifiants vérifiés à partir des chemins relatifs à la variante. Si le test officiel manque, prélever des groupes dans le train officiel (cible 15 % par partition manquante). Si des groupes traversent les partitions officielles, le réglage initial bloque le gel. Après examen, `holdout_priority` préserve le test en priorité, puis la validation, en déplaçant les autres vues de chaque groupe vers la partition retenue. Vérifier les effectifs, les classes rares et les déplacements avant d'approuver ce choix. L'absence de métadonnées ne permet pas de certifier que toutes les séquences sont séparées.

Les exports conservent les pixels et les dimensions des originaux. Pour l'évaluation future, les versions originale et restaurée devront suivre des transformations géométriques équivalentes. Tout changement de taille ou cadrage doit conserver l'alignement des annotations.

## Publication et exécution Colab

Depuis la racine du dépôt sur le Mac, inspecte les changements avant d'ajouter les fichiers. Les modifications de phase 0 encore présentes doivent aussi être incluses si elles ne sont pas déjà publiées. Voici les commandes pour publier les fichiers concernés sur ta branche actuelle.

```sh
git status --short
git add AGENTS.md README.md docs/protocol.md docs/deliverables.md docs/progress.md \
  docs/phases/phase_00.md docs/phases/phase_01.md docs/data_card.md \
  report/README.md report/references.bib requirements/phase_00.txt requirements/phase_01.txt \
  scripts/check_environment.py scripts/prepare_data.py configs/phase_01.json \
  notebooks/01_data/01_preparation_donnees.ipynb src/aquavision/data/ tests/test_phase_01.py
git diff --cached --stat
git commit -m "Préparer l’audit et le gel des données AquaVision"
git push -u origin HEAD
git rev-parse HEAD
```

Dans Colab, ouvrir **Fichier → Ouvrir un notebook → GitHub**. Choisir le dépôt `sally-hj/AquaVision-smart`, la branche publiée et `notebooks/01_data/01_preparation_donnees.ipynb`. Pour un dépôt privé, autoriser l'accès GitHub dans Colab et prévoir un accès Git au clone depuis la session. Garder les secrets hors du notebook. Choisir CPU et saisir le SHA complet. Exécuter les sections 1 à 4 dans l'ordre. Pour les mots de passe RAR, consulter la source UIEB dans le notebook. Un échec d'installation de `unrar` doit être résolu dans le runtime avant d'extraire.

Si la cellule 4 s'arrête, lire les messages qui précèdent l'erreur, notamment la ligne `Phase 1 interrompue` ou le détail d'extraction. Transmettre ces lignes avec le code de sortie pour identifier la cause.

Vérifier dans l'aperçu les effectifs UIEB, les rapprochements visuels, les boîtes et les conflits TrashCan. Si nécessaire, copier `configuration.json` vers un nouveau fichier Drive, modifier les choix, changer `CONFIG` et relancer l'aperçu. Coller le jeton d'un aperçu approuvé en section 5 pour figer. La même configuration, les mêmes archives et le même code produisent la même proposition. La version de Python et des dépendances fait aussi partie de l'identité du run. Une nouvelle configuration écrit dans un autre dossier. Un gel déjà publié est conservé. Si une interruption laisse un dossier `.lock`, vérifier que la session précédente est arrêtée et que la destination finale est absente avant de libérer ce verrou précis.

## Sorties à transmettre

Dans Drive, sous `data/prepared/phase_01/apercu-…`, transmets d'abord `resume.json`, `audit.json`, `configuration.json`, `proposal.json` et, si utile, les planches en privé. Après gel, récupère aussi `archives.json`, `FROZEN.json`, `uieb_manifest.json` et `trashcan_manifest.json` dans `fige-…`. Tous les chemins des manifestes figés partent de la racine du run. Le fichier `trashcan/dataset.yaml` est à utiliser avec son chemin absolu dans les futurs appels.

Depuis l'interface Drive, télécharge les petits fichiers autorisés vers le Mac. Après examen des conditions de partage, copie les manifestes partageables dans `data/manifests/<run>/` et les résumés autorisés dans `results/metrics/`, puis ajoute-les à Git explicitement. L'audit complet peut contenir le texte du README source et les planches contiennent des images. Garde-les dans Drive privé par défaut. La [fiche de données](../data_card.md) servira au rapport IEEE avec les effectifs du run réel.

## Vérifications locales

```sh
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

Quatre tests CPU sur fichiers artificiels ont réussi. Ils couvrent l'appariement, la disjonction et la reproductibilité UIEB, les recoupements TrashCan, les boîtes ainsi que l'aperçu et le gel répété. Le test de bout en bout simule l'extraction. L'extraction des RAR, l'accès Drive et la préparation des archives réelles restent à vérifier dans Colab.

## Trois questions

1. Pourquoi garder la brute et sa référence dans la même partition ?
2. Si la scène d'une paire fournit une image à A, de quelles scènes peut-on prendre les références de B ?
3. Pourquoi la même vidéo TrashCan dans le train et le test peut-elle gonfler les scores ?

## Premier aperçu Colab sur les archives réelles

Les rapports de l’aperçu donnent 890 paires UIEB lisibles aux mêmes dimensions. Deux candidats dHash à distance 6 restent à examiner visuellement avant gel : `454_img_` / `726_img_` (train A / validation) et `743_img_` / `766_img_` (train A / train B).

L’audit TrashCan du ZIP local reproduit les 3 286 identifiants d’annotations signalés hors cadre par Colab. Les boîtes dépassent à droite ou en bas d’au plus 0,99804 pixel, toutes avec une intersection de surface positive. 832 concernent les catégories déchets proposées. Une simulation avec `clip_boxes: true` corrige ces boîtes par intersection avec le cadre, sans suppression. Conserver `drop_invalid_boxes: false`. Le rapport indique aussi 113 séquences communes sur les 312 identifiées, sans doublon exact détecté. Le blocage par défaut est attendu.

Simulation locale sans gel avec `holdout_priority` : conserver les 1 147 images de validation officielle, y déplacer les 1 818 images de train partageant leurs séquences, puis créer le test à partir du train restant par groupes entiers. Résultat d’aperçu : 3 610 train, 2 965 validation, 637 test. Le test proposé contient 13 des 14 classes retenues, avec `trash_cup` absente. Valider la couverture par classe et les tailles avant de retenir cette politique. Les réglages restent à confirmer dans un nouvel aperçu Colab.


## Deuxième aperçu TrashCan sur le ZIP local

La configuration conserve `official_conflicts: "block"` pendant la comparaison. Les deux propositions portent sur des séquences entières, avec la graine 42. Les 3 286 corrections ont été vérifiées sur les données réelles, sans suppression et sans écrire dans l’archive. Le COCO original est conservé. Le même contrôle géométrique est appelé sur les coordonnées normalisées pendant l’audit et sur les labels écrits lors d’un futur export.

L’alternative `rare_classes` traite d’abord les catégories présentes dans le moins de groupes. Elle réserve pour chaque partition des groupes entiers couvrant les classes encore absentes, puis répartit les groupes restants vers une cible 70/15/15. Le critère prend en compte la taille du groupe et le nombre de classes rares qu’il couvre. Le comptage par classe donne une condition nécessaire de trois groupes au minimum. La proposition effectivement obtenue prouve la couverture simultanée des 14 classes. Aucun résultat de modèle n'intervient.

| Politique | Images train / val / test | Séquences train / val / test | Classes absentes |
| --- | --- | --- | --- |
| holdout_priority | 3 610 / 2 965 / 637 | 134 / 115 / 63 | trash_cup en test |
| rare_classes | 5 048 / 1 082 / 1 082 | 152 / 81 / 79 | Aucune |

| Origine → destination | holdout_priority | rare_classes |
| --- | ---: | ---: |
| train → train | 3610 | 4234 |
| train → val | 1818 | 916 |
| train → test | 637 | 915 |
| val → train | 0 | 814 |
| val → val | 1147 | 166 |
| val → test | 0 | 167 |

La proposition `rare_classes` abandonne les partitions officielles pour reconstruire des partitions disjointes à partir des vidéos. Elle conserve la provenance de chaque image. Le tableau indique notamment que 814 images de la validation officielle iront au train et 167 au test si cette politique est retenue. Une présence d’objet par classe ne garantit pas des estimations précises pour les classes rares.

| Classe | Séquences indépendantes | holdout_priority · objets train / val / test | rare_classes · objets train / val / test |
| --- | ---: | --- | --- |
| `trash_bag` | 48 | 438 / 372 / 98 | 730 / 102 / 76 |
| `trash_bottle` | 7 | 44 / 69 / 13 | 89 / 27 / 10 |
| `trash_branch` | 18 | 130 / 186 / 20 | 200 / 69 / 67 |
| `trash_can` | 26 | 230 / 199 / 30 | 377 / 47 / 35 |
| `trash_clothing` | 8 | 54 / 27 / 1 | 25 / 23 / 34 |
| `trash_container` | 21 | 249 / 237 / 24 | 443 / 29 / 38 |
| `trash_cup` | 4 | 14 / 45 / 0 | 14 / 8 / 37 |
| `trash_net` | 11 | 20 / 97 / 10 | 53 / 56 / 18 |
| `trash_pipe` | 7 | 39 / 105 / 12 | 135 / 9 / 12 |
| `trash_rope` | 12 | 30 / 59 / 28 | 34 / 70 / 13 |
| `trash_snack_wrapper` | 7 | 34 / 48 / 2 | 40 / 10 / 34 |
| `trash_tarp` | 12 | 30 / 78 / 13 | 88 / 29 / 4 |
| `trash_unknown_instance` | 158 | 1176 / 1331 / 249 | 1797 / 450 / 509 |
| `trash_wreckage` | 8 | 58 / 105 / 2 | 127 / 18 / 20 |

La planche TrashCan corrigée, les décomptes et le journal des corrections ont été produits dans un répertoire de travail. La copie historique est conservée hors Git sous `~/Documents/AquaVision-Archives/2026-12-15/Travail_local/Apercus/apercu-trashcan-s8txpjny/`. Après publication du code, la cellule 4 recrée l’aperçu dans Drive et affiche la comparaison. Les deux rapprochements UIEB sont épinglés dans la planche pour revue. Leur inspection visuelle reste à faire. Garder `TOKEN_APPROUVE` vide.

## Décision après revue

Les consignes générales et la Fiche 09 ne prescrivent aucune partition officielle TrashCan. Elles exigent de figer les listes et de réserver le test à l’évaluation. La configuration utilise désormais `rare_classes`, graine 42, avec les effectifs et mouvements indiqués ci-dessus. `trash_cup` reste faiblement représentée dans le train, avec 14 objets issus d’une seule séquence. Après validation et gel, réutiliser l’unique manifeste dans toutes les conditions P1/P2 et pour toutes les graines YOLO.

L’utilisateur a rejeté `454_img_` / `726_img_` et `743_img_` / `766_img_` pour contenu visuellement différent. Les quatre rapprochements proches sont enregistrés dans `visual_reviews` et conservés. Ils figuraient déjà dans les mêmes groupes dans le premier aperçu téléchargé. Le code les retient à partir de la décision de revue, indépendamment du score dHash. Il audite les fichiers bruts et les références séparément par SHA-256, puis par comparaison des pixels décodés à dimensions et mode égaux. Si les pixels diffèrent, la décision visuelle documente le lien comme quasi-doublon possible. Aucun fichier n’est supprimé.

Le recalcul à partir des 890 identifiants du précédent audit, qui ne signalait aucun doublon exact, donne les effectifs provisoires suivants : 640 train, 100 validation, 150 test et 320 par domaine. Les paires `180_img_` / `646_img_` et `582_img_` / `648_img_` sont ensemble en B. Les paires `550_img_` / `558_img_` et `684_img_` / `815_img_` sont ensemble en A. Chaque groupe est dans une seule partition et un seul domaine. Les archives UIEB ne sont pas disponibles localement. La comparaison des pixels et la confirmation des effectifs sur les sources auront lieu lors du prochain aperçu Colab.

Après publication, saisir le nouveau SHA dans `COMMIT`. Utiliser `CONFIG = REPO / "configs/phase_01.json"` pour éviter de réutiliser l’ancienne configuration copiée dans Drive. Relancer les cellules 1 à 4 et garder `TOKEN_APPROUVE` vide. Le fichier `audit.json` contiendra les comparaisons des pixels et le placement de chaque paire examinée.

## Revue de la planche Colab à quatre paires

La planche confirme des pixels bruts exactement identiques pour `701_img_` / `786_img_` (1040 × 966), `708_img_` / `829_img_` (1536 × 814) et `720_img_` / `831_img_` (1800 × 1300). Ces paires sont regroupées. La paire `136_img_` / `454_img_` a des dimensions et pixels différents. Une épave est clairement visible à gauche et aucun repère commun avec le fond sombre de droite n’est discernable. Le rapprochement est rejeté sur la base du contenu visible. Les décisions précédentes sont conservées et les regroupements restent transitifs.

Sur les identifiants et candidats de `proposal-2.json` et `audit-2.json`, la nouvelle proposition UIEB conserve 640 / 100 / 150 paires et 320 / 320 en A/B, avec 883 groupes. Les nouveaux groupes vont en train A, train A et train B, dans l’ordre ci-dessus. Aucun groupe ne traverse une partition ou un domaine. Le recalcul révèle un nouveau cas non résolu, `705_img_` / `828_img_` (dHash 0, train B / validation), à examiner sur les sources. Deux autres candidats traversent une frontière et sont déjà rejetés. Le script donne la comparaison des pixels des cas traversants non résolus, les affiche en priorité sur la planche et empêche le gel tant qu’ils restent sans décision.

Publier le code, mettre à jour `COMMIT`, garder `CONFIG = REPO / "configs/phase_01.json"` et relancer les cellules 1 à 4. Dans `audit.json`, lire `uieb.unresolved_visual_crossings`. Si la comparaison de `705_img_` / `828_img_` ne donne pas des pixels identiques, examiner la planche `uieb_voisins.jpg` avant de décider. Garder `TOKEN_APPROUVE` vide. TrashCan reste en `rare_classes`, graine 42.

## Revue globale UIEB avant répartition

La cellule **3 bis** audite uniquement les brutes. Elle réutilise un dossier extrait fourni ou conserve dans le runtime l'extraction du seul RAR des brutes, repérée par son SHA-256. Le cache des mesures est indexé par l'empreinte du fichier et la version de Pillow. Les groupes candidats à l'égalité des pixels sont reconfirmés en lisant les pixels décodés. Chaque exécution exporte `revue_uieb.json` et des JPG numérotés dans un nouveau dossier `revue-uieb-…` sur Drive.

Les dimensions et les pixels RGBA servent à l'empreinte des doublons. Les liens confirmés complètent les décisions et groupes déclarés dans la construction transitive. Une contradiction entre égalité des pixels et rejet antérieur est signalée. Les autres rapprochements dHash jusqu'à 6 bits, sans décision, entrent dans la liste globale. Examiner les planches et compléter `uieb.visual_reviews`. La cellule affiche séparément la comparaison de `705_img_` / `828_img_`. La cellule 4 ne propose une répartition UIEB que lorsque la liste globale est vide et les contrôles passent. Les groupes restent entiers pour la répartition et les domaines A/B.

La vérification réelle des 890 brutes est à exécuter dans Colab. Six tests sur données artificielles passent localement, dont le regroupement de pixels identiques entre deux modes de fichier, sa transitivité et le blocage d'un candidat sans décision même s'il aurait été dans la même partition.

### Décisions sur la planche globale 01

Le rapport Colab couvre 890 brutes et confirme sept paires avec pixels décodés identiques, sans contradiction avec les décisions précédentes. Les deux candidats restants montrent le même contenu et le même cadrage à l’échelle des vignettes. `705_img_` / `828_img_` montrent la même épave et les mêmes plongeurs. Le rapport indique des pixels différents. `356_img_` / `61_img_` montrent le même plongeur devant le même récif. Leur égalité pixel à pixel n’est pas établie. Les deux liens sont enregistrés comme regroupements visuels. Toutes les images sont conservées.

Le recalcul local à partir du rapport donne 881 groupes, 640 / 100 / 150 paires et 320 / 320 en A/B. Le groupe de l’épave est en train B et celui du récif en train A. Aucun candidat signalé dans le rapport ne reste sans décision. Après publication, mettre à jour `COMMIT` et relancer la cellule 4 sur Colab pour vérifier l’aperçu complet et le rapprochement des références. Garder `TOKEN_APPROUVE` vide.
