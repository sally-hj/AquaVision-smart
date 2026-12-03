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
| `notebooks/01_preparation_donnees.ipynb` | Récupère le dépôt, monte Drive, appelle le script et affiche l'audit, les catégories et les planches. |
| `tests/test_phase_01.py` | Exercices automatisés sur images et JSON artificiels. |
| `docs/data_card.md`, `docs/progress.md`, `docs/deliverables.md`, `README.md` | Sources et limites pour le rapport, état réel du projet, emplacement des livrables et déclaration de provenance. |

## UIEB, de la paire au domaine

Supposons que `042.png` dans les brutes et `042.jpg` dans les références partagent l'identifiant `042`. Le script décode les deux et signale une différence de dimensions éventuelle. Si trois paires appartiennent à la même scène, elles restent ensemble. Si cette scène va en train et au domaine A, seule sa brute alimente A. Si une autre scène va en B, seule sa référence alimente B. Les deux domaines alimenteront le même CycleGAN. Les paires de validation et de test conservent leurs deux images.

Les poids 640/100/150 visent des ensembles de développement assez grands et un test proche de l'exemple de la fiche. Les effectifs peuvent varier pour garder chaque groupe entier. Le train est ensuite partagé à parts visées égales entre A et B. Tout groupe déclaré dans `scene_groups` associe un identifiant de paire au nom de sa scène. La graine configurée est 42, avec 43 pour les domaines.

Pour repérer les quasi-doublons, dHash réduit une brute en une grille de gris 9×8 et compare les pixels voisins. La distance est le nombre de bits différents sur 64. La configuration signale jusqu'à 6 bits et regroupe automatiquement jusqu'à 3. Vérifier les voisins et compléter `scene_groups` avant gel. Des images peu texturées peuvent se ressembler artificiellement et des changements de point de vue peuvent masquer le lien. Le test de mémorisation en espace de caractéristiques exigé pour les sorties restaurées appartient à une phase ultérieure.

## TrashCan, de la boîte COCO au label YOLO

Dans une image de 100×80 px, une boîte COCO `[10, 20, 20, 40]` commence en (10, 20). Son centre est (20, 40), donc le label serait `0 0.2 0.5 0.2 0.5` si la classe est associée à 0. Une planche redessine les boîtes avec leurs noms. Par défaut, toute boîte invalide est signalée et bloque le gel. Les options explicites `clip_boxes` et `drop_invalid_boxes` sont à utiliser seulement après examen. Les corrections sont relevées dans l'audit.

Le notebook propose la taxonomie Instance et un ID distinct par catégorie dont le nom commence par `trash`, dans l'ordre alphabétique. Vérifier la table proposée et renseigner éventuellement `trashcan.classes` avec la liste exacte dans l'ordre voulu. Les catégories non retenues restent visibles dans l'inventaire. Les images sans objet retenu restent dans le jeu avec un label vide.

La séquence vient de `video_id`, `sequence_id` ou du préfixe `vid_…`. Le rapport compte les séquences inconnues et les conflits. `sequence_overrides` permet de déclarer les identifiants vérifiés à partir des chemins relatifs à la variante. Si le test officiel manque, prélever des groupes dans le train officiel (cible 15 % par partition manquante). Si des groupes traversent les partitions officielles, le réglage initial bloque le gel. Après examen, `holdout_priority` préserve le test en priorité, puis la validation, en déplaçant les autres vues de chaque groupe vers la partition retenue. Vérifier les effectifs, les classes rares et les déplacements avant d'approuver ce choix. L'absence de métadonnées ne permet pas de certifier que toutes les séquences sont séparées.

Les exports conservent les pixels et les dimensions des originaux. Pour l'évaluation future, les versions originale et restaurée devront suivre des transformations géométriques équivalentes. Tout changement de taille ou cadrage doit conserver l'alignement des annotations.

## Publication et exécution Colab

Depuis la racine du dépôt sur le Mac, inspecte les changements avant d'ajouter les fichiers. Les modifications de phase 0 encore présentes doivent aussi être incluses si elles ne sont pas déjà publiées. Voici les commandes pour publier les fichiers concernés sur ta branche actuelle.

```sh
git status --short
git add AGENTS.md README.md docs/protocol.md docs/deliverables.md docs/progress.md \
  docs/phases/phase_00.md docs/phases/phase_01.md docs/data_card.md \
  report/outline.md report/references.bib requirements/phase_00.txt requirements/phase_01.txt \
  scripts/check_environment.py scripts/prepare_data.py configs/phase_01.json \
  notebooks/01_preparation_donnees.ipynb src/aquavision/data/ tests/test_phase_01.py
git diff --cached --stat
git commit -m "Préparer l’audit et le gel des données AquaVision"
git push -u origin HEAD
git rev-parse HEAD
```

Dans Colab, ouvrir **Fichier → Ouvrir un notebook → GitHub**. Choisir le dépôt `sally-hj/AquaVision-smart`, la branche publiée et `notebooks/01_preparation_donnees.ipynb`. Pour un dépôt privé, autoriser l'accès GitHub dans Colab et prévoir un accès Git au clone depuis la session. Garder les secrets hors du notebook. Choisir CPU et saisir le SHA complet. Exécuter les sections 1 à 4 dans l'ordre. Pour les mots de passe RAR, consulter la source UIEB dans le notebook. Un échec d'installation de `unrar` doit être résolu dans le runtime avant d'extraire.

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
