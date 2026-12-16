# Phase 4 — Pilote de restauration de TrashCan sur Kaggle

## Conditions à produire

La Fiche 09 demande un détecteur entraîné sur les originaux puis gelé pour P1, et le même type de détecteur réentraîné sur les images restaurées pour P2. Le projet retient l’ablation A/B/C et le comparateur gray world + CLAHE. P1 évaluera les cinq conditions sur le même test. Pour P2, je propose une condition par variante V1/V2/V3 et une condition classique de contrôle, avec la brute P1 comme référence commune. La fiche décrit P2 sur les images restaurées. Elle ne nomme pas séparément un P2 classique. La validation correspond à la condition d’entraînement. Un minimum de trois graines par condition s’appliquera au détecteur en phase 5. [Fiche 09 et consignes générales](../protocol.md#exigences-confirmées) · [Protocole](../protocol.md)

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
| `notebooks/04_generation/04_transfert_trashcan_colab.ipynb` | Colab CPU, lecture Drive et téléchargement des ZIP temporaires. |
| `notebooks/04_generation/04_generation_trashcan.ipynb` | Interface Kaggle GPU pour le pilote, les lots après accord et les vérifications. |
| `tests/test_phase_04.py` | Géométrie, échantillonnage hors test, estimation, corruption et reprise. |

Dans Drive ou un espace privé autorisé, livrer les PNG par méthode et partition, les labels et configurations consommables par YOLO, un manifeste par lot et un manifeste global. Chaque ligne doit conserver ID, séquence, partition, chemin et hash de l’original, du label et de la sortie, dimensions, méthode, paramètres d’inférence, commit et checkpoint. Ajouter un README, un résumé des volumes et durées, les contrôles d’intégrité et les planches annotées de vérification. Déclarer les sources TrashCan et JAMSTEC. Publier seulement les métadonnées et figures dont le partage est autorisé. [Checklist de remise](../deliverables.md)

L’inférence fait passer des pixels dans le générateur A→B dont les poids sont déjà sélectionnés. Les poids ne sont pas mis à jour. Pour un original de 480 × 270, les deux approches rendent 480 × 270. Le même label peut être recopié octet pour octet, et une boîte autour d’un petit déchet garde les mêmes coordonnées.

## Publication Git

```bash
cd ~/MyProjects/AquaVision-smart
git add -- README.md docs/data_card.md docs/deliverables.md docs/progress.md docs/protocol.md \
  docs/phases/{phase_03,phase_04}.md report/README.md report/sections/results_en.tex \
  configs/phase_04.json notebooks/04_generation/{04_transfert_trashcan_colab,04_generation_trashcan}.ipynb \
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

## Résultats du pilote Kaggle et choix proposé

Le ZIP de rapport passe le CRC sur ses 35 entrées. Le rapport est rattaché au commit `b2adf490e7b9923d8a03b09940f0b217f0e6f4f1`. Son SHA-256 est `c915a86f94c9c3343a8a5aa8f11032313c354ced91e7ea2b4a85167b500f0150`. Les empreintes de sélection, du manifeste et des trois checkpoints concordent avec les entrées attendues. Les 210 lignes de mesures couvrent les sept traitements des 30 sources, sans échec déclaré. Les identifiants se répartissent en 15 train et 15 validation, dans 30 groupes distincts. Les deux formats sont représentés et 14 sources ont au moins une petite boîte selon le critère du pilote. L’échantillon couvre 13 classes sur 14, avec `trash_cup` absente. Les images natives individuelles ne figurent pas dans le ZIP léger. La revue porte sur ses planches et les mesures sur le CSV.

### Pourquoi retenir l’inférence native

Sur `vid_000052`, `vid_000271` et `vid_000259`, les trois générateurs introduisent en mode tuiles des rectangles de luminance et de couleur qui suivent le découpage des zones lisses. Le mode natif les atténue visiblement et rend le fond plus continu. Sur `vid_000270`, la forme fine à gauche reste visible en natif avec moins de texture artificielle autour. Les boîtes restent au même emplacement dans les planches. Sur `vid_000244` et `vid_000275`, les tuiles accentuent davantage le contraste local de l’objet, au prix de raccords et de bruit dans le fond. Le natif peut laisser des objets peu contrastés et changer certaines dominantes. Les planches ne mesurent pas le rappel du détecteur.

Proposition à approuver avant production : **la même stratégie `native` pour V1, V2 et V3**, avec padding miroir au multiple de 4 et retrait exact, et le classique à dimensions natives. Conserver les quatre méthodes dans P1 et P2. Les checkpoints et les labels restent ceux du protocole.

### Ressources recalculées

Les 30 sources ont été traitées sur Tesla T4. La durée du pilote rapportée est de 40,36 s, y compris la réalisation des planches. Les projections sont recalculées par format et partition à partir du CSV. Pour le test, les mesures des deux partitions observées sont mutualisées par format.

| Mode des générateurs pour 28 848 dérivés | Production PNG, labels et marge ZIP | Inférence et encodage | Pic CUDA alloué par générateur |
| --- | ---: | ---: | ---: |
| Tuiles | 7,74 Go | 82 min 35 s | 140 Mio |
| Natif | 7,29 Go | 43 min 41 s | 119 Mio |

Les estimations de temps excluent les transferts et la vérification des ZIP. Le premier passage V1 par tuiles dure 4,24 s, contre une médiane de 0,103 s pour ce mode V1. Il contribue à la projection tuiles. Les scénarios du pilote pour les seuls PNG natifs vont de 5,98 à 8,98 Go. Les 5,69 Go libres dans Drive sont inférieurs à la projection, même avec un P2 classique reporté (environ 6,04 Go pour 22 718 dérivés). Conserver les ZIP hors Drive, sur le Mac et dans des entrées Kaggle privées, par méthode et partition. Vérifier la place libre au moment de la production. Les projections et la revue restent des résultats de pilote train/validation.

Après accord, utiliser `STRATEGIE = "native"`, `P2_CLASSIQUE = True` et le SHA du rapport ci-dessus en cellule 6. Utiliser le commit exact du pilote dans `COMMIT` pour préparer le plan et exécuter les lots. Le SHA d’approbation du plan complet sera produit ensuite. La génération complète, le test et YOLO restent en attente.

## Phase 4C · Préparer le plan de production validé

Le choix `native` est approuvé pour les trois générateurs. Le classique reste dans P1 et P2. Le périmètre approuvé prévoit **7 212 images par méthode**, soit **28 848 dérivés**. Le plan reprend les checkpoints de validation et le code du commit pilote. Sa préparation ne restaure aucune image. La cellule 7 attend une autorisation distincte après revue du plan.

1. Ouvrir `trashcan-pilote-rapport.zip` sur le Mac et récupérer `pilot_selection.json` et `pilot-report.json` sans modifier leur contenu. La sélection a pour SHA-256 `b0dc5cf53b7a4840c3c0d31ba959c9652f3e530ee916627eb7fe3a8bc1e172a0`. Le rapport a pour SHA-256 `c915a86f94c9c3343a8a5aa8f11032313c354ced91e7ea2b4a85167b500f0150`.
2. Ouvrir [le notebook de transfert Colab CPU](../../notebooks/04_generation/04_transfert_trashcan_colab.ipynb). En cellule 1, mettre `COMMIT = "b2adf490e7b9923d8a03b09940f0b217f0e6f4f1"`. Exécuter les cellules 1 et 2 si la session est nouvelle. Déposer `pilot_selection.json` dans `/content` avec le panneau Fichiers. En cellule 5, mettre `EXPORTER_COMPLET = True` et garder `SELECTION = Path("/content/pilot_selection.json")`. Exécuter 5 et télécharger `/content/transfert-trashcan-phase04/trashcan-fige-complet.zip`. L’archive regroupe les images et labels source figés. Le stockage temporaire de Colab reçoit l’archive.
3. Créer le dataset **privé** `aquavision-trashcan-complet` sur Kaggle, avec le ZIP téléchargé. L’attacher au [notebook de génération](../../notebooks/04_generation/04_generation_trashcan.ipynb) par **Add Input**. Garder l’entrée privée des poids du pilote. Dans une nouvelle session, attacher aussi `pilot-report.json` dans un petit dataset privé nommé `aquavision-trashcan-rapport`. Utiliser le chemin réel du panneau d’entrées, car Kaggle peut décompresser les ZIP à l’import. [Documentation des datasets Kaggle](https://www.kaggle.com/docs/datasets)
4. En cellule 1 de Kaggle, garder `COMMIT` au SHA exact indiqué plus haut et `OUTPUT = WORK / "aquavision-phase04"`. Pour un montage direct, utiliser le code ci-dessous. Si le montage est imbriqué, adapter les deux racines aux chemins affichés sous `/kaggle/input`. Exécuter 1 à 3. La cellule 3 doit afficher `"scope": "full"` avec les partitions 5 048, 1 082 et 1 082.

```python
DATA_ROOT = Path("/kaggle/input/aquavision-trashcan-complet")
WEIGHT_ROOT = Path("/kaggle/input/aquavision-trashcan-poids")
DATA_ZIP = DATA_ROOT / "trashcan-fige-complet.zip"
WEIGHT_ZIP = WEIGHT_ROOT / "trashcan-poids-reference.zip"
DATA_INPUT = DATA_ZIP if DATA_ZIP.is_file() else DATA_ROOT
WEIGHT_INPUT = WEIGHT_ZIP if WEIGHT_ZIP.is_file() else WEIGHT_ROOT
```

5. Passer directement à la cellule 6. Utiliser les valeurs suivantes en conservant le reste de la cellule. Dans la session du pilote, conserver le chemin `OUTPUT / "pilote/pilot-report.json"` si le fichier existe. Dans une autre session, utiliser le chemin du rapport rattaché.

```python
PREPARER_PLAN = True
STRATEGIE = "native"
SHA_PILOTE_APPROUVE = "c915a86f94c9c3343a8a5aa8f11032313c354ced91e7ea2b4a85167b500f0150"
MOTIF_VISUEL = (
    "Sur le pilote train et validation, l’inférence native réduit les raccords visibles "
    "et rend les fonds plus homogènes. Elle est aussi plus rapide et produit des ZIP "
    "moins volumineux, tout en conservant les dimensions et les coordonnées YOLO."
)
P2_CLASSIQUE = True
PILOT_REPORT = OUTPUT / "pilote/pilot-report.json"
# Autre session, avec le chemin réel du rapport rattaché
# PILOT_REPORT = INPUT / "aquavision-trashcan-rapport/pilot-report.json"
```

6. Télécharger et conserver `plan.json`, `plan.sha256` et `dataset.yaml` depuis `/kaggle/working/aquavision-phase04/plan/`. Vérifier `planned_images = 28848`, `strategy = "native"`, `p2_classic = true`, les 14 classes et les pas 11 840, 8 320 et 8 000. Le SHA de `plan.json` est calculé dans Kaggle et diffère du SHA du rapport pilote. Transmettre les trois fichiers pour la vérification. Garder `LANCER_GENERATION = False` et `SHA_PLAN_APPROUVE = ""` à cette étape.

### Télécharger plusieurs lots en une fois après autorisation

La production écrit jusqu’à 124 ZIP individuels. Une archive de transport peut réunir les lots complets d’une méthode et d’une partition, ou seulement quelques numéros à la fois. L’archive de transport ajoute un index SHA-256 et garde chaque ZIP individuel intact. Elle se décompresse sur le Mac. Les lots intérieurs sont ceux à rattacher en privé lors de la reprise. Le code ci-dessous se colle dans une **nouvelle cellule après production des lots concernés**. Il utilise le commit de production sans changer les scripts existants. Compter l’espace temporaire d’une copie supplémentaire du groupe choisi.

```python
from hashlib import file_digest, sha256
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

NUMEROS = [1, 2, 3, 4, 5]  # Remplacer par les numéros confirmés en cellule 7
lots = OUTPUT / "lots"
transport = OUTPUT / "transports"
transport.mkdir(exist_ok=True)
assert SHA_PLAN_APPROUVE == sha256(Path(PLAN).read_bytes()).hexdigest()
assert NUMEROS and len(NUMEROS) == len(set(NUMEROS)) and all(n >= 1 for n in NUMEROS)
prefix = f"trashcan-{SHA_PLAN_APPROUVE[:16]}-{METHODE}-{PARTITION}"
paths = [lots / f"{prefix}-{n:03d}.zip" for n in sorted(NUMEROS)]
entries = []
for path in paths:
    if not path.is_file():
        raise FileNotFoundError(f"Lot absent : {path}")
    meta = f"metadata/{path.stem}"
    with ZipFile(path) as lot:
        batch = json.loads(lot.read(f"{meta}/batch.json"))
        assert (batch["name"], batch["plan_sha256"], batch["method"], batch["partition"]) == (
            path.stem, SHA_PLAN_APPROUVE, METHODE, PARTITION
        )
        assert sha256(lot.read(f"{meta}/configuration.json")).hexdigest() == SHA_PLAN_APPROUVE
        records = json.loads(lot.read(f"{meta}/manifest.json"))
        assert len(records) == batch["images"]
        for row in records:
            assert sha256(lot.read(row["output"])).hexdigest() == row["output_sha256"]
            assert sha256(lot.read(row["label"])).hexdigest() == row["label_sha256"]
    with path.open("rb") as file:
        entries.append({"name": path.name, "sha256": file_digest(file, "sha256").hexdigest()})

index = {"plan_sha256": SHA_PLAN_APPROUVE, "lots": entries}
suffix = sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()[:12]
destination = transport / f"{prefix}-groupe-{suffix}.zip"

def verifier_transport(path):
    with ZipFile(path) as bundle:
        assert sorted(bundle.namelist()) == sorted(["index.json", *(p.name for p in paths)])
        assert json.loads(bundle.read("index.json")) == index
        for entry in entries:
            with bundle.open(entry["name"]) as file:
                assert file_digest(file, "sha256").hexdigest() == entry["sha256"]

if destination.exists():
    verifier_transport(destination)
else:
    assert shutil.disk_usage(transport).free > sum(p.stat().st_size for p in paths) + 1024**2
    with TemporaryDirectory(dir=transport) as temp:
        staged = Path(temp) / destination.name
        with ZipFile(staged, "w", compression=ZIP_STORED) as bundle:
            for path in paths:
                bundle.write(path, path.name)
            bundle.writestr("index.json", json.dumps(index, indent=2))
        verifier_transport(staged)
        staged.rename(destination)

with destination.open("rb") as file:
    print(destination, file_digest(file, "sha256").hexdigest())
```

Sur le Mac, comparer au besoin le hash imprimé avec `shasum -a 256 /chemin/du/groupe.zip`. Garder `index.json`, les lots, ainsi que les fichiers du plan et le `dataset.yaml`. Pour préparer une condition YOLO, extraire les lots **de cette méthode seulement** dans sa racine dédiée, avec `images/{train,val,test}` et `labels/{train,val,test}`, et y placer `dataset.yaml`. Les arborescences `metadata/` de chaque lot restent distinctes. Le dossier original figé sert de condition brute et de train P1.

## Plan 4C vérifié et lancement autorisé

Le plan du 13 décembre 2026 a pour SHA-256 `84d8b81d10fdf3865dafbf632da178560a2ba923f22d51f242783db74a2c5d0f`. Son empreinte concorde avec le fichier fourni et avec la sortie de la cellule 6. Il reprend le commit pilote `b2adf490e7b9923d8a03b09940f0b217f0e6f4f1`, le SHA du rapport, le réglage `native` et `p2_classic = true`. Les trois fichiers de poids et les neuf journaux V1/V2/V3 correspondent aux empreintes du plan.

Le contrôle indépendant de `trashcan-fige-complet.zip` a recoupé ses 14 429 membres avec le marqueur figé, les 7 212 images JPEG décodées et les 7 212 labels. Il retrouve les dimensions 480 × 270 et 480 × 360, 6 006 boîtes, 14 classes dans l’ordre du YAML et 312 groupes séparés. Les empreintes des images, de la liste des labels et de la sélection pilote concordent. Le plan prévoit 5 048 train, 1 082 validation et 1 082 test pour chacune des quatre méthodes. La conservation des images produites et des copies de labels sera vérifiée en cellule 8.

### Cellule 7 manuelle

```python
LANCER_GENERATION = True
SHA_PLAN_APPROUVE = "84d8b81d10fdf3865dafbf632da178560a2ba923f22d51f242783db74a2c5d0f"
PLAN = OUTPUT / "plan/plan.json"
METHODE = "classic"
PARTITION = "train"
N_LOTS = 1
LOTS_DURABLES = []
```

Cette première exécution produit un lot de 250 images maximum. Après contrôle du ZIP, passer à la cellule automatisée, ou répéter avec `METHODE` parmi `classic`, `V1`, `V2`, `V3` et `PARTITION` parmi `train`, `val`, `test`. Pour traiter une partition en un appel, utiliser `N_LOTS = 21` pour train et `N_LOTS = 5` pour validation et test. Les lots existants sont vérifiés et ignorés.

### Cellule automatisée et sauvegardes

Copier le contenu de [la cellule de production](../../notebooks/04_generation/snippets/04c_production_trashcan.py) dans une cellule Kaggle entre 7 et 8, ou à la place de 7. Elle appelle les scripts du commit pilote déjà chargé. Mettre `LANCER_GENERATION = True` avec `METHODES = ["classic"]` pour commencer. Répéter avec `["V1"]`, `["V2"]`, puis `["V3"]`. Lancer les quatre ensemble est possible avec `METHODES = ["classic", "V1", "V2", "V3"]`, en prenant en compte les sauvegardes et la place disponible. La barre compte les images des lots vérifiés et indique aussi l’avancement global. L’estimation du temps restant s’ajuste à chaque nouveau lot. Elle exclut les téléchargements manuels.

À chaque fin de partition, la cellule crée un ZIP de transport dans `/kaggle/working/aquavision-phase04/transports/`. En exécution continue, cela donne jusqu’à **12 téléchargements groupés pour 124 lots**. Le paquet contient les ZIP individuels, avec un index SHA-256. Télécharger les trois paquets d’une méthode sur le Mac depuis **Output** avant de lancer la suivante. Stocker hors dossier synchronisé avec Drive. Utiliser `shasum -a 256 /chemin/vers/le-paquet.zip` pour comparer au SHA imprimé. Garder les lots intérieurs vérifiables séparément. La création du paquet occupe temporairement ou durablement une copie supplémentaire côté Kaggle. En cas d’espace insuffisant, les lots individuels restent disponibles. Si une exécution a été arrêtée avec un dossier local encore accessible, mettre `LANCER_GENERATION = False` et `SAUVEGARDER_SEULEMENT = True` pour emballer les lots déjà présents.

### Reprendre après interruption

- Si la session Kaggle est encore accessible, garder `OUTPUT`, le plan et le SHA. Relancer la même méthode. Le moteur relit les ZIP et reprend les images de travail déjà vérifiables. Si un verrou `.running` subsiste, confirmer l’arrêt du processus avant de retirer seulement ce verrou vide.
- Si le volume temporaire a disparu, rattacher à nouveau les entrées complètes, les poids et les ZIP déjà sauvegardés. Sur le Mac, ouvrir les paquets et constituer des entrées Kaggle privées à partir des ZIP intérieurs, séparées par méthode. Kaggle peut présenter des ZIP ou leurs arborescences décompressées. Rattacher aussi `plan.json`, `plan.sha256` et `dataset.yaml` dans une entrée privée. [Archives et dossiers Kaggle](https://www.kaggle.com/docs/datasets)
- Rejouer 1 à 3 avec le même commit. Dans la cellule manuelle ou automatisée, affecter `PLAN` au fichier rattaché sous `/kaggle/input`, conserver le SHA ci-dessus et renseigner `LOTS_DURABLES` avec les chemins réels des entrées privées. Utiliser les mêmes versions logicielles que le plan. La cellule 6 n’est pas nécessaire à la reprise. Le moteur recontrôle les lots durables avant de passer aux manquants. Les données présentes uniquement dans la session perdue peuvent devoir être recalculées.

### Contrôle final et fichiers à transmettre

Rattacher tous les lots déjà téléchargés qui ne sont plus dans la session. En cellule 8, mettre `VERIFIER_LOTS = True` avec les mêmes `PLAN`, `SHA_PLAN_APPROUVE` et `LOTS_DURABLES`. Attendre `28848 images | 0 lots manquants`. Le script vérifie les images et labels par leurs SHA-256, leur manifeste, le plan de chaque lot et les dimensions attendues. Les PNG ont été décodés et contrôlés à la production. Garder la racine originale pour P1. Chaque méthode restaurée peut être rassemblée dans sa propre racine `images/`, `labels/` et `dataset.yaml` pour P1/P2.

Transmettre l’`inventaire.json`, la `fiche-donnees.md` et le `manifest.json` du dossier `inventaire-…`, ainsi que `plan.json`, `plan.sha256` et `dataset.yaml`. Les `index.json` des paquets sont utiles à la vérification de la sauvegarde. Les images, les lots et les checkpoints restent privés. Aucun entraînement YOLO n’est lancé à cette étape.

## Phase 4D · Vérification locale et clôture

La vérification a été exécutée sur le Mac le 13 décembre 2026, depuis le commit de production `b2adf490e7b9923d8a03b09940f0b217f0e6f4f1`. Le plan et son fichier d’empreinte concordent avec `84d8b81d10fdf3865dafbf632da178560a2ba923f22d51f242783db74a2c5d0f`. Le plan contient `native` et `p2_classic=true`. L’ordre des 14 classes dans le YAML et le manifeste correspond au gel. L’archive source locale a pour SHA-256 `083eaacc500047e22d8ba1c2183de894ad180af047471a31145767cb0faa2a01`.

| Méthode | Train | Validation | Test | Total | ZIP groupés (Go) | Temps journalisé |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gray World + CLAHE | 5 048 | 1 082 | 1 082 | 7 212 | 1,397 | 5 min 40 s |
| V1 | 5 048 | 1 082 | 1 082 | 7 212 | 1,988 | 12 min 46 s |
| V2 | 5 048 | 1 082 | 1 082 | 7 212 | 1,888 | 13 min 10 s |
| V3 | 5 048 | 1 082 | 1 082 | 7 212 | 1,903 | 12 min 54 s |
| **Total** | **20 192** | **4 328** | **4 328** | **28 848** | **7,177** | **44 min 30 s** |

Le temps additionne la transformation et l’encodage consignés par image. Il exclut les téléchargements, les pauses et l’archivage. Le classique s’exécute sur CPU dans la session Kaggle. Le pic CUDA journalisé pour chacune des trois variantes sur Tesla T4 est de 119 Mio alloués et 228 Mio réservés. Les volumes distincts ont été mesurés en octets et arrondis en Go décimaux.

Les 12 `index.json` couvrent 21 lots de train, 5 de validation et 5 de test par méthode. Chaque lot a le SHA-256 annoncé et correspond au plan embarqué. Après mesure de l’espace libre (766 Gio), seuls les ZIP de lots et les petites métadonnées du gel ont été copiés dans le stockage temporaire. Les JPG, PNG et labels ont été lus directement dans les ZIP. L’audit CPU a pris environ 86 s, avec réutilisation de `scripts/generate_trashcan.py inventory`. Pour reproduire l’inventaire, appeler la commande ci-dessous depuis le commit de production. Le dossier `GELE` contient les métadonnées du ZIP source au même chemin relatif et `LOTS` contient les 124 ZIP intérieurs. Les dossiers spécifiés pour les poids et le code amont ne sont pas consultés à cette étape.

```sh
PYTHONPATH=src CUDA_VISIBLE_DEVICES='' PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python scripts/generate_trashcan.py inventory --frozen "$GELE" --runs "$DOSSIER_RUNS" --upstream "$DOSSIER_AMONT" --output "$SORTIE" --completed-root "$LOTS" --plan "$PLAN" --approved-plan-sha 84d8b81d10fdf3865dafbf632da178560a2ba923f22d51f242783db74a2c5d0f
```

En complément de l’inventaire, chaque JPG source a été recoupé avec son SHA du gel, chaque PNG a été décodé et chaque label a été reparsé. Aucun PNG corrompu, aucune perte de dimensions, aucun ID répété dans une condition, aucun label modifié et aucun lot manquant. Les 312 groupes sont disjoints entre partitions. Pour chaque méthode, le contrôle retrouve 3 967 images de 480 × 270 et 3 245 de 480 × 360, ainsi que 6 006 boîtes YOLO. Les trois fichiers locaux `best_psnr.pt`, aux pas 11 840, 8 320 et 8 000, ont les SHA-256 consignés dans le plan et repris par les manifestes. Ils ont été lus pour le calcul d’empreinte.

Les quatre livrables finaux figurent sous `data/processed/phase_04d-84d8b81d/`, hors Git. `inventaire.json` confirme la couverture. `manifest.json` relie chaque dérivé à sa source et à ses paramètres. `fiche-donnees.md` décrit le jeu. `rapport-verification.json` conserve les SHA des archives, les mesures et les effectifs par classe et partition.

**Phase 4 clôturée.** La vérification établit l’intégrité et la compatibilité des annotations avec les sorties. Les trames, contrastes excessifs et zones sombres observés au pilote restent des limites perceptuelles. L’effet sur la détection sera mesuré dans la phase suivante.
