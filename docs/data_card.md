# Fiche de données AquaVision Smart

**Statut** · Sources et partitions figées. Les effectifs de production TrashCan ont été vérifiés sur les archives du 13 décembre 2026.

| Jeu et source | Version et effectif publié | Usage |
| --- | --- | --- |
| [UIEB, Li et al.](https://li-chongyi.github.io/proj_benchmark.html) | Sous-ensemble de 890 images brutes et 890 références. Les 60 images difficiles sans référence sont hors de cette préparation. | Restauration. Deux domaines disjoints dans le train. Paires entières en validation et test. |
| [TrashCan, Hong et al., images JAMSTEC/J-EDI](https://irvlab.cs.umn.edu/resources/trashcan) | 1.0, 7 212 images. Taxonomie Instance retenue. | Détection. Images et annotations COCO, conversion des boîtes retenues en labels YOLO multiclasses. |

## Unité, transformations et limites

- Une ligne UIEB désigne une paire. Les dimensions et modes sont relevés et les deux fichiers sont copiés intacts. Les références sont des améliorations jugées visuellement. La résolution 128 px sera appliquée lors du chargement dans une phase ultérieure.
- Une ligne TrashCan désigne une image, son entrée COCO et son label YOLO. Les classes déchets sont proposées séparément, avec un ID YOLO par nom choisi. Les images sans objet retenu restent disponibles avec un label vide. Les coordonnées sont normalisées à partir des dimensions vérifiées. Le rapport conserve les corrections de boîtes éventuellement autorisées.
- Les groupes reposent sur les métadonnées disponibles, les doublons exacts et, pour UIEB, des rapprochements visuels candidats. Des scènes non identifiées peuvent subsister. Les sorties d'audit décrivent cette couverture.
- UIEB interdit la redistribution. Pour TrashCan, créditer les auteurs et JAMSTEC. Conserver images, annotations originales, planches et données dérivées dans Drive privé tant que leur partage n'est pas validé. Publier uniquement les scripts, configurations sans secrets et rapports dont le partage est compatible avec les conditions. [Conditions UIEB](https://li-chongyi.github.io/proj_benchmark.html) · [Licence TrashCan](https://conservancy.umn.edu/server/api/core/bitstreams/7d6d9dbc-ee9f-4078-877a-19fc7037035f/content)

## Dérivés TrashCan Instance de phase 4

Le gel comporte 7 212 images et 6 006 boîtes pour 14 classes. Les 312 groupes sont disjoints, avec 152 groupes au train, 81 en validation et 79 au test. Les 2 150 images sans objet retenu conservent un label vide. Les 14 classes figurent dans chaque partition, avec des effectifs très inégaux. Pour `trash_cup`, le train compte 14 boîtes d’un seul groupe et le test 37 boîtes de deux groupes.

| Partition | Sources | PNG par méthode | Total des quatre dérivés |
| --- | ---: | ---: | ---: |
| Train | 5 048 | 5 048 | 20 192 |
| Validation | 1 082 | 1 082 | 4 328 |
| Test | 1 082 | 1 082 | 4 328 |
| Total | 7 212 | 7 212 | 28 848 |

Le classique applique Gray World et CLAHE sur la luminance. V1, V2 et V3 appliquent leurs générateurs A→B sélectionnés sur validation UIEB. L’inférence en géométrie native utilise un padding miroir au multiple de quatre, retiré avant l’enregistrement. Par méthode, 3 967 PNG RGB mesurent 480 × 270 et 3 245 mesurent 480 × 360. Les 28 848 sorties conservent leur identifiant, leur groupe, leur partition et les octets de leur label figé. Un même dérivé de test servira à P1 et P2.

Les 12 archives groupées de 7,177 Go contiennent 124 lots. Le contrôle CPU compare les empreintes des lots et des PNG, décode les sorties, vérifie les boîtes et recoupe les correspondances avec les originaux. Les trois poids ont été vérifiés par SHA-256. Les limites incluent les artefacts visuels du pilote, les classes présentes dans peu de séquences et l’absence de métriques YOLO à ce stade. Les données et manifestes détaillés restent sur le Mac et sur des espaces Kaggle privés autorisés. [Vérification et provenance](phases/phase_04.md#phase-4d--vérification-locale-et-clôture)
## Transport privé pour le détecteur P2

Les quatre ZIP de développement contiennent chacun 5 048 PNG de train et 1 082 PNG de validation issus de la génération native, avec les mêmes labels YOLO et les mêmes identifiants que le gel TrashCan. Deux dimensions natives figurent dans le gel, 480 × 270 et 480 × 360. Chaque paquet contient le manifeste des empreintes des images et labels, le YAML, les métadonnées du gel et un README. Le test reste dans les archives privées de phase 4, sur le Mac. Les paquets P2 sont destinés à des datasets Kaggle privés à usage académique. [Tailles, provenance et import](phases/phase_05c.md)

## Handover of the generated edition

The verified data contain 28,848 overlays-free native-resolution PNGs in 12 grouped archives (7.177 GB). Each condition has 5,048 training, 1,082 validation and 1,082 test images. Exact label bytes, identifiers, source geometry and splits are retained. There are 14 kept classes and 312 identified video groups. The deployment study includes V3 in P1; no V3 detector retraining is part of the final P2 scope. The [English handover instructions](data_submission/README.md) cover metadata, checksums, extraction and restricted access.

## Export officiel UIEB et inventaire de remise

Le dossier privé UIEB_Restored conserve 150 identifiants communs aux six conditions, soit 900 PNG RGB à 128 × 128. Les 150 originaux et 150 références sont les copies dans la géométrie d’évaluation. Les 600 restaurations comprennent 150 Classic et 150 pour chacun des trois générateurs A→B. Le manifeste officiel et le CSV des chemins de remise joignent chaque fichier à son empreinte SHA-256. Les 300 planches de validation de la série CycleGAN sont archivées à part.

L’inventaire final réunit 29 448 restaurations, dont 22 086 CycleGAN et 7 362 Classic sur les deux datasets. La vérification locale a relu les PNG UIEB et les empreintes des 124 lots TrashCan. Elle s’appuie sur la validation des dimensions et des annotations du [rapport de phase 4](phases/phase_04.md). Le dossier des sources sur le Mac contient le sous-ensemble natif UIEB de 420 paires et les 7 212 images TrashCan préparées avec leurs labels YOLO. Les deux RAR complets UIEB, le ZIP TrashCan brut et les JSON COCO originaux restent à récupérer du stockage source. Voir [la note de remise](phases/phase_06.md).
