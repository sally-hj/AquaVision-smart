# Fiche de données AquaVision Smart

**Statut** · Fiche préparée avant l'exécution sur archives réelles. Pour l'article, reporter les effectifs du run figé à partir de `resume.json`, `audit.json` et des manifestes. Les nombres ci-dessous décrivent les sources publiées.

| Jeu et source | Version et effectif publié | Usage |
| --- | --- | --- |
| [UIEB, Li et al.](https://li-chongyi.github.io/proj_benchmark.html) | Sous-ensemble de 890 images brutes et 890 références. Les 60 images difficiles sans référence sont hors de cette préparation. | Restauration. Deux domaines disjoints dans le train. Paires entières en validation et test. |
| [TrashCan, Hong et al., images JAMSTEC/J-EDI](https://irvlab.cs.umn.edu/resources/trashcan) | 1.0, 7 212 images annoncées. Instance et Material sont deux taxonomies. Instance est la proposition de préparation. | Détection. Images et annotations COCO, conversion des boîtes retenues en labels YOLO multiclasses. |

## Unité, transformations et limites

- Une ligne UIEB désigne une paire. Les dimensions et modes sont relevés et les deux fichiers sont copiés intacts. Les références sont des améliorations jugées visuellement. La résolution 128 px sera appliquée lors du chargement dans une phase ultérieure.
- Une ligne TrashCan désigne une image, son entrée COCO et son label YOLO. Les classes déchets sont proposées séparément, avec un ID YOLO par nom choisi. Les images sans objet retenu restent disponibles avec un label vide. Les coordonnées sont normalisées à partir des dimensions vérifiées. Le rapport conserve les corrections de boîtes éventuellement autorisées.
- Les groupes reposent sur les métadonnées disponibles, les doublons exacts et, pour UIEB, des rapprochements visuels candidats. Des scènes non identifiées peuvent subsister. Les sorties d'audit décrivent cette couverture.
- UIEB interdit la redistribution. Pour TrashCan, créditer les auteurs et JAMSTEC. Conserver images, annotations originales, planches et données dérivées dans Drive privé tant que leur partage n'est pas validé. Publier uniquement les scripts, configurations sans secrets et rapports dont le partage est compatible avec les conditions. [Conditions UIEB](https://li-chongyi.github.io/proj_benchmark.html) · [Licence TrashCan](https://conservancy.umn.edu/server/api/core/bitstreams/7d6d9dbc-ee9f-4078-877a-19fc7037035f/content)

## Dérivés TrashCan Instance de phase 4

Le gel comporte 7 212 images, dont 5 048 au train, 1 082 en validation et 1 082 au test, avec 14 classes et 312 groupes. Le pilote utilise 30 sources train/validation. Les dérivés prévus gardent leur identifiant, leur séquence, leur partition, leurs dimensions et leur label YOLO. Les formats sources sont 480 × 270 et 480 × 360. Les sorties sont des PNG RGB et les ZIP contiennent les labels d’origine, la provenance du plan et les empreintes. Le pilote compare fusion par tuiles et sortie native, avec un contrôle visuel des petits objets. Les lots validés restent dans un stockage privé sur le Mac ou Kaggle. Le test applicatif et le nombre final de dérivés seront documentés après exécution autorisée. [Guide de phase 4](phases/phase_04.md)
