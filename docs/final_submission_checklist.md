# Remise finale · 15 décembre 2026

| Exigence | État et preuve |
|---|---|
| Consignes générales et Fiche 09 | Extrait vérifié pages 1–2 et 12–13 disponible dans docs/source/ sur le Mac. Le PDF original n’a pas été retrouvé dans le dossier source du checkout actuel; la copie téléchargée « Projet.pdf » porte sur un autre module. |
| Trois CycleGAN depuis zéro, ablation | 100 époques, 32 000 pas par run; [preuve quantitative](../report/tables/verified_results.json). |
| Partitions, annotations, HOG, contrôles de fuite | [Protocole](protocol.md), [fiche des données](data_card.md) et journaux de préparation. |
| Comparateur classique et 28 848 dérivés | 124 lots vérifiés, métadonnées et [accès aux données](data_submission/README.md). |
| Trois graines par condition retenue | 12 runs audités, [table complète](../report/tables/yolo_validation.csv). |
| Moyenne, écart-type et temps GPU | Validation et restauration mesurées. Quota consommé et frais de session non exportés; les durées représentent le calcul enregistré par les journaux, pas le temps d’ouverture. |
| P1 et P2, tests appariés et métriques par classe | [Plan de 24 évaluations gelé](phases/phase_05d.md), 24 reçus vérifiés; mAP, métriques opératoires, 336 lignes par classe, 13 contrastes et 2 000 tirages par séquence recalculés. Voir [les résultats publics](../report/tables/trashcan_final.json). |
| Variantes et limites | Les quatre restaurations sont conservées, V3 entre dans P1. P2 V3 a été reporté avant scoring. UIEB est une réévaluation après consultation. Une graine générative par variante. |
| Exemples positifs/négatifs, artefacts | [Notebook principal](../AquaVision_Smart_Final.ipynb), 25 sections, cellules exécutées, figures chiffrées et planches source dans la copie académique privée. |
| Article IEEE anglais, figures, références, contributions | [Sources](../report/main.tex), [guide Overleaf](../report/README.md). Les contributions confirmées figurent dans le manuscrit et le notebook. |
| Réutilisation de code et assistance IA | [README](../README.md#authors-acknowledgments-and-attribution) et [licence amont](../third_party/cyclegan/LICENSE). |
| Remise publique / privée | Le ZIP à importer est AquaVision_Smart_IEEE_Overleaf.zip, avec les figures statistiques. Les documents avec pixels source et les données restent privés tant que les droits ne sont pas confirmés. |
| Présentation | [Plan oral et 30 réponses de soutenance](defense_guide.md). |
| URLs de remise | Branche GitHub phase5-yolo confirmée. Vérifier le rendu du commit final après push. Créer le projet Overleaf et tester l’invitation de lecture. Accès aux 12 ZIP de données à accorder séparément. |
