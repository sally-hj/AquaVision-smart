# Remise finale · 15 décembre 2026

| Exigence | État et preuve |
|---|---|
| Consignes générales et Fiche 09 | [Extrait vérifié pages 1–2 et 12–13](source/Fiches_Projets_IA_pages_01-02_12-13.txt). Le PDF original n’a pas été retrouvé dans le dossier source du checkout actuel; la copie téléchargée « Projet.pdf » porte sur un autre module. |
| Trois CycleGAN depuis zéro, ablation | 100 époques, 32 000 pas par run; [preuve quantitative](../report/tables/verified_results.json). |
| Partitions, annotations, HOG, contrôles de fuite | [Protocole](protocol.md), [fiche des données](data_card.md) et journaux de préparation. |
| Comparateur classique et 28 848 dérivés | 124 lots vérifiés, métadonnées et [accès aux données](data_submission/README.md). |
| Trois graines par condition retenue | 12 runs audités, [table complète](../report/tables/yolo_validation.csv). |
| Moyenne, écart-type et temps GPU | Validation et restauration mesurées. Quota consommé et frais de session non exportés; les durées représentent le calcul enregistré par les journaux, pas le temps d’ouverture. |
| P1 et P2, tests appariés et métriques par classe | [Plan de 24 évaluations gelé](phases/phase_05d.md), checks CPU OK; scores appariés et figures finales en attente de l’export Kaggle. |
| Variantes et limites | Les quatre restaurations sont conservées, V3 entre dans P1. P2 V3 a été reporté avant scoring. UIEB est une réévaluation après consultation. Une graine générative par variante. |
| Exemples positifs/négatifs, artefacts | [Notebook principal](../AquaVision_Smart_Final.ipynb), figures chiffrées enregistrées et planches source en copie d’examen privée. |
| Article IEEE anglais, figures, références, contributions | [Sources](../report/main.tex), [guide Overleaf](../report/README.md). Seule une contribution individuelle a été confirmée. Ne pas attribuer une tâche non confirmée. |
| Réutilisation de code et assistance IA | [README](../README.md#authors-acknowledgments-and-attribution) et [licence amont](../third_party/cyclegan/LICENSE). |
| Remise publique / privée | Ne versionner ni images d’origine, ni poids, ni archives privées. Vérifier les droits de diffusion avant accès aux planches et aux dérivés. |
| Présentation | [Plan oral et 30 réponses de soutenance](defense_guide.md). |
| URLs de remise | Après publication du commit et import Overleaf, ouvrir les deux liens avec un compte lecteur et tester les autorisations. Aucune URL Overleaf n’est fournie avant création du projet. |
