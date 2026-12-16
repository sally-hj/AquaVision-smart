# Notebooks techniques

Le [notebook académique exécuté](../presentation/AquaVision_Smart_FINAL_ACADEMIC.ipynb) contient les résultats et illustrations de la présentation. Les notebooks ci-dessous décrivent les conditions de reproduction de chaque étape. Les cellules de calcul utilisent les scripts et les configurations du dépôt au commit indiqué dans le journal du run.

| Dossier | Ordre de lecture et rôle |
|---|---|
| [01_data](01_data/) | Audit et gel des partitions UIEB et TrashCan |
| [02_cyclegan](02_cyclegan/) | Pilote contours sur Kaggle, puis V1, V2 et V3 de référence entraînés 100 époques |
| [03_evaluation](03_evaluation/) | Réévaluation UIEB dans Colab et contrôle des 150 paires |
| [04_generation](04_generation/) | Export Colab des entrées, pilote Kaggle puis génération par lots et contrôle |
| [05_detection](05_detection/) | Essai de reprise, répétitions P1 sur les originaux, puis P2 sur les domaines restaurés |
| [06_audit](06_audit/) | Évaluation finale TrashCan et récupération des PNG UIEB déjà produits |
| [historical](historical/) | Série CycleGAN initiale, pilote Colab, premier test UIEB, première graine P1 et pilote Mosaic |

Les notebooks historiques conservent le code des expériences réalisées et leurs instructions d’origine. Pour la remise et la soutenance, utiliser les résultats gelés indiqués dans le [journal](../docs/progress.md).
