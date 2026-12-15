# Phase 5C · Clôture de P2 Classic

Les trois entraînements Classic de graines 42, 43 et 44 ont terminé leurs 50 époques au commit `4f026014c7e81733c265dac99d4b7114c3b2024b`. Les audits portent sur les trois dossiers `resultats_finaux` sous `~/Documents/AquaVision-Data/YOLO/phase_05C/classic/`. Les meilleurs états sont les époques **31, 18 et 20**, sélectionnées par maximum de mAP50–95 en validation Classic.

Les trois SHA-256 externes, les index des ZIP et les empreintes internes concordent. Le CSV, le résumé, les courbes et les six JPEG téléchargés par graine concordent avec les archives. Les 150 lignes d’époque ont été rapprochées des journaux indexés. Les valeurs sont finies et le calendrier des trois groupes de paramètres coïncide avec P1. Les six poids EMA `best.pt` et `last.pt` rechargés sur CPU produisent des sorties finies pour 14 classes. Les six sorties de détection par graine sur les exemples de validation reproduisent les comptes de boîtes des planches.

| Graine | SHA-256 du ZIP final | SHA-256 du `best.pt` |
| --- | --- | --- |
| 42 | `2679b5b2501d675b115dea96d38d80dd24d144641b30f674d8456cced34dc8ec` | `8d97fd0368528d27ff27c33e8e6931fb3cc52773262ca2f0efc84955d7a3c464` |
| 43 | `6aa9d95048680fd8315a7260f0337f6c15403a2c67a5307f87986fe7cd651f45` | `8121df631c232d6241597e3c8df0756fd609e5a34c3881a02e5e6dd0455e0e4b` |
| 44 | `9a06cce528fcc138a8075298c5e3e77187abb54b66986b3ac99d4a232cfc3789` | `ad3d045d5556c8f07e2f5a4765e946458b457e09c9fa0289a29df19facc3f0ad` |

Les journaux attestent trois initialisations indépendantes depuis le même poids COCO que P1, la recette officielle avec Mosaic à zéro, 5 048 entrées de train, 1 082 de validation, les mêmes labels et les mêmes groupes figés. Le manifeste de développement Classic correspond au plan 4D. Les exigences de la Fiche 09 sont respectées pour l’entraînement P2 Classic. Les résultats ci-dessous relèvent de la validation. Le test applicatif apparié reste réservé au plan final. [Consignes et Fiche 09](../source/Fiches_Projets_IA_pages_01-02_12-13.txt)

## Validation native comparée à P1 Original

Les paires de valeurs se lisent **P1 Original → P2 Classic** à leur meilleure époque respective. Les pourcentages sont les métriques rapportées pendant l’entraînement. Les écarts-types sont calculés entre les trois graines avec le dénominateur `n − 1`. La précision et le rappel natifs sont pris au point choisi par Ultralytics sur le F1 moyen. Les planches utilisent une confiance fixe de 0,25.

| Graine | Époque | mAP50 (%) | mAP50–95 (%) | Δ mAP50–95 (pts) | Précision (%) | Rappel (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 25 → 31 | 10,343 → 6,805 | 5,864 → 4,453 | −1,411 | 17,785 → 5,914 | 13,367 → 20,545 |
| 43 | 28 → 18 | 6,689 → 6,720 | 4,312 → 4,163 | −0,149 | 8,622 → 13,394 | 10,274 → 11,874 |
| 44 | 16 → 20 | 7,271 → 7,805 | 4,715 → 5,327 | +0,612 | 6,140 → 10,005 | 10,661 → 9,962 |
| Moyenne ± écart-type | 23,00 ± 6,24 → 23,00 ± 7,00 | 8,101 ± 1,963 → 7,110 ± 0,603 | 4,964 ± 0,805 → 4,648 ± 0,606 | −0,316 ± 1,022 | 10,849 ± 6,134 → 9,771 ± 3,745 | 11,434 ± 1,685 → 14,127 ± 5,640 |

Les durées Classic avec validation sur T4 sont 2 964,455 s, 2 910,674 s et 2 915,123 s, soit **2 h 26 min 30 s** au total et **48 min 50 s ± 30 s** par run. Les trois validations emploient les mêmes identifiants que P1, avec des pixels restaurés. L’écart natif de mAP50–95 change de signe selon la graine. Le rappel moyen augmente surtout pour la graine 42, sa précision baisse et les points de fonctionnement natifs varient. Cette comparaison combine le changement du domaine de validation et le réentraînement. La conclusion sur l’adaptation du détecteur reposera sur **P2 Classic − P1 évalué sur Classic**. L’effet du prétraitement sur un détecteur gelé se mesure avec **P1 Classic − P1 Original**. [Référence P1](phase_05b.md#bilan-final-des-trois-graines-p1)

## Généralisation et exemples fixes

Les fichiers `generalisation.json` externes identifient les bons SHA des poids, le même échantillon de 602 images du train (152 groupes), les 1 082 images de validation (81 groupes), et le même évaluateur FP32. Les différences ci-dessous ont été recalculées à partir des scores exportés. Les six vues de validation ont fait l’objet d’une inférence indépendante sur CPU. Les scores agrégés FP32 proviennent du diagnostic Kaggle.

| Graine | mAP50–95 train best → last (%) | mAP50–95 val best → last (%) | Écart train − val best → last (pts) | Δ val last − best (pts) |
| --- | ---: | ---: | ---: | ---: |
| 42 | 95,45 → 98,58 | 4,44 → 2,64 | 91,01 → 95,94 | −1,80 |
| 43 | 84,83 → 98,92 | 4,16 → 2,69 | 80,66 → 96,23 | −1,47 |
| 44 | 86,66 → 98,70 | 5,30 → 4,26 | 81,36 → 94,44 | −1,04 |
| Moyenne | 88,98 → 98,73 | 4,63 → 3,20 | 84,35 → 95,53 | −1,44 ± 0,38 |

Après la meilleure époque, la perte de classification continue de baisser au train et augmente sur la validation pour chaque graine. Pour 43, elle passe de 0,577 à 0,197 au train et de 3,610 à 4,634 en validation. La perte de localisation en validation reste proche de son niveau au meilleur checkpoint. Le mAP natif en validation recule aussi dans les trois runs. Le surapprentissage persiste clairement avec Classic. Les données disponibles sur la même recette de diagnostic pour P1 couvrent principalement le meilleur poids de la graine 42. Pour cette graine, l’écart FP32 passe de 84,41 points dans le diagnostic original archivé à 91,01 points dans le domaine Classic. Ce contraste par graine ne permet pas de conclure à une aggravation générale causée par la restauration.

Sur les 18 panneaux, les trois modèles manquent les objets de `vid_000089` et `vid_000030` et la branche de `vid_000182` au seuil 0,25. Le vêtement de `vid_000005` et le récipient de `vid_000025` sont encadrés, mais étiquetés principalement `trash_unknown_instance`. Le récipient de la graine 42 atteint une IoU de 0,81 avec la vérité terrain et reste une confusion de classe. Sur `vid_000087`, 43 et 44 encadrent un fragment de l’épave, avec une faible IoU et une autre classe. Au seuil 0,25 et à IoU 0,50, aucune boîte de cette petite sélection fixe n’est correctement classée et appariée. Les planches illustrent ces erreurs de localisation et de classification sans mesurer leur fréquence à l’échelle de la validation.

Les trois `best.pt` Classic sont prêts pour le futur plan d’évaluation. [Instructions pour V1](phase_05c.md#lancer-et-reprendre)
