# Phase 5C · Clôture de P2 V1

Les trois entraînements ont terminé 50 époques au commit `4f026014c7e81733c265dac99d4b7114c3b2024b`. Les contrôles utilisent les trois dossiers `resultats_finaux` sous `~/Documents/AquaVision-Data/YOLO/phase_05C/V1/`. Les ZIP, leurs SHA-256, les fichiers indexés, les 150 lignes de journaux et les sorties téléchargées concordent. Les états `best.pt` et `last.pt` ont été restaurés en dossier temporaire avec Ultralytics 8.3.228. Ils produisent des sorties finies pour les 14 classes sur CPU.

| Graine | SHA-256 du ZIP final | Meilleure époque | SHA-256 du `best.pt` |
| --- | --- | ---: | --- |
| 42 | `02e34bca7c1b695df3934dabc45395f5c805e338a284ca252bc50fcb8a6e4413` | 12 | `468c187a349825e1a8fe9c95a89e5c4bceedd6821cff98aa78e367b32f5d4303` |
| 43 | `e325c431148f31bf67fa01d5090b320c1b7d25abeb109731577c51c332a576fc` | 31 | `5c052fe4d6aa6d0ea0da8e38fc37ac7d80f812401d283d021bed7dda038b9895` |
| 44 | `7cf448fc0293c1adb5fc3ee1c772cde6381553390860c2fe9266dfa4ba2b2f67` | 13 | `5079e754d6515bb0d3866a66d3f25e0071c73535a6798f3c7cede656925c73ef` |

Les maxima sont recalculés sur la mAP50–95 native de validation V1. Chaque provenance atteste une initialisation COCO indépendante, le même calendrier et la même recette que P1, avec Mosaic désactivé et sans gel supplémentaire. Les audits confirment 5 048 images de train, 1 082 de validation, les mêmes labels et groupes figés, et le manifeste de développement V1 approuvé. Les trois runs respectent les exigences d’entraînement P2 de la Fiche 09. Le test TrashCan reste réservé à l’évaluation après le gel du plan. [Consignes et Fiche 09](../source/Fiches_Projets_IA_pages_01-02_12-13.txt)

## Validation native comparée

Les colonnes de scores donnent des pourcentages. Les écarts-types d’échantillon entre graines sont en points. Précision et rappel proviennent du point de fonctionnement choisi par Ultralytics sur le F1 moyen en validation.

| Condition | Graine | Meilleure époque | mAP50 | mAP50–95 | Précision | Rappel |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| P1 Original | 42 | 25 | 10,343 | 5,864 | 17,785 | 13,367 |
| P2 Classic | 42 | 31 | 6,805 | 4,453 | 5,914 | 20,545 |
| P2 V1 | 42 | 12 | 5,993 | 3,866 | 24,573 | 11,404 |
| P1 Original | 43 | 28 | 6,689 | 4,312 | 8,622 | 10,274 |
| P2 Classic | 43 | 18 | 6,720 | 4,163 | 13,394 | 11,874 |
| P2 V1 | 43 | 31 | 10,384 | 6,825 | 28,846 | 11,548 |
| P1 Original | 44 | 16 | 7,271 | 4,715 | 6,140 | 10,661 |
| P2 Classic | 44 | 20 | 7,805 | 5,327 | 10,005 | 9,962 |
| P2 V1 | 44 | 13 | 6,747 | 4,557 | 15,101 | 13,359 |
| P1 Original | Moy. ± écart-type | 23,00 ± 6,24 | 8,101 ± 1,963 | 4,964 ± 0,805 | 10,849 ± 6,134 | 11,434 ± 1,685 |
| P2 Classic | Moy. ± écart-type | 23,00 ± 7,00 | 7,110 ± 0,603 | 4,648 ± 0,606 | 9,771 ± 3,745 | 14,127 ± 5,640 |
| P2 V1 | Moy. ± écart-type | 18,67 ± 10,69 | 7,708 ± 2,348 | 5,083 ± 1,548 | 22,840 ± 7,034 | 12,104 ± 1,090 |

Le temps cumulé sur T4 est de 2 h 29 min 33 s avec validation. Les écarts appariés par graine de mAP50–95 atteignent **+0,119 ± 2,268 points** pour V1 − Original et **+0,435 ± 1,931 point** pour V1 − Classic. La graine 43 explique les deux hausses moyennes. V1 est en dessous des deux références pour 42 et 44. La précision native est supérieure pour les trois graines V1 au point de fonctionnement de chaque modèle. La mAP intègre les variations de précision et de rappel sur les seuils et son gain est irrégulier. Les mêmes identifiants et labels sont utilisés dans leurs domaines respectifs. Ces comparaisons descriptives mêlent donc le domaine de validation et l’adaptation du modèle. [Bilan Original](phase_05b.md#bilan-final-des-trois-graines-p1) · [Bilan Classic](phase_05c_classic.md)

## Surapprentissage et contrôle visuel

Les fichiers `generalisation.json` concordent avec les SHA des poids et l’échantillon gelé des 602 images du train et des 1 082 images de validation. Les différences ont été recalculées à partir des métriques FP32 exportées.

| Graine V1 | mAP50–95 train best → last (%) | mAP50–95 val best → last (%) | Écart train − val best → last (pts) |
| --- | ---: | ---: | ---: |
| 42 | 69,65 → 98,76 | 3,86 → 2,13 | 65,79 → 96,63 |
| 43 | 94,80 → 98,67 | 6,81 → 4,84 | 88,00 → 93,83 |
| 44 | 72,40 → 98,77 | 4,55 → 3,75 | 67,85 → 95,02 |
| Moyenne | 78,95 → 98,73 | 5,07 → 3,57 | 73,88 → 95,16 |

La baisse moyenne de validation est de **1,50 ± 0,61 point** entre les deux checkpoints. Pour Classic, elle est de **1,44 ± 0,38 point**. Les écarts moyens de Classic sont de **84,35 → 95,53 points**. Pour Original, le diagnostic archivé de la graine 42 donne **84,41 points** au meilleur poids. Les diagnostics FP32 comparables des trois graines Original sur `best.pt` et `last.pt` restent à réunir. La diminution de l’écart au meilleur poids de V1 vient surtout d’un score train plus bas que Classic, notamment pour 42 et 44 qui culminent aux époques 12 et 13. À l’époque 50, V1 et Classic atteignent presque le même score sur l’échantillon du train et conservent un écart d’environ 95 points. Les pertes de classification baissent au train et remontent en validation pour les trois graines. Pour 42, elles passent de 0,834 à 0,197 au train et de 3,946 à 4,801 en validation. Cet ensemble confirme un surapprentissage dans V1.

Sur les 18 panneaux, les trois graines encadrent le vêtement de `vid_000005` comme `trash_unknown_instance`. La graine 42 présente une IoU de 0,915 sur cet objet. La graine 44 attribue `trash_can` à une autre région que la canette annotée de `vid_000089`. Les fragments de l’épave `vid_000087` sont étiquetés comme déchets inconnus, et la branche de `vid_000182` est omise malgré son contour visible. Sur ces six vues fixes, l’inférence CPU retrouve les nombres de boîtes exportés et aucune boîte ne respecte à la fois la classe annotée et IoU 0,50 au seuil de confiance 0,25. Certaines vues V1 montrent des textures en trame et des incrustations très accentuées. Ces observations visuelles décrivent des cas localisés. Elles ne mesurent pas l’effet causal des artefacts sur les scores.

Les trois poids V1 entrent dans le plan final. Comparer **P2 V1 − P1 sur V1** pour mesurer l’adaptation à pixels identiques, puis **P1 sur V1 − P1 sur Original** pour mesurer l’effet de la restauration sur le détecteur gelé. Les écarts de validation ci-dessus ne suffisent pas à conclure à un bénéfice ou à une dégradation de la détection sur le test. [Mode d’emploi V2](phase_05c.md#lancer-et-reprendre)
