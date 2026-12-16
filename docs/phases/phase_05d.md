# Phase 5D — Gel et évaluation finale TrashCan

## Périmètre et état

Le plan a été préparé le 15 décembre 2026, avant tout calcul de métriques de test. La Fiche 09 demande un détecteur gelé et un réentraînement sur domaine restauré. Son libellé ne précise pas que chaque variante doit faire l’objet d’un réentraînement. Le périmètre réduit conserve les trois CycleGAN, toute la génération et V3 en P1. Le seul report concerne P2 V3, dont l’adaptation restera inconnue.

| Protocole | Domaines | Graines | Évaluations |
|---|---|---|---:|
| P1, mêmes trois poids gelés | Original, Classic, V1, V2, V3 | 42, 43, 44 | 15 |
| P2, neuf entraînements indépendants | Classic, V1, V2 | 42, 43, 44 | 9 |
| Total | 1 082 images appariées, 79 groupes, 14 classes | 12 poids | 24 |

Le paquet privé et le plan ont passé le précontrôle CPU des labels, dimensions, identifiants et empreintes. L’essai local de l’évaluateur a utilisé deux images artificielles. L’inférence a ensuite été exécutée sur Kaggle et auditée dans la section de clôture.

| Objet | SHA-256 |
|---|---|
| Plan | c4ecf0f4c6a3b558414c6a7bc984bef24b0ebb5e872fc512c6337f38cdf98d57 |
| ZIP privé | 82aa3aba01ebc4679443756f0c2cf7dec94158585b785474502724c114c6519a |

## Procédure Kaggle

1. Publier les scripts scripts/prepare_trashcan_final.py et scripts/evaluate_trashcan_final.py et le [notebook dédié](../../notebooks/06_audit/06_final_trashcan_kaggle.ipynb). Relever le SHA Git complet avec git rev-parse HEAD.
2. Créer un dataset **privé** avec data/processed/phase_05d-private/aquavision-trashcan-final-input.zip depuis le Mac. Attacher ce dataset au notebook privé, activer le GPU et Internet. Le bloc 1 demande le SHA Git dans COMMIT et le chemin Kaggle réel dans INPUT.
3. Exécuter 1 à 3. Le bloc 3 doit afficher 24 évaluations, 1 082 images appariées, 12 checkpoints et le SHA de plan ci-dessus.
4. Si tu approuves ce SHA, le renseigner dans SHA_PLAN_APPROUVE, mettre EXECUTER_TEST à True et laisser RESUME_ZIP vide pour le premier lancement. Le bloc 4 enchaîne les évaluations. Télécharger régulièrement trashcan-resume.zip, sans supposer que le stockage Kaggle persiste. Le fichier progress.json dans Output affiche l’avancement, l’évaluation dernière et l’ETA pendant l’inférence.
5. Après interruption, attacher le ZIP de reprise comme fichier d’un dataset Kaggle privé. Si Kaggle extrait automatiquement le ZIP, le placer dans une seconde archive avant l’import. Refaire 1 à 3 avec le même commit, renseigner RESUME_ZIP et relancer 4 avec le même SHA. Le script vérifie les reçus terminés et reprend le premier run incomplet. Si l’ancienne session tourne encore, laisser son verrou intact.
6. Le bloc 5 permet de consulter les résultats et de télécharger trashcan-final-results-private.zip. Le ZIP et le fichier de reprise constituent les preuves archivées du benchmark.

## Seuils et comparaisons

L’AP Ultralytics en FP32 utilise une confiance minimale de 0,001, NMS IoU 0,70 et 100 prédictions au maximum après NMS. Les métriques opératoires fixent la confiance à 0,25, l’IoU à 0,50 et un maximum de 300 prédictions. Une petite boîte a une aire native inférieure à 1 024 pixels carrés. Les métriques par classe et matrices distinguent confusions, faux positifs et faux négatifs. Les graines fournissent un écart-type d’échantillon; le bootstrap à 2 000 tirages rééchantillonne des groupes entiers avec des tirages identiques entre méthodes et graines. Les intervalles sont non ajustés pour comparaisons multiples. Les treize contrastes comparent restauration à détecteur gelé, adaptation, effet combiné et ablations. Les exemples préfixés et les cas extrêmes suivent les règles gelées. Les résultats UIEB relèvent d’une réévaluation après consultation antérieure; le test TrashCan en est indépendant.

## Résultats et audit de clôture

Le test est terminé. Le SHA-256 recalculé du ZIP final et de son fichier compagnon correspond à d54f5137af0333988623dc3a839786da854fac540cf2483f782f430fa4d52a98. Le ZIP de reprise a pour SHA-256 1205a6483fb8c917dd863878d3cf9ae29f4798d975fb6bd2280aad23ba0a34a2. Ses 24 reçus ont chacun passé le contrôle de leur empreinte interne. Le [script d’audit CPU](../../scripts/audit_trashcan_final.py) n’appelle ni modèle ni inférence.

| Vérification | Résultat |
|---|---|
| Poids et provenance | Les 12 empreintes correspondent aux octets du paquet d’entrée, aux checkpoints des époques retenues dans les ZIP officiels et aux reçus. |
| Appariement et intégrité | 5 × 1 082 fichiers d’images et labels, 79 groupes, 907 annotations, 14 classes. Dimensions, identifiants, partitions et empreintes concordent. |
| Calculs depuis les reçus | AP50 et AP50–95 par classe à partir des scores et drapeaux de correspondance déjà exportés. Précision, rappel et F1 à partir des vrais positifs et du nombre de prédictions et labels. 24 exécutions et 336 lignes par classe. |
| Audit des matrices de confusion | Dénominateurs et diagonales recalculés. La réassociation de boîtes exports en coordonnées natives tronquées au bord modifie une association sur quatre couples run/image sur 25 968, tous avec une boîte sur le bord. Aucun vrai positif ni vrai positif de petite taille ne change. Les matrices du protocole gelé conservent les associations calculées sur la toile d’inférence avant cette troncature. Les coordonnées des prédictions de faible confiance utilisées pour l’AP ne sont pas disponibles pour refaire leurs IoU. |
| Bootstrap | Les 2 000 tirages par séquence reproduisent les huit IC et les treize IC appariés. L’écart maximal entre bornes recalculées et exportées est de 0,0000052 point de pourcentage. |
| Planches | Huit planches de la graine 42, dont quatre exemples préétablis. Leur sélection et dimensions concordent. Les identifiants historiques peuvent contenir train ou val; les images correspondantes sont dans le test gelé. |

Les évaluations d’inférence archivées totalisent 853,9 s mesurées sur Kaggle Tesla T4, chargement compris. Le calcul des statistiques et des planches a pris 206,3 s dans cette session. Les sommes de durée ne mesurent pas le quota débité par Kaggle.

| Condition | mAP50–95 moyenne ± ET (%) | IC95 % |
|---|---:|---:|
| P1 Original | 1,331 ± 0,122 | [1,061 ; 2,513] |
| P1 Classic | 1,728 ± 0,293 | [1,235 ; 3,416] |
| P1 V1 | 0,909 ± 0,194 | [0,606 ; 1,876] |
| P1 V2 | 1,208 ± 0,292 | [0,922 ; 2,434] |
| P1 V3 | 1,084 ± 0,243 | [0,840 ; 2,136] |
| P2 Classic | 1,831 ± 0,424 | [1,304 ; 3,747] |
| P2 V1 | 1,129 ± 0,263 | [0,932 ; 2,231] |
| P2 V2 | 1,465 ± 0,135 | [1,204 ; 3,004] |

### Interprétation

- Les trois CycleGAN abaissent l’estimation moyenne de mAP50–95 avec le détecteur gelé. V2 dépasse V1 en P1 de 0,299 point (IC [0,164 ; 0,742]) et en P2 de 0,336 point (IC [0,063 ; 1,057]). Il s’agit d’intervalles individuels sans correction pour 13 contrastes. Une seule graine CycleGAN limite l’ablation.
- L’adaptation apporte +0,103, +0,220 et +0,257 point en moyenne pour Classic, V1 et V2 sur leurs domaines respectifs. Les trois intervalles couvrent zéro. Le meilleur score moyen, P2 Classic, est à +0,500 point du témoin Original (IC [−0,027 ; 1,566]). Aucun gain global de mAP50–95 sur Original n’est établi.
- P2 V2 est premier au seuil fixe en précision (27,21 %), rappel (17,97 %) et F1 (21,44 %). Les objets inconnus représentent 509/907 annotations mais 466/489 de ses vrais positifs cumulés. Le rappel micro sur classes nommées tombe à 1,93 %. Selon la condition, les objets inconnus pèsent entre 81,58 et 96,03 % des vrais positifs. Les différences entre macro AP et micro F1 sont attendues face à une telle distribution.
- Huit classes nommées n’ont aucun vrai positif au seuil fixé sur l’ensemble des runs, dont bouteille, gobelet et bâche. Pour 191 petites boîtes, les rappels moyens descriptifs de P2 Classic et P2 V2 atteignent 26,00 % et 25,13 %, contre 17,80 % pour P1 Original. Cet agrégat inclut les objets inconnus et ne garantit pas la reconnaissance des petits déchets nommés.
- La planche 02 montre deux récupérations sur trois avec P2 V2 et aucun vrai positif en P1. La 05 montre un succès commun. La 07 montre cinq fausses prédictions de type emballage avec P1 V1 et P1 V2 alors que P2 Classic détecte la canette. La 08 illustre une branche et une bâche de petite taille, sans détection correcte dans les huit conditions. La visibilité et les couleurs évoluent, mais ces cas n’établissent pas une cause unique.
- Les gains UIEB en PSNR et la meilleure conservation de certaines arêtes ne se traduisent pas par un gain détecteur démontré. Le décalage de domaine, les artefacts, la faible diversité des vidéos et le déséquilibre des classes aident à formuler des hypothèses. Les mesures ne quantifient pas la contribution causale de chaque facteur. P2 V3 reste hors périmètre.

Les [métriques diffusables](../../report/tables/trashcan_final.json) contiennent les agrégats, les résultats par classe, les matrices de confusion agrégées au niveau du run et le compte rendu du calcul. Les prédictions image par image, les images et le manifeste identifié restent dans leurs archives privées.
