# Phase 5D — Gel et évaluation finale TrashCan

## Périmètre et état

Le plan a été préparé le 15 décembre 2026, avant tout calcul de métriques de test. La Fiche 09 demande un détecteur gelé et un réentraînement sur domaine restauré. Son libellé ne précise pas que chaque variante doit faire l’objet d’un réentraînement. Le périmètre réduit conserve les trois CycleGAN, toute la génération et V3 en P1. Le seul report concerne P2 V3, dont l’adaptation restera inconnue.

| Protocole | Domaines | Graines | Évaluations |
|---|---|---|---:|
| P1, mêmes trois poids gelés | Original, Classic, V1, V2, V3 | 42, 43, 44 | 15 |
| P2, neuf entraînements indépendants | Classic, V1, V2 | 42, 43, 44 | 9 |
| Total | 1 082 images appariées, 79 groupes, 14 classes | 12 poids | 24 |

Le paquet privé et le plan ont passé le précontrôle CPU des labels, dimensions, identifiants et empreintes. L’essai local de l’évaluateur a utilisé deux images artificielles. L’inférence du test reste à lancer sur Kaggle.

| Objet | SHA-256 |
|---|---|
| Plan | c4ecf0f4c6a3b558414c6a7bc984bef24b0ebb5e872fc512c6337f38cdf98d57 |
| ZIP privé | 82aa3aba01ebc4679443756f0c2cf7dec94158585b785474502724c114c6519a |

## Procédure Kaggle

1. Publier les scripts scripts/prepare_trashcan_final.py et scripts/evaluate_trashcan_final.py et le [notebook dédié](../../notebooks/06_final_trashcan_kaggle.ipynb). Relever le SHA Git complet avec git rev-parse HEAD.
2. Créer un dataset **privé** avec data/processed/phase_05d-private/aquavision-trashcan-final-input.zip depuis le Mac. Attacher ce dataset au notebook privé, activer le GPU et Internet. Le bloc 1 demande le SHA Git dans COMMIT et le chemin Kaggle réel dans INPUT.
3. Exécuter 1 à 3. Le bloc 3 doit afficher 24 évaluations, 1 082 images appariées, 12 checkpoints et le SHA de plan ci-dessus.
4. Si tu approuves ce SHA, le renseigner dans SHA_PLAN_APPROUVE, mettre EXECUTER_TEST à True et laisser RESUME_ZIP vide pour le premier lancement. Le bloc 4 enchaîne les évaluations. Télécharger régulièrement trashcan-resume.zip, sans supposer que le stockage Kaggle persiste. Le fichier progress.json dans Output affiche l’avancement, l’évaluation dernière et l’ETA pendant l’inférence.
5. Après interruption, attacher le ZIP de reprise comme fichier d’un dataset Kaggle privé. Si Kaggle extrait automatiquement le ZIP, le placer dans une seconde archive avant l’import. Refaire 1 à 3 avec le même commit, renseigner RESUME_ZIP et relancer 4 avec le même SHA. Le script vérifie les reçus terminés et reprend le premier run incomplet. Si l’ancienne session tourne encore, laisser son verrou intact.
6. Le bloc 5 permet de consulter les résultats et de télécharger trashcan-final-results-private.zip. Transmettre ce ZIP pour intégrer les résultats au notebook et à l’article. Garder la reprise au moins jusqu’à validation de la remise.

## Seuils et comparaisons

L’AP Ultralytics en FP32 utilise une confiance minimale de 0,001, NMS IoU 0,70 et 100 prédictions au maximum après NMS. Les métriques opératoires fixent la confiance à 0,25, l’IoU à 0,50 et un maximum de 300 prédictions. Une petite boîte a une aire native inférieure à 1 024 pixels carrés. Les métriques par classe et matrices distinguent confusions, faux positifs et faux négatifs. Les graines fournissent un écart-type d’échantillon; le bootstrap à 2 000 tirages rééchantillonne des groupes entiers avec des tirages identiques entre méthodes et graines. Les intervalles sont non ajustés pour comparaisons multiples. Les treize contrastes comparent restauration à détecteur gelé, adaptation, effet combiné et ablations. Les exemples préfixés et les cas extrêmes suivent les règles gelées. Les résultats UIEB relèvent d’une réévaluation après consultation antérieure; le test TrashCan en est indépendant.
