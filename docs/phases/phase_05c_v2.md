# Phase 5C — Audit des trois runs P2 V2

Les trois ZIP et leurs empreintes, inventaires internes et diagnostics concordent. Chaque run contient 50 époques et 15 800 tentatives d’optimisation. Les trois calendriers de LR coïncident avec le témoin pour chaque époque. Les six checkpoints best/last sont rechargeables sur CPU et produisent une sortie finie de taille 1 × 18 × 8 400 sur une entrée artificielle. Même poids COCO, même recette et 14 classes. La graine 42 a repris au début de l’époque 48; les deux autres runs se terminent dans leur session enregistrée.

| Graine | Meilleure époque | mAP50 (%) | mAP50–95 (%) | Précision (%) | Rappel (%) | Train + val | VRAM réservée max |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 19 | 7,282 | 4,898 | 20,653 | 9,369 | 53 min 07 s | 2,45 Gio |
| 43 | 14 | 7,372 | 4,582 | 7,961 | 13,771 | 50 min 11 s | 2,37 Gio |
| 44 | 29 | 5,542 | 3,352 | 14,698 | 8,015 | 50 min 06 s | 2,35 Gio |
| Moyenne ± ET | 20,67 ± 7,64 | 6,732 ± 1,032 | 4,277 ± 0,817 | 14,437 ± 6,350 | 10,385 ± 3,009 | 3 068 ± 103 s | |

Le [CSV comparatif](../../report/tables/yolo_validation.csv) détaille les 12 runs, leurs six pertes à la meilleure époque, durées, VRAM et sauts AMP. Le diagnostic FP32 des 602 images train et 1 082 validations V2 donne des écarts de 79,79, 70,39 et 90,31 points aux checkpoints sélectionnés. La moyenne passe de 80,16 à 96,15 points à l’époque 50. La mAP validation FP32 baisse de 1,86 point en moyenne à la dernière époque. Pour la graine 43, la perte de classification train descend de 4,795 à 0,198; en validation elle monte de 3,881 à 4,981.

Sur les six exemples fixes, les graines produisent 6, 3 et 2 prédictions au seuil 0,25. Dans la séquence 25, elles localisent le conteneur mais le classent toutes en objet inconnu. Dans la séquence 5, le vêtement est pris pour un objet inconnu ou un sac. La branche de la séquence 182 manque dans les trois sorties. Dans la séquence 87, les boîtes couvrent des fragments d’un débris annoté comme carcasse et proposent la classe objet inconnu. Ces vues appartiennent à la validation gelée malgré le préfixe des fichiers historiques.

V2 atteint 4,277 % de mAP50–95 moyenne, en dessous de P1 Original (4,964 %), Classic (4,648 %) et V1 (5,083 %), sur leurs domaines de validation respectifs. Le résultat confirme la difficulté de généralisation du détecteur V2. Les observations de meilleure structure sur UIEB ne prédisent pas l’effet sur la détection. Le test apparié P1/P2 permettra d’estimer séparément l’effet de la restauration et celui de l’adaptation.
