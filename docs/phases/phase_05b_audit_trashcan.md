# Audit complémentaire TrashCan et décision sur les pilotes

Les résultats concernent les 5 048 originaux du train et les 1 082 de validation, répartis en 152 et 81 séquences. Les deux ZIP sont conservés en privé dans `data/processed/phase_05b-audit-complementaire/`, hors Git. Le pilote Mosaic et ses poids restent archivés séparément dans `data/processed/phase_05b-mosaic-archive/`. Les trois ZIP officiels P1 restent les références du projet. [Bilan P1](phase_05b.md#bilan-final-des-trois-graines-p1)

| Archive | SHA-256 observé |
| --- | --- |
| `Audit-TrashCan.zip` | `b056f405a92bd8fe3b6ea41ebc681529bc08457a7e401c66fbbce2d478770d38` |
| `bilan-freeze10.zip` | `efb9b0e4770caefce975260633072fd184175e7968a39e3e761e42adb5e6cace` |

Les deux ZIP passent le contrôle CRC. Les 29 fichiers indexés dans le ZIP d’audit concordent avec `SHA256SUMS.txt`. L’audit inclus dans le ZIP Freeze10 recopie les résultats du premier audit pour les fichiers communs. Son `ok.json` pointe vers une version du script adaptée au dossier Kaggle. Les deux empreintes de script concordent avec leurs fichiers respectifs et le SHA du manifeste est identique.

## Séquences, redondance et classes

- La comparaison des identifiants, vidéos, groupes, SHA-256 des JPEG et pixels RGB décodés confirme **zéro doublon exact et zéro vidéo commune identifiée** entre les partitions de développement. Le contrôle perceptuel compare 5 461 936 paires. Il signale 102 074 candidats suivant ses seuils de hachage global ou recadré. Une sélection de 132 paires est illustrée sur cinq planches. Elle montre des proximités de fonds et d’éclairage, dont des objets différents sur des fonds comparables. Le taux de candidats mesure la sensibilité du filtre. L’identité des sites, des missions et les doublons transformés restent hors de portée de ce contrôle.
- Sur des vignettes RGB centrales de 32 × 16, **4 726 des 5 048 images d’entraînement** ont leur plus proche voisin dans la même vidéo après exclusion de l’image elle-même. Le recalcul confirme 93,62 %. Dans le CSV de l’audit, **88,82 %** des vues annotées ont une classe commune avec leur voisin lorsque la même vidéo est autorisée, **21,04 %** quand elle est exclue. Pour la validation vers le train, cette proportion vaut **25,19 %**. De très faibles écarts de classement apparaissent au recalcul en virgule flottante et la proportion sans exclusion vidéo varie de 88,82 % à 88,84 %. Ces mesures décrivent le voisinage des images et de leurs labels, avec une représentation RGB sensible au fond, au cadrage et à l’éclairage.
- Huit classes sont présentes dans cinq vidéos d’entraînement ou moins. Les 14 boîtes de `trash_cup` viennent d’une seule vidéo. `trash_bottle` compte 89 objets dans quatre vidéos. La proportion de `trash_bag` passe de **17,58 % à 10,77 %** des boîtes, celle de `trash_rope` de **0,82 % à 7,39 %**, et celle de `trash_container` de **10,67 % à 3,06 %**. La distance en variation totale des fréquences de classes vaut **0,220**, soit la moitié de la somme des différences absolues de proportions. Ce décalage coexiste avec des contextes et une visibilité différents. Les intervalles exploratoires par groupe des agrégats de luminance, de contraste et de proportion de petits objets traversent zéro.

L’écart train–validation peut donc refléter plusieurs facteurs à la fois. Le détecteur peut apprendre des indices propres à des séquences répétitives, et certaines classes ont peu de contextes distincts d’entraînement. La variation des fréquences de classe complique l’interprétation d’un score agrégé. L’audit ne quantifie pas la part causale de ces mécanismes. Le diagnostic RGB complète le contrôle de fuite et de mémorisation en espace de caractéristiques prévu par la fiche. [Consignes du professeur](../source/Fiches_Projets_IA_pages_01-02_12-13.txt)

## Freeze10 et Mosaic

Freeze10 est un pilote de graine 42, lancé sur les originaux avec un gel supplémentaire des dix premiers blocs. Le code et le journal de gel attestent 1 272 672 paramètres gelés et 1 740 906 actifs. La provenance indique la recette officielle et le changement `freeze=10`. Le CSV contient les 50 époques et des valeurs finies. Le maximum natif de mAP50–95 est de 4,922 % à l’époque 15. Le journal totalise 2 049,319 s d’entraînement et validation sur T4. Le bilan FP32 compare les meilleurs checkpoints de chaque run, aux époques 25 et 15. Le ZIP léger contient leurs empreintes déclarées. Le poids de référence est vérifié dans son ZIP officiel. Les octets des poids Freeze10 sont absents du bilan léger, ce qui limite la vérification indépendante du rechargement du pilote.

| Mesure sur validation originale, graine 42 | P1 de référence | Freeze10 |
| --- | ---: | ---: |
| mAP50–95 FP32 | 5,92 % | 4,92 % |
| mAP50 FP32 | 10,35 % | 7,18 % |
| Rappel micro à confiance 0,25 et IoU 0,50 | 17,00 % | 14,47 % |
| Vrais positifs / faux positifs / faux négatifs à ce seuil | 161 / 411 / 786 | 137 / 398 / 810 |
| mAP50–95 FP32 des mêmes 602 images du train | 90,33 % | 85,20 % |
| Écart train moins validation | 84,41 pts | 80,28 pts |

Le delta de mAP50–95 est **−1,00 point**. L’IC95 **[−3,97 ; +0,98] points** a été recalculé sur les 2 000 deltas exportés du bootstrap apparié par 81 séquences. L’IC inclut zéro et le seuil de gain de deux points est hors de l’intervalle. Les trois critères de décision échouent. L’écart train–validation diminue surtout parce que le train baisse de 5,13 points. La courbe s’achève à 3,090 % de mAP50–95 native, avec une perte de classification en validation de 4,465 contre 4,065 à la meilleure époque. Les planches montrent une branche omise, ainsi qu’un récipient et un vêtement attribués à `trash_unknown_instance`.

Le pilote [Mosaic à 0,5](phase_05b_mosaic.md) compare les deux checkpoints exacts de l’époque 25. L’écart est de **−2,70 points** de mAP50–95 (IC95 [−5,52 ; +0,15]) et le rappel micro passe de 17,00 à 12,04 %. Freeze10 compare les meilleurs checkpoints sur deux trajectoires de 50 époques. Ces deux comparaisons de développement ont chacune une seule graine et leurs règles de sélection diffèrent. La validation a servi à choisir les poids de Freeze10 et du témoin. Le choix scientifique reste l’architecture YOLOv8n et la recette officielle avec retournement horizontal, sans Mosaic ni gel supplémentaire.

## Conséquence pour P1/P2

La Fiche 09 exige le même détecteur gelé par graine dans P1 et des réentraînements indépendants de la même architecture dans P2. Les diagnostics ci-dessus documentent la sensibilité limitée du détecteur et les difficultés par séquence et par classe. Ils restent distincts des résultats applicatifs. Le test TrashCan sera réservé aux 27 évaluations du plan gelé. Le bootstrap apparié par séquence et les comparaisons par classe feront partie de l’interprétation. [Plan P2 et évaluation finale](phase_05c.md)
