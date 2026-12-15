# Phase 5C · Détecteurs P2 sur les quatre restaurations

Les trois détecteurs P1 ont passé la [vérification de clôture](phase_05b.md#bilan-final-des-trois-graines-p1). Les runs Classic et V1 ont terminé leurs 50 époques et leurs meilleurs poids sont vérifiés. [Bilan Classic](phase_05c_classic.md) · [Bilan V1](phase_05c_v1.md)

Pour V2, garder le commit d’exécution de Classic et V1 `4f026014c7e81733c265dac99d4b7114c3b2024b` et rattacher `aquavision-trashcan-p2-v2`. En cellule 1, mettre `CONDITION = "V2"` et `SOURCE = Path("/kaggle/input/datasets/salmaaithaji/aquavision-trashcan-p2-v2")`, ou le chemin réel de l’entrée affichée sur Kaggle. Garder les trois graines et la série 01. En cellule 7, utiliser `CONDITION_DIAGNOSTIC = "V2"`. Le contrôle local du paquet V2 confirme les mêmes identifiants, groupes, dimensions et labels que V1 dans les deux partitions de développement. L’[audit de développement](phase_05b_audit_trashcan.md) et les pilotes Mosaic et Freeze10 motivent la conservation de la recette officielle.

Le témoin original est partagé avec P1. Pour chaque domaine restauré, trois instances YOLOv8n repartent du même fichier COCO et d’un optimiseur neuf, aux graines 42, 43 et 44. Les 12 runs utilisent la recette P1 épinglée. Chaque modèle voit les 5 048 images du train et les 1 082 images de validation de son domaine. Les mêmes identifiants, labels et séquences servent dans les cinq conditions. Le choix de `best.pt` suit la mAP50–95 sur la validation du domaine, avec la première époque en cas d’égalité.

## Transférer du Mac vers Kaggle

Les images restaurées assemblées précédemment ont été retrouvées sous `/private/tmp/aquavision-phase05-assembly/`. Les ZIP prêts à téléverser sont dans [data/processed/phase_05c-kaggle](../../data/processed/phase_05c-kaggle/), exclus de Git. Ce sont des paquets de train et validation. Ils contiennent les PNG natifs, les labels, le YAML, le manifeste de développement, les métadonnées du gel et un README. Les archives test restent sur le Mac jusqu’au gel du plan d’évaluation.

| Méthode | ZIP à importer | Nom conseillé du dataset Kaggle privé |
| --- | --- | --- |
| Gray World + CLAHE | `trashcan-p2-classic-developpement.zip` | `aquavision-trashcan-p2-classic` |
| V1 | `trashcan-p2-V1-developpement.zip` | `aquavision-trashcan-p2-v1` |
| V2 | `trashcan-p2-V2-developpement.zip` | `aquavision-trashcan-p2-v2` |
| V3 | `trashcan-p2-V3-developpement.zip` | `aquavision-trashcan-p2-v3` |

Les ZIP font environ 1,19, 1,69, 1,60 et 1,61 Go respectivement. Leurs empreintes externes sont dans les fichiers `.zip.sha256`. Pour chaque méthode, créer un dataset **privé** dans Kaggle et téléverser le ZIP correspondant directement depuis le Mac. Rattacher un seul domaine par notebook. Kaggle peut exposer le ZIP ou son contenu décompressé. Le notebook accepte les deux. Le dataset initial et les dérivés restent soumis aux conditions TrashCan. Créditer les auteurs et JAMSTEC dans les livrables. [Datasets Kaggle](https://www.kaggle.com/docs/datasets) · [Conditions TrashCan et modalités de remise](../deliverables.md)

Si les ZIP doivent être reconstruits, cette commande réutilise l’assemblage disponible ou repart des archives de train et validation de phase 4. Le script se fonde sur le manifeste 4D vérifié par SHA et contrôle les octets avant de publier chaque ZIP.

```sh
cd "$HOME/MyProjects/AquaVision-smart"
for methode in classic V1 V2 V3
do
  PYTHONPATH=src .venv/bin/python scripts/package_yolo_p2.py \
    --method "$methode" --data "$HOME/Documents/AquaVision-Data" \
    --source "$HOME/Downloads/trashcan-fige-complet.zip" \
    --report-dir data/processed/phase_04d-84d8b81d \
    --assembly /private/tmp/aquavision-phase05-assembly \
    --output data/processed/phase_05c-kaggle || break
done
```

## Lancer et reprendre

Importer [05c_yolo_p2_kaggle.ipynb](../../notebooks/05c_yolo_p2_kaggle.ipynb) dans un espace privé, activer une T4 et Internet. En cellule 1, coller le commit publié, garder `GRAINES = [42, 43, 44]` et `SERIE = "01"`. Choisir `CONDITION = "classic"`, `"V1"`, `"V2"` ou `"V3"`, et affecter à `SOURCE` le chemin exact de l’entrée correspondante affichée dans Kaggle. Exécuter les cellules 1 à 3, puis la 4 avec `REPRISE = {}` pour un lancement neuf. En cellule 5, saisir `APPROBATION = "AUTORISER_PHASE_5B"` et exécuter. La cellule 6 liste les exports finaux vérifiés. La validation commence après vérification des images et labels du domaine.

Le suivi et la reprise utilisent [la même procédure que P1](phase_05b.md#suite-officielle-sur-kaggle--graines-43-et-44). Les ZIP sont dans `/kaggle/working/aquavision-phase05-officielle/exports/<condition>/`. Télécharger les jalons et leurs SHA-256 sur le Mac pendant chaque session. Pour libérer une session entre méthodes, vérifier la présence locale des trois ZIP finaux, de leurs SHA, des rapports de contrôle et des journaux avant de l’arrêter.

La cellule 5 lance les graines 42, 43 puis 44. Le contrôleur vérifie le ZIP et les poids de chaque graine avant de passer à la suivante. Le verrou de série protège les lancements dans le même espace `/kaggle/working` et le trainer protège chaque run. Maintenir une seule session d’entraînement active par série. Dans Output, ouvrir `aquavision-phase05-officielle/progression-<condition>-01.json` pour le pourcentage des 150 époques, le numéro de graine, l’époque, la phase et le temps restant estimé pour les époques. Les exports et l’inférence du diagnostic ajoutent du temps. La cellule 7 lit l’état indépendamment de la cellule de lancement lorsque le noyau est disponible.

Dans la même session, réexécuter la cellule 5 après arrêt confirmé avec `REPRISE = {}`. Après perte de session, rattacher les ZIP finaux déjà terminés et le dernier jalon du run interrompu. Garder le même commit, les mêmes graines et la même série. En cellule 4, indiquer les chemins et SHA, par exemple `REPRISE = {42: ("/kaggle/input/.../official-classic-s42-01-epoque-050.zip", "<SHA>"), 43: ("/kaggle/input/.../official-classic-s43-01-epoque-020.zip", "<SHA>")}`. La cellule 5 vérifie et saute l’entraînement 42, restaure 43 et démarre 44 après vérification de 43. Les ZIP non téléchargés restent dépendants de la session Kaggle. La provenance de reprise exige le même environnement logiciel et matériel.

La cellule 6 regroupe les trois scores, les courbes, les panneaux fixes, les rapports `generalisation.json` et les liens des ZIP finaux. Les résultats légers se trouvent sous `bilans/official-<condition>-s<graine>-01/`. Télécharger ces rapports, les trois ZIP finaux avec leurs SHA et les fichiers de contrôle en fin de session.

## Suivi commun du surapprentissage

Pour chaque graine, appliquer le même évaluateur Ultralytics 8.3.228 en FP32 aux poids EMA de `best.pt` et `last.pt`. Les deux passages couvrent séparément les **602 originaux du train sélectionnés par groupe** (au plus quatre vues dans chacun des 152 groupes, graine 42) et les **1 082 images de validation** (81 groupes). Pour P2, utiliser exactement les mêmes identifiants dans la restauration correspondante. Les seuils AP sont ceux du protocole. Le diagnostic mesure mAP50–95, mAP50, précision et rappel, ainsi que les écarts de mAP50–95 train moins validation et validation dernière moins meilleure époque. Les courbes natives d’entraînement restent archivées. Les mesures FP32 décrivent la généralisation et servent à l’analyse, tandis que la mAP50–95 de validation native a déjà sélectionné le poids.

Le notebook exécute ce diagnostic en GPU FP32 sur chaque run P2 après contrôle du ZIP. Le même script peut traiter les trois références P1 sans réentraînement. Pour les comparer aux diagnostics P2, utiliser un environnement Kaggle GPU identique et répéter la commande pour chaque ZIP final original, avec son SHA-256. Le script peut aussi servir sur CPU en indiquant `--device cpu`, avec l’appareil consigné dans le résultat.

```sh
PYTHONPATH=src python scripts/audit_yolo_generalization.py \
  --archive /chemin/official-original-s42-01-epoque-050.zip \
  --sha256 4a3fbb3caa37eea43d60b61c783271ae427b1f17aa3242cbc9a4c40623b4a4de \
  --source /chemin/trashcan-fige-complet.zip --work /chemin/dev-original \
  --output /chemin/generalisation-original-s42.json --device 0
```

## Évaluation finale à préparer après entraînement

Avant tout accès aux images ou labels du test TrashCan, figer et signer par SHA-256 le plan qui associe les 15 meilleurs checkpoints au manifeste, à la recette et aux seuils ci-dessous. Conserver les SHA de chaque poids et de chaque paquet de test. Les notebooks actuels entraînent et valident les détecteurs. Le lancement du test relèvera d’un notebook distinct.

| Contraste sur les mêmes 1 082 identifiants de test | Interprétation |
| --- | --- |
| P1 restauré − P1 original | Effet de la restauration sur un détecteur gelé, y compris le décalage de domaine |
| P2 restauré − P1 restauré, pour chaque méthode | Effet du réentraînement sur ce domaine, à images de test identiques |
| P2 restauré − témoin original P1 | Effet combiné de la restauration et de l’adaptation |
| V2 − V1 et V3 − V2, dans P1 et P2 | Ablation de la constance des contours puis de la régularisation des couleurs |

En P1, chaque graine réutilise **exactement le même checkpoint gelé** sur original, classique, V1, V2 et V3. En P2, chaque domaine utilise son instance indépendante, avec la même architecture. Cela donne 15 évaluations P1 et 12 évaluations P2. Mesurer mAP50–95 comme critère principal, puis mAP50, rappel et précision. Rapporter les métriques globales et par classe, ainsi que les effectifs. Pour l’AP, conserver confiance minimale 0,001, NMS 0,70 et 300 détections maximum. Pour les erreurs opérationnelles, fixer confiance 0,25 et IoU 0,50. Les valeurs sont dans `configs/phase_05.json`.

Rapporter moyenne et écart-type sur les trois graines. Pour les IC à 95 %, tirer 2 000 échantillons de séquences avec remise à la graine 42, rejouer l’AP sur les images tirées, puis agréger par moyenne sur les trois graines. Réutiliser les mêmes tirages pour tous les domaines et les contrastes appariés. Employer un dénominateur de classes commun aux conditions d’un tirage et rapporter les absences de classes rares. Ces IC quantifient l’incertitude liée aux séquences, conditionnellement aux graines entraînées.

Décrire les erreurs avec des boîtes et identifiants appariés. Définir les petits déchets par une aire de boîte d’annotation inférieure à 1 024 px² sur l’image native. Rapporter les effectifs, le rappel et des vues natives de ces objets. Comparer le contraste objet/fond, les dominantes colorées, les trames, halos et lissages dans et autour des boîtes. Présenter des cas fixés avant lecture du test et des réussites et échecs sélectionnés par règles documentées, avec faux positifs et faux négatifs. Distinguer le décalage de domaine mesuré en P1, la part récupérée par P2 et les limites du détecteur. Le sens des écarts et leur incertitude déterminent la conclusion scientifique.

## Clôture du périmètre P2 effectué

Classic, V1 et [V2](phase_05c_v2.md) sont vérifiés pour les graines 42, 43 et 44. Les trois entraînements P2 V3 sont reportés avant scoring. Le [plan final](phase_05d.md) conserve V3 en P1 et fixe 24 évaluations.
