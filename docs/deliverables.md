# Checklist de remise AquaVision Smart

Le PDF confirme les livrables scientifiques et techniques ci-dessous. GitHub avec notebooks, IEEE et Overleaf sont les modalités de remise communiquées par l'utilisateur.

| À remettre | Emplacement prévu | Vérification avant remise |
| --- | --- | --- |
| [ ] Lien GitHub, notebooks exécutables et expliqués | `notebooks/`, `scripts/`, `configs/`, `README.md` | Exécuter depuis un commit identifié et déclarer code repris, licences et assistance IA |
| [ ] Inventaire des données initiales, sources et partitions figées | Drive `data/raw/` pour les archives et Git `data/manifests/` pour les listes et métadonnées partageables | Vérifier versions, SHA-256, droits et disjonction des groupes |
| [x] Données TrashCan restaurées, métadonnées, README et fiche de données | 12 archives privées sur le Mac et `docs/data_card.md` | 28 848 images et labels vérifiés. Chaque ID source est lié au fichier restauré, à la variante, au checkpoint et aux paramètres |
| [ ] Modèles et reprise | Drive `checkpoints/` | Conserver V1/V2/V3 et les poids YOLO requis. Vérifier la reprise et les configurations associées |
| [ ] Résultats reproductibles, tableaux, figures et analyses | Drive `results/` et exports partageables dans `results/metrics/` et `results/figures/` | Vérifier métriques globales/par classe, graines, bootstrap, ablations, fuites, réussites, ratés et artefacts |
| [ ] Article IEEE avec sources Overleaf et PDF | `report/main.tex`, `report/references.bib`, figures et `report/AquaVision-smart.pdf` | Compiler avec le template confirmé et vérifier légendes, bibliographie et contributions des membres. [Plan](../report/outline.md) |

## Archives à importer manuellement

| Fichier officiel | Emplacement sous `Mon Drive/AquaVision-smart/` |
| --- | --- |
| [raw-890.rar](https://drive.google.com/file/d/12W_kkblc2Vryb9zHQ6BfGQ_NKUfXYk13/view) | `data/raw/UIEB/` |
| [reference-890.rar](https://drive.google.com/file/d/1cA-8CzajnVEL4feBRKdBxjEe6hwql6Z7/view) | `data/raw/UIEB/` |
| [dataset.zip — TrashCan 1.0](https://conservancy.umn.edu/server/api/core/bitstreams/fffa78cc-3abf-42b9-b019-bc15a953a8e9/content) | `data/raw/TrashCan/` |

UIEB publie aussi `challenging-60.rar`, sans références. La Fiche 09 porte sur les 890 paires, donc cette archive est facultative. La page UIEB donne les mots de passe des archives. TrashCan publie des checkpoints de référence séparés. Le projet utilise l'archive des données. [UIEB](https://li-chongyi.github.io/proj_benchmark.html) · [Notice TrashCan 1.0](https://conservancy.umn.edu/handle/11299/214865)

UIEB est réservé à l'usage académique et la source interdit sa redistribution. Conserver les archives dans Drive privé. Remettre à l'encadrante les liens officiels et l'inventaire pour les données qui ne peuvent pas être redistribuées. Confirmer les droits sur les sorties dérivées avant leur partage et convenir du mode de remise avec l'encadrante. [Conditions UIEB](https://li-chongyi.github.io/proj_benchmark.html)

`dataset.zip` contient les données originales, les deux taxonomies (Instance et Material) et leurs scripts de construction. TrashCan autorise l'usage académique et exige de créditer à la fois les auteurs et JAMSTEC, y compris dans les présentations et les jeux dérivés diffusés. Vérifier la modalité de partage des fichiers avec l'encadrante. [README officiel](https://conservancy.umn.edu/server/api/core/bitstreams/de09a58a-1cc7-4e98-ab44-1991ac82b586/content) · [Licence officielle](https://conservancy.umn.edu/server/api/core/bitstreams/7d6d9dbc-ee9f-4078-877a-19fc7037035f/content)

## Actions avant la phase 1

1. Créer dans Drive les dossiers de la table. Télécharger les trois archives officielles et les déposer intactes. Vérifier que le quota Drive permet aussi de garder les futurs résultats et checkpoints.
2. Indiquer l'URL du dépôt GitHub et vérifier qu'il sera accessible au notebook Colab. Garder archives et poids hors du dépôt.
3. Récupérer le template communiqué par l'encadrante et confirmer le mode de remise des données lorsque leur redistribution est restreinte.
4. Donner l'accord pour commencer la phase 1.

## Préparations de phase 1

Les aperçus et les données figées sont prévus sous `data/prepared/phase_01/` dans Drive. Les manifestes, les empreintes et les rapports partageables peuvent être copiés manuellement vers le dépôt. La [fiche de données](data_card.md) et le [guide Colab](phases/phase_01.md) indiquent quels fichiers récupérer.

## Réévaluation UIEB · série officielle

Placer les trois meilleurs checkpoints et leurs journaux sous `runs/phase_02_reference/`. Les résultats prévus dans `results/phase_03/uieb-reference-100-01/test/` comprennent 900 PNG, 750 lignes de scores, les tableaux et écarts appariés, les IC bootstrap, les contrôles de voisins, les planches et des graphiques PNG et PDF pour le rapport. Sous `exports/`, conserver les ZIP léger et complet en privé. Le complet contient les images. L’ancienne évaluation sur le même test reste archivée et identifiée séparément. [Mode d’emploi Colab](phases/phase_03.md#mode-demploi-du-profil-officiel-à-100-époques)

Le ZIP léger de la réévaluation a été vérifié. Le complet reste à conserver en privé pour la reproductibilité des PNG natifs. Le texte à intégrer au manuscrit est disponible dans [la section IEEE sur UIEB](../report/sections/resultats_uieb.tex). Les livrables TrashCan, dont images annotées, manifestes, README et contrôles de reprise, sont détaillés dans le [plan à valider](phases/phase_04.md).

Le pilote TrashCan doit remettre le ZIP privé du rapport Kaggle, avec la sélection, les planches, les labels superposés, les ressources et la revue visuelle. Après décision, conserver les lots sur le Mac et utiliser des datasets Kaggle privés par méthode, avec le même plan. Une fois la couverture complète, garder le manifeste global, l’inventaire, la fiche de données, le YAML YOLO et les empreintes. [Guide de phase 4](phases/phase_04.md)

Le périmètre de production approuvé prévoit les 28 848 dérivés. Archiver le plan et son SHA avec les lots. Les téléchargements groupés gardent les ZIP individuels et un index de leurs empreintes. Pour la phase 5, préparer une racine distincte par méthode qui réunit ses partitions, le YAML et les labels. [Mode d’emploi de la phase 4C](phases/phase_04.md#phase-4c--préparer-le-plan-de-production-validé)

Avant de clore 4C, vérifier 28 848 images et zéro lot manquant, puis remettre l’inventaire, la fiche du dérivé, le manifeste et les trois fichiers de plan. Utiliser les paquets de transport pour archiver sur le Mac et leurs lots intérieurs pour les reprises ou l’assemblage par méthode. [Validation et contrôle final 4C](phases/phase_04.md#plan-4c-vérifié-et-lancement-autorisé)

La vérification 4D est terminée. Le dossier privé `data/processed/phase_04d-84d8b81d/` contient l’inventaire, le manifeste, la fiche de données et le rapport de vérification. Conserver ces fichiers avec les 12 archives groupées, le ZIP source et les trois fichiers du plan. Le dossier du dépôt est exclu de Git. Présenter l’inventaire, la fiche et les chiffres agrégés pour la remise. Le partage des archives et des poids reste à traiter selon les droits des données. [Section IEEE TrashCan](../report/sections/methodes_trashcan.tex)

## Checklist de conformité · phase 5 et remise

- [x] Audit complémentaire des séquences et pilotes Mosaic et Freeze10 documentés et conservés hors Git. Les poids Freeze10 restent à joindre à l’archive légère si disponibles. [Dossier d’audit](phases/phase_05b_audit_trashcan.md)

- [x] Code source, provenance, paramètres épinglés et notebooks d’entraînement P1/P2 documentés. Publier la révision du code et conserver son SHA complet. [Guides P1](phases/phase_05b.md) et [P2](phases/phase_05c.md)
- [x] Données initiales et dérivés documentés avec manifeste, métadonnées, README, data card et empreintes. Conserver les données en privé et respecter les conditions indiquées par les sources. [Fiche de données](data_card.md)
- [x] Trois runs P1 terminés, ZIP finaux, poids, paramètres, journaux et SHA-256 vérifiés. Temps d’entraînement et validation mesuré sur T4 de 2 h 24 min 17 s. Pilote Mosaic négatif archivé. [Audit P1](phases/phase_05b.md#bilan-final-des-trois-graines-p1) · [Bilan du pilote](phases/phase_05b_mosaic.md)
- [x] Trois runs P2 Classic terminés. ZIP finaux, SHA-256, poids et diagnostics vérifiés. Temps d’entraînement et validation sur T4 de 2 h 26 min 30 s. [Bilan Classic](phases/phase_05c_classic.md)
- [x] Trois runs P2 V1 terminés. ZIP finaux, SHA-256, poids et diagnostics vérifiés. Temps d’entraînement et validation sur T4 de 2 h 29 min 33 s. [Bilan V1](phases/phase_05c_v1.md)
- [ ] Archiver les six runs P2 V2 et V3 avec leurs ZIP finaux, SHA-256, poids, paramètres et journaux. Totaliser le temps GPU réellement consommé, en distinguant l’entraînement avec validation, les essais et les évaluations.
- [ ] Signer le plan et le jeu de checkpoints avant l’évaluation TrashCan. Produire les analyses P1/P2 et par classe, les statistiques par graine et par séquence, les ablations V1/V2/V3 et les figures légendées. Documenter le test UIEB déjà consulté et la graine unique CycleGAN.
- [x] Déclarer le code réutilisé, ses versions et licences, et l’assistance IA. [Provenance du README](../README.md#provenance)
- [ ] Attribuer et faire relire les contributions réelles de chaque membre. Vérifier les licences, les crédits JAMSTEC et les modalités de remise des données restreintes.
- [ ] Intégrer les sections au projet Overleaf, vérifier bibliographie et légendes, compiler l’article IEEE et remettre son PDF et ses sources. [Plan et sections de l’article](../report/outline.md)

## Remise du 15 décembre 2026

Voir la [checklist](final_submission_checklist.md), les [règles de remise des données](data_submission/README.md), le [notebook principal](../AquaVision_Smart_Final.ipynb) et [l’article IEEE](../report/main.tex). Le benchmark final prévoit 24 évaluations; P2 V3 est reporté. Les tables de test ont été auditées et intégrées après réception de l’export. Tous les poids et les planches avec pixels des datasets sont conservés en privé.
