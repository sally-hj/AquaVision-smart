# AquaVision Smart

Projet académique sur l'effet de la restauration d'images sous-marines sur la détection de déchets.

La phase 0 couvre l'environnement et le protocole. [Guide de phase 0](docs/phases/phase_00.md) · [Protocole](docs/protocol.md) · [Avancement](docs/progress.md)

[Checklist de remise](docs/deliverables.md) · [Plan de l'article](report/outline.md)

## Provenance

Codex a assisté la rédaction du diagnostic et de la documentation de phase 0, ainsi que l'organisation de la bibliographie. Le diagnostic utilise les bibliothèques déclarées dans `requirements/phase_00.txt`. Aucun code tiers n'a été copié pour cette phase.

Le code et la documentation de préparation des données ont été rédigés avec l'assistance de Codex. La préparation utilise Pillow et rarfile, ainsi que l'outil unrar dans Colab. Aucun code de préparation tiers n'a été copié. [Guide de phase 1](docs/phases/phase_01.md)

L’implémentation CycleGAN de phase 2 a été rédigée avec l’assistance de Codex à partir de l’architecture décrite par Zhu et al., sans copie de code ni poids externes. [Guide de phase 2](docs/phases/phase_02.md)

La V1 de référence intègre les réseaux et l’optimisation du CycleGAN officiel. Le commit amont, la licence et la citation sont documentés dans [third_party/cyclegan](third_party/cyclegan/README.md). L’adaptation pour les partitions UIEB figées et la reprise a été réalisée avec l’assistance de Codex.

La V2 officielle adapte le calcul de la perte des générateurs de ce même commit pour ajouter la constance des contours. L’adaptation, les vérifications et le notebook Kaggle ont été préparés avec l’assistance de Codex. [Guide de phase 2](docs/phases/phase_02.md)

La V3 officielle réutilise la perte de couleur d’AquaVision avec cette même base CycleGAN. Le code de suivi, les contrôles CPU et le notebook Kaggle ont été préparés avec l’assistance de Codex. [Guide de phase 2](docs/phases/phase_02.md#préparer-v3-sur-la-même-base-officielle)

La réévaluation UIEB des poids officiels à 100 époques utilise un notebook Colab CPU distinct. Le code, les tests et la documentation ont été préparés avec l’assistance de Codex. Le profil reprend les métriques et les références déjà documentées. Le plan est approuvé par empreinte avant l’ouverture du test déjà consulté lors de la première série. [Mode d’emploi de phase 3](docs/phases/phase_03.md#mode-demploi-du-profil-officiel-à-100-époques)

Le pilote TrashCan compare l’inférence par tuiles et à résolution native sur 30 images de train et de validation. Le transfert Colab CPU, le notebook Kaggle GPU, la vérification et la reprise par lots ont été préparés avec l’assistance de Codex. Les entrées, sorties et poids sont conservés en privé. [Guide de phase 4](docs/phases/phase_04.md)

La génération TrashCan est terminée. La vérification locale CPU, conduite avec l’assistance de Codex, a confirmé l’intégrité de 28 848 PNG et de leurs labels dans 124 lots. Les archives et les manifestes détaillés sont privés. [Clôture de phase 4](docs/phases/phase_04.md#phase-4d--vérification-locale-et-clôture) · [Fiche de données](docs/data_card.md)

La phase 5A réutilise Ultralytics 8.3.228 et YOLOv8n préentraîné sur COCO sous AGPL-3.0. Le SHA-256 du poids public est épinglé dans la configuration. L’assemblage privé TrashCan, l’adaptation du trainer, la reprise et le notebook Kaggle ont été préparés avec l’assistance de Codex. La phase 5A couvre l’essai technique de deux époques sur les originaux. [Protocole et exécution](docs/phases/phase_05.md) · [Citation YOLOv8](https://docs.ultralytics.com/models/yolov8/#citations-and-acknowledgments)

La phase 5 officielle reprend la recette de la graine 42 et utilise le même trainer Ultralytics pour P1 et P2. Le suivi des graines, les vérifications locales, les transports privés et l’analyse du pilote Mosaic ont été préparés avec l’assistance de Codex. Les données, les sorties et les checkpoints restent privés. [Guide P1](docs/phases/phase_05b.md) · [Guide P2](docs/phases/phase_05c.md) · [Bilan Mosaic](docs/phases/phase_05b_mosaic.md)

Le suivi global P2 et la vérification des archives TrashCan et Freeze10 ont été préparés avec l’assistance de Codex. Les deux pilotes de développement et les contrôles de redondance sont documentés, avec les liens vers leurs archives privées. [Audit complémentaire](docs/phases/phase_05b_audit_trashcan.md)
