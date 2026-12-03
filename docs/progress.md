# Avancement

## Phase 0 — Environnement, protocole et remise

- Consignes générales p. 1–2 et Fiche 09 p. 12–13 lues depuis `docs/source/Fiches_Projets_IA.pdf` avec PDFKit. L’extrait local est dans `docs/source/Fiches_Projets_IA_pages_01-02_12-13.txt`.
- Protocole corrigé. Domaines UIEB disjoints, P1/P2, répétitions, bootstrap et analyses de fuite documentés. Le plan du rapport, la checklist et quatre références primaires sont en place.
- Contrôles Mac avec Python 3.12.16 et les huit bibliothèques installées. CPU par défaut. L'ancien contrôle MPS était un essai technique antérieur à la décision CPU uniquement.
- Travaux restants : dépôt GitHub et notebooks opérationnels, contrôle Colab/CUDA, inventaire et partitions, entraînements, restauration et évaluation. Aucune expérience terminée et aucune métrique expérimentale.
- Phase 0 validée par l’utilisateur.

[Guide de phase 0](phases/phase_00.md) · [Checklist](deliverables.md)


## Phase 1 — Préparation et vérification des données

- Code, configuration et notebook Colab CPU préparés. Quatre tests CPU passent sur de petits fichiers artificiels. Le test de gel simule l’extraction.
- Premier aperçu Colab exécuté sur les archives réelles : 890 paires UIEB lisibles et 7 212 images TrashCan rattachées au COCO. Gel bloqué par 3 286 boîtes dépassant les bords et 113 séquences présentes dans les deux partitions officielles. Les constats TrashCan ont été reproduits sur le ZIP local. Aucune partition réelle figée.
- Deuxième aperçu TrashCan réalisé localement sur le ZIP réel : 3 286 corrections géométriques vérifiées, planche régénérée et deux propositions comparées. L’alternative par séquences couvre les 14 classes dans les trois partitions. La politique rare_classes a été retenue avec la graine 42. La revue UIEB consigne deux rapprochements rejetés et quatre regroupements conservés. Le contrôle des pixels des sources UIEB et le nouvel aperçu complet restent à exécuter dans Colab.
- Aucun entraînement, aucune restauration et aucune génération effectués. La phase 2 attend un accord après vérification de la phase 1.

[Guide de phase 1](phases/phase_01.md) · [Fiche de données](data_card.md)
