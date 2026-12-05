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
- Deuxième aperçu TrashCan réalisé localement sur le ZIP réel : 3 286 corrections géométriques vérifiées, planche régénérée et deux propositions comparées. L’alternative par séquences couvre les 14 classes dans les trois partitions. La politique rare_classes a été retenue avec la graine 42. La revue UIEB consigne deux rapprochements rejetés et quatre regroupements conservés. Le nouvel aperçu Colab confirme les effectifs et la disjonction des groupes déclarés. Les quatre paires UIEB conservées ont des brutes aux pixels identiques. Quatre rapprochements UIEB encore sans décision traversent les partitions ou domaines et restent à examiner avant gel.
- Aucun entraînement, aucune restauration et aucune génération effectués. La phase 2 attend un accord après vérification de la phase 1.

[Guide de phase 1](phases/phase_01.md) · [Fiche de données](data_card.md)

- Revue de la planche UIEB terminée pour les quatre paires demandées. Trois nouveaux regroupements sur égalité des pixels, un rejet visuel. Recalcul local sur les manifestes précédents : un nouveau rapprochement traversant reste à examiner (`705_img_` / `828_img_`). Le nouvel aperçu complet doit être relancé dans Colab. Aucun gel.

- Audit global UIEB implémenté avant répartition. Les doublons de pixels sont confirmés et les candidats des 890 brutes sont examinés ensemble. Six tests artificiels passent. Le bilan global réel reste à produire dans Colab.

- Revue globale Colab des 890 brutes reçue : sept paires de pixels identiques. Les deux candidats restants ont été regroupés après examen de la planche. Proposition recalculée localement : 881 groupes, aucun candidat signalé sans décision. Nouvel aperçu complet à confirmer sur Colab avant gel.

### Clôture de la phase 1

- Le journal de la cellule 5 confirme l’export figé dans Drive sous `data/prepared/phase_01/fige-4e198c6dfda3f7ec53fd65b9ff3f48045a1c0a19e55eab8b9d7ea31be273dca4/`, au commit `2a4c364e019566eef83166201adb9c860b7a5287`. Le résumé indique zéro blocage.
- UIEB : 640 paires train, 100 validation, 150 test et 320 par domaine d’entraînement. TrashCan : 5 048 images train, 1 082 validation et 1 082 test. Ces partitions figées serviront de référence à la suite.
- Vérification indépendante sur les fichiers récupérés de Drive : le jeton du marqueur correspond au journal Colab et les deux SHA-256 correspondent à `FROZEN.json`. Les identifiants sont uniques et les 881 groupes UIEB et 312 groupes TrashCan restent disjoints entre partitions et domaines.
- **Phase 1 clôturée.** Aucun entraînement lancé. La phase 2 attend l’accord de l’utilisateur.

## Phase 2 — Implémentation CycleGAN et préparation de l’essai court

- Accord reçu pour mettre en place l’architecture, les trois variantes, la validation et la reprise. Code et notebook Colab disponibles.
- Contrôles CPU exécutés sur données artificielles, dont une reprise V3 identique bit à bit dans le scénario testé. Le SHA-256 UIEB approuvé a été vérifié. L’audit des images réelles de Drive sera exécuté par le notebook.
- Essais courts Colab vérifiés sur Tesla T4 : six mises à jour par variante, reprise au pas 2, pertes finies et activation correcte des termes. Projection d’environ 50 min par variante pour 9 600 pas, hors audit, validation et sauvegardes. Les entraînements complets attendent un accord. Aucune évaluation finale lancée.

[Guide de phase 2](phases/phase_02.md)

- Lancements complets autorisés et préparés, en commençant par V1. Budget commun de 9 600 pas (30 époques à lot 1). Vérification des deux checkpoints ajoutée et testée sur CPU artificiel. Aucun run complet exécuté à ce stade.
