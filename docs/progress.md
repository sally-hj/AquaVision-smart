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

- V1 complet vérifié sur les journaux du run `full-V1-protocole-01` (commit `a86911ffe11826156e2d94d534147f54b7bee44e`). Démarrage au pas 0, 9 600 pas, 30 époques et pertes finies. Validation sur 100 paires. Meilleur PSNR moyen de 18,41 dB à l’époque 29 (pas 9 280). V2 et V3 complètes restent à exécuter.

- V2 complet vérifié sur les journaux de `full-V2-protocole-01`, au même commit et avec le même manifeste et les mêmes réglages communs que V1. Démarrage au pas 0, 9 600 pas, 30 époques, pertes finies et contours actifs. Meilleur PSNR moyen sur 100 paires de 18,22 dB à l’époque 18 (pas 5 760). V3 complète reste à exécuter.

- V3 complet vérifié sur les journaux de `full-V3-protocole-01`. Démarrage au pas 0, 9 600 pas, 30 époques, pertes finies avec contours et couleur actifs. Meilleur PSNR moyen sur 100 paires : 18,44 dB à l’époque 24 (pas 7 680). Les trois runs CycleGAN sont terminés. L’évaluation finale et la phase 3 attendent l’accord de l’utilisateur.

- Phase 2 validée par l’utilisateur. Artefacts de référence à conserver dans Drive, sous `runs/phase_02/full-{V1,V2,V3}-protocole-01/` : `best.pt`, `summary.json`, `history.json` et planches de validation. Les checkpoints sélectionnés correspondent aux pas 9 280 (V1), 5 760 (V2) et 7 680 (V3), au commit `a86911ffe11826156e2d94d534147f54b7bee44e`. Discussion du périmètre de phase 3 uniquement, sans ouverture du test.

## Phase 3 — Évaluation finale UIEB préparée

- Accord reçu pour implémenter la phase 3. Notebook et scripts prêts, configuration explicite et ouverture du test désactivée par défaut.
- Douze tests locaux réussis, dont quatre tests artificiels de phase 3. La commande finale sans autorisation explicite est rejetée.
- Calibration sur validation et évaluation des 150 paires réelles à exécuter sur Colab. Aucun score final produit. Les phases 4 et 5 attendent un accord.

[Guide de phase 3](phases/phase_03.md)

- Évaluation UIEB de phase 3 exécutée sur Colab au commit `212109bfb0f90b4f25f073f69ec5c4ec7c5ae0ba`. Six fichiers JSON reçus correspondent aux empreintes de `COMPLETE.json`. Les 900 entrées du manifeste de sortie correspondent aux 150 identifiants, références et groupes du gel et aux checkpoints attendus. Les CSV et PNG n’étaient pas disponibles localement au premier diagnostic. Le test est maintenant consulté. Aucun changement de réglage ni lancement de phase 4.

- Série complémentaire CycleGAN préparée après précision de l’encadrante : 50 époques minimales, 100 retenues par variante, 32 000 pas. Scheduler commun à taux initial fixe puis décroissance linéaire, SSIM de validation et jalons 50/100 ajoutés. Les 13 tests CPU passent, dont la reprise avec scheduler en cours d’époque. Aucun run de 100 époques lancé. Les résultats préliminaires de 30 époques sont conservés après consultation du test UIEB. Le pilote d’interpolation et la phase 4 restent reportés.

- Pilote diagnostique V2 sur la pondération des contours préparé (1 contre 2, 1 600 pas chacun, train/validation). Expérience exploratoire définie après consultation du test initial. Les configurations finales restent inchangées. Aucun pilote ni entraînement complet V2/V3 lancé.

- Adaptation du pilote V2 à Kaggle : notebook séparé, export UIEB privé train/validation et import vérifié des sauvegardes. Aucun entraînement ni publication de données déclenché.

- V1 CycleGAN de référence officielle préparée pour Kaggle (amont épinglé `2a7afba2895d52556dd5dfe07e8555ef657ced6f`, 100 époques, validation UIEB). Vérifications CPU artificielles contre le clone officiel. Aucun run de référence lancé. Résultats détaillés du pilote V2 non reçus. Phases TrashCan et YOLO en attente.

- V1 officielle `uieb-100-01` terminée sur Kaggle Tesla T4, démarrage au pas 0 et 32 000 pas en 100 époques. ZIP léger et journaux contrôlés localement. Le meilleur PSNR de validation est atteint à l’époque 37 (pas 11 840). La cellule 7 consigne le rechargement des quatre checkpoints. Les poids du ZIP complet restent à conserver en privé. Sur les 100 paires de validation, la V1 officielle obtient 19,55 dB et 0,6926 de SSIM sur RGB 8 bits, contre 19,16 dB et 0,6657 pour la V1 AquaVision entraînée sur le même budget. Le SSIM reste en dessous de celui de la brute (0,7879) et la trame reste visible. Aucun nouvel accès au test. [Bilan de la V1 officielle](phases/phase_02.md#résultat-kaggle--uieb-100-01)

- V2 officielle préparée sur le profil de la V1 avec le coefficient de contours 1. Notebook Kaggle dédié, audit des gradients et comparaison appariée sur les 100 paires de validation. Les 17 tests CPU passent, dont un contrôle de l’initialisation et des pertes communes, la reprise V2 et un essai de la comparaison sur données artificielles. Audit CPU supplémentaire à largeur 64 sur tenseurs artificiels. L’essai GPU, le run de 100 époques et l’évaluation V2 restent à exécuter par l’utilisateur. [Guide Kaggle de la V2](phases/phase_02.md#v2-officielle-avec-contrainte-de-contours)

- V2 officielle `uieb-100-v2-01` terminée après reprise au pas 25 600. Le journal atteint 32 000 pas sans trou et respecte le calendrier V1. La cellule 7 rapporte le rechargement des quatre checkpoints V2. Le contrôle local des empreintes depuis les poids reste possible avec le ZIP complet V2. Le meilleur checkpoint, à l’époque 26, atteint 19,80 dB et 0,7261 en RGB 8 bits sur validation. V2 gagne 0,2553 dB et 0,0335 en SSIM face à V1, avec 87 hausses de SSIM sur 100. Les trames et plusieurs zones sombres persistent dans les planches. [Bilan Kaggle V2](phases/phase_02.md#bilan-kaggle-de-la-v2-officielle)

- V3 officielle préparée avec la même base et le coefficient de couleur 0,1. Nouveau notebook Kaggle, audit des gradients colorimétriques et comparaison V1/V2/V3 sur validation. Les 18 tests locaux passent. Exécution GPU en attente. [Préparation V3](phases/phase_02.md#préparer-v3-sur-la-même-base-officielle)

### Clôture de la phase 2 pour la série officielle

- V3 terminée sur Kaggle après reprise au pas 15 840. Le journal confirme 32 000 pas, 100 validations et le calendrier commun. La cellule 7 a rechargé les quatre checkpoints V3 et ses empreintes concordent avec le ZIP léger. Les quatre poids V2 ont aussi été contrôlés localement. Les octets des poids V3 seront revérifiés depuis le ZIP complet au démarrage de la réévaluation.
- Meilleurs checkpoints sélectionnés sur validation pour V1, V2, V3 aux pas 11 840, 8 320 et 8 000. Sur les mêmes 100 paires, V3 donne 19,7252 dB et 0,7266 en RGB 8 bits. Face à V2, écart de −0,0764 dB et +0,00051 de SSIM. Les gains de teinte sont locaux et les artefacts persistent. [Bilan de la série officielle](phases/phase_02.md#bilan-v3-et-clôture-de-la-série-officielle)
- **Phase 2 clôturée le 12 décembre 2026.** La réévaluation des variantes officielles attend l’accord de l’utilisateur. Le résultat préliminaire sur le test est conservé, sans nouvelle ouverture du test ni expérience lancée. [Proposition de phase 3](phases/phase_03.md#proposition-de-réévaluation-de-la-série-officielle)

### Phase 3 · Réévaluation de la série officielle

- Implémentation autorisée. Le nouveau notebook Colab CPU contrôle les poids V1/V2/V3 sélectionnés sur validation et prépare un plan avant accès aux images du test. Les archives de la série de 30 époques restent conservées.
- 21 tests locaux réussis et rechargement CPU du vrai meilleur checkpoint V2 effectué. Le parcours artificiel de bout en bout a vérifié les 900 PNG, les 750 lignes de scores et les deux ZIP. Préparation réelle du plan dans Colab et validation explicite de son SHA attendues. Aucune réévaluation réelle et aucun entraînement lancé. [Mode d’emploi de la réévaluation](phases/phase_03.md#mode-demploi-du-profil-officiel-à-100-époques)

- Réévaluation officielle exécutée sur Colab CPU. Les 26 artefacts signés du ZIP léger, les 150 identifiants, les 750 scores et les empreintes des trois meilleurs poids ont été recoupés. Moyennes, écarts et IC reproduits. V3 atteint 19,222 dB et 0,7080 de SSIM. Le classique obtient le meilleur SSIM moyen, 0,8183. Les trames et les pertes de détails persistent. [Bilan et clôture de phase 3](phases/phase_03.md#résultats-de-la-réévaluation-officielle-et-clôture)
- **Phase 3 clôturée.** Le résultat historique reste archivé et la nouvelle série est identifiée comme réévaluation après consultation antérieure. Section IEEE rédigée. La [proposition de phase 4](phases/phase_04.md) attend l’accord de l’utilisateur. Aucune génération TrashCan ni expérience YOLO n’a été lancée.

## Phase 4 — Restauration de TrashCan terminée

- Accord reçu pour implémenter le pipeline avec 5,69 Go libres dans Drive. Transfert minimal par Colab CPU temporaire, pilote Kaggle GPU et ZIP indépendants par méthode et partition.
- Les 25 tests locaux passent. Un pilote et un transfert artificiels ont vérifié 28 sorties à partir de quatre sources. Les trois vrais générateurs ont été chargés sur CPU et testés aux deux géométries avec une image artificielle de 480 × 270. Les mesures GPU, les tailles PNG réelles et le choix de stratégie attendent le pilote de 30 images. Aucun pilote réel, aucune génération complète ni entraînement YOLO n’a été lancé. [Guide de phase 4](phases/phase_04.md)

- Pilote Kaggle réel reçu et vérifié : 30 identifiants train/validation, 210 mesures et aucun échec déclaré sur Tesla T4. La comparaison des planches favorise le mode natif pour les raccords et la continuité du fond. Projection native de 7,29 Go et environ 44 min d’inférence et d’encodage pour 28 848 dérivés. Proposition `native` et P2 classique conservé, avec stockage privé hors Drive. Accord en attente avant la préparation du plan complet. [Bilan du pilote](phases/phase_04.md#résultats-du-pilote-kaggle-et-choix-proposé)

- Phase 4C. L’utilisateur a validé `native` et le P2 classique avec les trois variantes, pour 28 848 dérivés prévus. Le guide fixe le commit pilote et le SHA du rapport, précise le transfert privé des sources et ajoute un téléchargement groupé avec contrôle des lots individuels. Le plan réel reste à préparer en cellule 6 et à vérifier avant d’autoriser la cellule 7. [Mode d’emploi de la phase 4C](phases/phase_04.md#phase-4c--préparer-le-plan-de-production-validé)

- Le plan 4C est conforme. Son SHA-256, les trois poids et journaux, les 7 212 images et labels de l’archive complète et le fichier de classes ont été vérifiés. L’utilisateur a autorisé la production si le plan était conforme. La procédure Kaggle et la cellule automatisée sont prêtes. Le moteur reste au commit pilote. Aucune production réelle ni expérience YOLO n’a été lancée par l’assistant. [Validation et lancement 4C](phases/phase_04.md#plan-4c-vérifié-et-lancement-autorisé)

- L’utilisateur a produit les quatre méthodes sur Kaggle. Le 13 décembre 2026, l’audit CPU du Mac a vérifié les 12 archives groupées, les SHA des 124 lots et des trois poids, puis les 28 848 PNG natifs et leurs labels. La commande `inventory` du commit de production confirme zéro lot manquant. Les livrables privés et la section IEEE sont prêts. **Phase 4 clôturée.** [Bilan 4D](phases/phase_04.md#phase-4d--vérification-locale-et-clôture)

## Phase 5A — Essai technique clôturé

- L’utilisateur a validé le passage à la phase 5A et le budget officiel de 50 époques pour YOLOv8n. Les trois graines, les 15 entraînements et les 27 futures évaluations sont inscrits dans le plan. Le notebook technique est limité aux deux époques sur les originaux.
- Vérification CPU réelle des 6 130 couples originaux de train et validation, et des 28 848 couples dérivés assemblés depuis les 124 lots. Le SHA-256 du poids COCO épinglé a été vérifié. Un essai CPU avec images artificielles et Ultralytics 8.3.228 a sauvegardé la première époque, restauré le run à un autre emplacement, terminé la seconde et rechargé le meilleur poids pour une prédiction.
- Essai Kaggle réel terminé sur Tesla T4 après reprise à l’époque 2. ZIP final et pause, checkpoints, journaux, pertes et prédictions vérifiés. Le recalcul CPU sur les 1 082 images de validation confirme le classement en mAP50–95 des deux époques. La meilleure époque est la première à 0,01703 sur Kaggle. Les temps mesurés sont 205,424 s et 63,413 s, le pic de mémoire réservée 2,624 Go. **Lot 16 confirmé et phase 5A clôturée.** [Bilan technique](phases/phase_05.md#clôture-5a--essai-réel-sur-tesla-t4)

## Phase 5B — Graine 42 autorisée

- L’utilisateur a validé le lot 16, le protocole officiel et le passage à la graine 42. Le notebook prépare un run continu de 50 époques sur les originaux, avec export vérifié à 10, 20, 30, 40 et 50. La validation sélectionne le meilleur poids. Les six exemples couvrent six groupes et dix classes annotées.
- Les jalons, les exports, la reprise et les panneaux ont été vérifiés en CPU artificiel. Les poids finaux y sont identiques entre le run continu et le run repris. Le lancement réel revient à l’utilisateur dans Kaggle. Les graines 43 et 44 attendent la revue du premier run. Le test reste réservé à l’évaluation finale. [Guide de phase 5B](phases/phase_05b.md)

- Le run de référence graine 42 a terminé ses 50 époques. Son checkpoint de l’époque 25 obtient 5,864 % de mAP50–95 de validation sur Kaggle. L’audit confirme un fort écart train–validation et une conversion des boîtes conforme. L’utilisateur a autorisé un pilote Mosaic séparé avec pause à 25, budget planifié à 50 et comparaison appariée. Le lancement du pilote est préparé dans Kaggle. [Guide du pilote](phases/phase_05b_mosaic.md)

## Phase 5 · Suite officielle autorisée

- **Pilote Mosaic clôturé à 25.** ZIP et checkpoints contrôlés, évaluation appariée reproduite sur CPU. La mAP50–95 de validation est passée de 5,92 % à 3,22 % et le rappel micro de 17,00 % à 12,04 %. La recette initiale est retenue, sans Mosaic. Les résultats négatifs et l’analyse de surapprentissage figurent dans le rapport IEEE. Les deux ZIP et le SHA de reprise sont archivés hors Git dans `data/processed/phase_05b-mosaic-archive/`.
- **P1.** Commit du run 42 et recette vérifiés dans son ZIP final. Notebook séquentiel pour les graines 43 et 44, snapshots toutes les dix époques, SHA-256, contrôles et progression périodique disponibles. Sur quatre époques artificielles en CPU, les réseaux obtenus avec le trainer de la graine 42 et avec le nouveau suivi sont identiques bit à bit, y compris après reprise. Les deux entraînements restent à exécuter sur Kaggle.
- **P2.** Quatre assemblages précédents retrouvés. Quatre ZIP privés de développement produits et relus sur CPU. Les 24 520 couples de train et validation et les six exemples fixes concordent avec le gel. Les notebooks, la reprise et la procédure d’import Kaggle sont prêts. Les 12 entraînements restent à exécuter. [Guide P2](phases/phase_05c.md)
- **Évaluation finale.** Le plan prévoit 27 évaluations, les contrastes P1/P2 et l’analyse appariée par séquence. Le gel final des checkpoints et du plan précède l’ouverture du test. Aucun accès aux pixels ou labels du test TrashCan pendant cette étape.

### Clôture de la phase 5B · 14 décembre 2026

- Les trois ZIP officiels 42, 43 et 44 ont été restaurés et leurs SHA-256 externes et internes vérifiés. Les 150 journaux d’époque sont complets. Les meilleurs checkpoints de validation sont aux époques 25, 28 et 16. La mAP50–95 moyenne atteint **4,964 % ± 0,805 point** entre graines. Le temps cumulé d’entraînement et validation est **2 h 24 min 17 s** sur T4.
- Les courbes et les 18 panneaux ont été examinés. La perte de classification de validation remonte après les maxima de mAP et les omissions se répètent sur plusieurs scènes. Les trois `best.pt` sont identifiés par SHA-256 pour P1. [Chiffres et empreintes P1](phases/phase_05b.md#bilan-final-des-trois-graines-p1)
- La phase 5C peut commencer par classic. Les quatre entrées Kaggle privées sont disponibles d’après l’utilisateur. Les résultats P2 et le test TrashCan restent en attente. [Guide P2](phases/phase_05c.md)

### Audit complémentaire et départ de P2

- Les deux archives Audit-TrashCan et Freeze10 sont conservées hors Git. Vérification des empreintes de l’audit, des données originales de développement, des fréquences et des voisins RGB. Zéro doublon exact et zéro séquence identifiée commune. Les 4 726 voisins intra-vidéo sur 5 048 vues et la concentration de huit classes dans cinq vidéos ou moins limitent l’interprétation de l’écart de généralisation.
- Le pilote Freeze10 de graine 42 a terminé 50 époques. Le meilleur poids déclaré à 15 atteint 4,92 % de mAP50–95 FP32 en validation, contre 5,92 % pour la référence. IC apparié recalculé et rappel micro inférieur. Le bilan léger n’inclut pas les poids du pilote. Décision confirmée de garder les trois runs officiels P1 et la recette sans Mosaic ni gel supplémentaire. [Bilan complet](phases/phase_05b_audit_trashcan.md)
- P2 conserve la séquence automatisée de trois graines avec ses cinq jalons. Ajout du verrou de série, de la progression globale, des sorties groupées et du diagnostic FP32 commun sur `best.pt` et `last.pt`. Le test TrashCan et les 12 runs P2 restent réservés à l’exécution prévue. [Plan et notebook P2](phases/phase_05c.md)

### P2 Classic vérifié

- Les trois ZIP finaux de graines 42, 43 et 44 et les 150 époques concordent avec les journaux. Les `best.pt` sont aux époques 31, 18 et 20. Les six checkpoints rechargent sur CPU. Le temps T4 cumulé de train et validation est de 2 h 26 min 30 s.
- La mAP50–95 native de validation vaut 4,648 % ± 0,606 point, contre 4,964 % ± 0,805 point sur P1 Original. Écart descriptif par graine de −0,316 ± 1,022 point entre deux domaines. Le diagnostic FP32 confirme un écart train–validation de 84,35 points au meilleur checkpoint et de 95,53 points au dernier en moyenne sur Classic. [Bilan et empreintes](phases/phase_05c_classic.md)
- Classic est clôturé. Les neuf runs V1, V2 et V3 restent à exécuter, à commencer par V1 avec le même commit du notebook et la même recette. La comparaison applicative reste réservée au plan gelé. [Guide P2](phases/phase_05c.md)

### P2 V1 vérifié · 15 décembre 2026

- Les trois ZIP finaux et les SHA-256 concordent. Les 150 époques sont continues et finies. Les six checkpoints rechargent sur CPU. Les `best.pt` sont aux époques 12, 31 et 13. Temps cumulé T4 de train et validation de 2 h 29 min 33 s.
- La mAP50–95 de validation native est de 5,083 % ± 1,548 point pour V1, contre 4,964 % ± 0,805 point sur Original et 4,648 % ± 0,606 point sur Classic. La graine 43 explique le léger avantage moyen. L’écart FP32 train–validation de V1 se creuse de 73,88 à 95,16 points entre le meilleur et le dernier checkpoint. [Bilan V1 et empreintes](phases/phase_05c_v1.md)
- V1 est clôturé. Les six runs V2 et V3 restent à exécuter. Le paquet de développement V2 a été recontrôlé et le lancement utilise le même notebook et le même commit que Classic et V1. Le test TrashCan reste réservé au plan final gelé. [Guide P2](phases/phase_05c.md)

## 15 décembre 2026 — V2 et préparation de la remise

- P2 V2 clôturé après audit CPU des trois ZIP, 50 époques par graine et six poids rechargeables. Voir [l’audit V2](phases/phase_05c_v2.md).
- Les 12 détecteurs sont vérifiés. Le plan prévoit 24 évaluations. V3 reste en restauration et en P1; P2 V3 est reporté avant scoring.
- Le précontrôle CPU des 1 082 identifiants appariés et 12 poids a réussi. Le benchmark final a ensuite été exécuté et vérifié localement. Voir [Phase 5D](phases/phase_05d.md).
- Notebook de remise, sources IEEE, figures vérifiées et aide à la soutenance sont recensés dans la [checklist](final_submission_checklist.md).

## 15 décembre 2026 — Évaluation finale et remise vérifiées

- Les 24 évaluations et les 336 lignes par classe sont archivées. Empreintes des 12 checkpoints, 1 082 images appariées, 79 groupes et 907 annotations reconfirmées. Les 2 000 tirages et les treize contrastes ont été recalculés sur CPU, sans nouvelle prédiction. [Audit de phase 5D](phases/phase_05d.md#résultats-et-audit-de-clôture)
- P2 Classic obtient la meilleure mAP50–95 moyenne (1,831 %). P2 V2 obtient le meilleur F1 au seuil fixé (21,44 %). Aucune condition ne démontre un gain global sur P1 Original. Les variantes restent comparées sur les mêmes séquences.
- Notebook anglais avec sorties enregistrées, article IEEE compilé, version académique privée, métadonnées et guide oral mis à jour. Les liens externes et les droits de lecture dépendent des comptes de remise. [Checklist](final_submission_checklist.md)

## 15 décembre 2026 — Remise illustrée et archivage local

- Notebook académique exécuté avec les 25 sections et huit planches TrashCan authentiques. Article IEEE compilé en dix pages, avec les comparaisons UIEB et les images générées de TrashCan.
- Dossier de remise assemblé hors Git dans Documents. Copie vérifiée sur 15 857 fichiers inventoriés, représentant environ 10,13 Go inventaire inclus. Les 12 ZIP TrashCan et leurs 124 lots couvrent les 28 848 restaurations. Les 7 212 originaux de travail et leurs labels YOLO ont été vérifiés.
- Les sources UIEB locales couvrent 420 originaux et 420 références. Les 300 planches de validation sont archivées dans les résultats CycleGAN.

## Finalisation locale — 15 et 16 décembre 2026

- Les 900 PNG officiels UIEB ont été importés et vérifiés contre le manifeste, avec les mêmes 150 identifiants dans six conditions. Le SHA-256 du ZIP privé est `2643879a51a4ead86fa988b08a62016dba753ff21bce4b5675fb18f694f7f240`.
- Les 12 archives TrashCan de production et les 124 lots imbriqués ont été revérifiés contre leurs index. Le total est de 29 448 restaurations officielles, dont 450 UIEB CycleGAN, 21 636 TrashCan CycleGAN et 7 362 Classic.
- Le notebook de présentation et l’article IEEE illustré ont été assemblés dans AquaVision-Submission. Les notebooks de reproduction sont classés par phase. Les versions remplacées ont été déplacées vers AquaVision-Archives/2026-12-15. Voir [la note de finalisation](phases/phase_06.md).
