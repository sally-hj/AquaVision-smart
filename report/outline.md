# Plan de l'article IEEE

Sources prévues dans `report/` pour Overleaf, avec `main.tex`, `references.bib`, figures exportées et PDF final. Utiliser le template communiqué par l'encadrante dès réception.

1. **Titre, Abstract et mots-clés** — Question, méthode, protocole, puis principaux résultats observés.
2. **Introduction** — Dégradations sous-marines, problème de détection, objectif, hypothèse et contributions.
3. **Travaux connexes** — Comparer les travaux dans le tableau ci-dessous et expliquer la place de notre étude.
4. **Approche proposée** — Schéma d'entraînement à deux générateurs et deux discriminateurs, échanges A/B, cycles et identité, pertes V1/V2/V3, dimensions des tenseurs et paramètres du comparateur classique. En inférence, montrer le seul générateur A→B puis le détecteur YOLO séparé.
5. **Données, protocole et expérimentation** — Décrire domaines, classes, annotations, partitions, prétraitements, augmentations réellement utilisées, matériel, hyperparamètres et graines. Inclure P1/P2, contrôle des fuites et critères de sélection hors test.
6. **Résultats quantitatifs et ablation** — Tableaux issus des métriques enregistrées, comparaison original/classique/V1/V2/V3, scores par classe, rappel, moyenne et écart-type, IC 95 %, métriques UIEB. Identifier les essais incomplets.
7. **Résultats visuels** — Figures légendées avant/après et détections, exemples réussis et ratés, artefacts et grille de voisins d'entraînement.
8. **Interprétation et discussion** — Utilité applicative, décalage de domaine P1, adaptation P2, effets sur contours/couleurs, coût GPU et limites.
9. **Conclusion, limites et perspectives** — Répondre à la question à partir des résultats observés et exposer les limites.
10. **Contributions des membres et bibliographie** — Attribuer les tâches et citer les sources primaires via `references.bib`.

Pour UIEB, présenter la série officielle à 100 époques comme l’ablation à budget commun, sur 150 paires déjà consultées pendant l’évaluation préliminaire de la série de 30 époques. Décrire la sélection des poids sur validation, les IC de PSNR par groupes, les comparaisons appariées et le seuil de voisinage fixé sur validation. Présenter la série préliminaire séparément et préciser que la durée, l’architecture et le calendrier diffèrent. Insérer les tableaux et PDF générés une fois validés. Discuter la graine unique, la nature des références UIEB et les artefacts observés. [Protocole de réévaluation](../docs/phases/phase_03.md#mode-demploi-du-profil-officiel-à-100-époques)

Les résultats vérifiés et leur discussion figurent dans `sections/resultats_uieb.tex`. Cette section est à intégrer avec `\input{sections/resultats_uieb}`. Prendre les figures PNG et PDF du ZIP signé et conserver la distinction entre la qualité UIEB et l’utilité sur TrashCan. [Section UIEB](sections/resultats_uieb.tex)

Inclure `\input{sections/methodes_yolo}` pour la recette commune, le plan des contrastes et le résultat négatif du pilote Mosaic en validation. Le fort écart train–validation limite les conclusions sur l’utilité applicative. Ajouter ensuite les mesures du test, les analyses par classe et les exemples légendés après gel et vérification du plan final. Réserver une courte section aux contributions nominatives et à l’assistance IA utilisée. [Section IEEE du détecteur](sections/methodes_yolo.tex)

Le tableau P1 des trois graines présente les métriques de validation et les durées mesurées. L'analyse des courbes et des planches montre les limites du détecteur avant l'étude de la restauration. Les poids retenus et leurs empreintes sont consignés dans le guide de clôture. [Audit P1](../docs/phases/phase_05b.md#bilan-final-des-trois-graines-p1)

Pour TrashCan, décrire le gel par séquences, le pilote hors test comparant les tuiles et l’inférence native, la conservation des dimensions et des boîtes, les trois checkpoints fixés et le comparateur classique. Consigner les temps mesurés et les pics GPU après le pilote, la stratégie choisie et son motif visuel. Le rapport de phase 5 distinguera le transfert de domaine P1 et l’adaptation P2. [Guide de phase 4](../docs/phases/phase_04.md)

Le pilote a motivé le choix de l’inférence native par la réduction des raccords et une meilleure continuité du fond. La production donne 28 848 dérivés, 7,177 Go d’archives vérifiées et 44 min 30 s de transformation et d’encodage journalisés. Les métriques de détection restent à mesurer. Inclure le paragraphe des méthodes et de l’audit avec `\input{sections/methodes_trashcan}`. [Section IEEE TrashCan](sections/methodes_trashcan.tex) · [Clôture de phase 4](../docs/phases/phase_04.md#phase-4d--vérification-locale-et-clôture)

## Tableau de travail pour l'état de l'art

| Famille et travail | Problème | Méthode | Données | Évaluation | Limites à examiner | Lien avec AquaVision |
| --- | --- | --- | --- | --- | --- | --- |
| Classique — Ancuti et al., `ancuti2018color` | Dominantes et contraste sous-marin | Balance des couleurs et fusion | Images et vidéos sous-marines | Comparaisons sur images et vidéos, métriques à relever | Sensibilité aux dominantes extrêmes à examiner | Situe notre comparateur gray world + CLAHE |
| Restauration apprise — Li et al., `li2020uieb` | Évaluer la restauration sur des images réelles | Benchmark UIEB et Water-Net | 890 paires et 60 images difficiles | Étude quantitative et qualitative | Les références sont des améliorations sélectionnées | Source de nos domaines et du test de restauration |
| Traduction — Zhu et al., `zhu2017cyclegan` | Traduction sans paires alignées | Deux directions et cohérence cyclique | Jeux de traduction d'images du papier | Comparaisons quantitatives et qualitatives | Examiner les échecs sur transformations de géométrie | Architecture de référence et ablations |
| Déchets sous-marins — Hong et al., `hong2020trashcan` | Détection et segmentation de déchets | Benchmark TrashCan et références Faster R-CNN/Mask R-CNN | Images J-EDI et deux taxonomies | Détection et segmentation, détails à relever | Examiner classes rares et proximité des images vidéo | Source du volet applicatif P1/P2 |
