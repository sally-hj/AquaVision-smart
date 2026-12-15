# Soutenance AquaVision Smart · 5 à 7 minutes

Salma Ait Haji et Hayat Lakbakbi · EMSI, IA & DATA  
Encadrement par Oumaima Ouderhiri

## Parcours et texte oral

**0:00–0:30 · Question et motivation · Sections 01–02.**  
« En milieu sous-marin, une dominante de couleur et la diffusion de la lumière peuvent rendre les déchets difficiles à voir. Notre question est simple. Si on restaure l’image avant de la donner à un détecteur, est-ce qu’il reconnaît mieux les déchets ? Nous mesurons la qualité des images et les résultats de détection séparément, parce que ces deux mesures peuvent évoluer dans des directions différentes. »

**0:30–1:30 · Méthode et données · Sections 02, 04, 06 et 09.**  
« Le schéma montre deux jeux de données. Sur UIEB, nous apprenons à passer d’images dégradées vers des images de meilleure qualité. Même si UIEB fournit des paires, l’entraînement n’associe jamais une image à sa référence directe. Nous utilisons deux groupes disjoints de scènes pour les domaines A et B. Les paires servent seulement à la validation et au test. Les 640 paires du train donnent 320 images brutes dans A et 320 références d’autres scènes dans B. Sur TrashCan, nous gardons les séquences entières pour qu’un même contexte vidéo ne se retrouve pas dans plusieurs partitions. Nous conservons les 14 classes, les images de fond et les boîtes. »

**1:30–2:35 · Architecture et ablation · Sections 07 à 11.**  
« Notre méthode classique équilibre les moyennes de couleur puis améliore le contraste local. CycleGAN apprend deux traductions opposées. Chaque générateur est associé à un discriminateur qui juge de petits morceaux d’image. La cohérence de cycle demande qu’un aller-retour reconstruise l’entrée. L’identité limite les transformations superflues. V2 ajoute une pénalité quand les variations locales de luminance diffèrent entre l’entrée et sa traduction. V3 ajoute une petite pénalité sur les moyennes des couleurs. Nous partons de zéro, avec 100 époques par version, une graine commune et la même architecture. Nous choisissons les poids au meilleur PSNR de validation. »

**2:35–3:50 · Résultats UIEB · Sections 12–13.**  
« Les 150 paires de test donnent 17,74 dB pour l’original et 19,22 pour V3. Le classique a le meilleur SSIM, 0,818, alors que V3 atteint 0,708 et l’original 0,763. Un PSNR supérieur indique une erreur de pixels moyenne plus faible, alors que le SSIM regarde notamment l’organisation locale. Les planches montrent cette différence. Sur le poisson, certaines limites restent reconnaissables, mais de petits détails disparaissent. Sur certaines zones d’eau, le générateur ajoute un motif régulier qui n’existe pas dans la référence. V2 atténue parfois ce défaut. Les trois versions conservent des échecs. Cette série est une réévaluation sur un test UIEB déjà consulté lors de l’expérience préliminaire. »

**3:50–5:25 · Détection et résultats · Sections 14 à 21.**  
« Nous avons généré et vérifié 28 848 images TrashCan en conservant leurs coordonnées. En P1, chaque graine donne un détecteur figé qui voit cinq versions des mêmes 1 082 images de test. En P2, nous réentraînons un modèle par domaine, pour Classic, V1 et V2. Le contraste P2 contre P1 dans le même domaine isole l’adaptation. Les 12 entraînements utilisent YOLOv8n, 50 époques et les trois mêmes graines. Sur validation, la moyenne de mAP50–95 est 4,96 % sur Original et 4,28 % sur V2 avec détecteur adapté. Comme l’apparence des images diffère, ces chiffres restent un diagnostic de développement. Nous observons un grand écart train–validation. Voici un conteneur localisé près de sa boîte, mais classé comme objet inconnu; sur un autre exemple, aucun détecteur V2 ne détecte la branche. Mosaic et le gel des dix premiers blocs n’ont pas donné le gain attendu. Ils restent dans le rapport. »  
Si le test final est disponible, montrer le tableau P1/P2 et lire un contraste apparié avec son IC. S’il manque, annoncer explicitement le stade atteint et présenter le plan gelé.

**5:25–6:10 · Limites et conclusion · Sections 22–24.**  
« Les résultats montrent que la restauration améliore certaines métriques d’image mais peut aussi effacer des indices ou introduire de la texture. Nos 5 048 images d’entraînement ne représentent pas 5 048 scènes indépendantes; 93,62 % ont leur voisin visuel le plus proche dans la même vidéo. Le modèle apprend donc sur une diversité plus faible que ne le suggère le nombre d’images. Une seule graine CycleGAN limite l’ablation, et le réentraînement P2 V3 a été reporté. Nous rapportons des effets mesurés et leur incertitude. L’expérience permet de caractériser les avantages et les limites de la restauration dans ce cadre. »

## Questions probables et réponses courtes

| Question | Réponse |
|---|---|
| 1. Quelle est la problématique ? | Mesurer si la restauration aide la détection de déchets, indépendamment de l’apparence. |
| 2. Pourquoi ne pas entraîner CycleGAN sur TrashCan ? | UIEB fournit des scènes dégradées et améliorées utilisables en traduction non appariée. TrashCan fournit les annotations de détection. |
| 3. Pourquoi non apparié avec des paires disponibles ? | La fiche demande une traduction non appariée. Les paires sont réservées au calcul sur validation et test. |
| 4. Pourquoi deux générateurs ? | L’un apprend A vers B, l’autre apprend B vers A pour imposer la reconstruction aller-retour. |
| 5. À quoi sert PatchGAN ? | Il juge la plausibilité locale de morceaux de l’image. |
| 6. À quoi sert la perte d’identité ? | Elle limite les changements quand l’image appartient déjà au domaine cible. |
| 7. Comment agit V2 ? | Elle compare les dérivées horizontales et verticales de luminance de l’entrée et de sa traduction. |
| 8. Comment agit V3 ? | Elle rapproche des statistiques de couleurs globales de deux images du même domaine, sans alignement spatial. |
| 9. Quel est le coefficient contours ? | 1 dans V2 et V3; la régularisation couleur vaut 0,1 dans V3. |
| 10. Pourquoi comparer au classique ? | C’est une transformation sans apprentissage pour mesurer l’apport relatif des générateurs. |
| 11. Que mesure PSNR ? | La proximité de l’image à la référence selon l’erreur quadratique moyenne, en dB. |
| 12. Que mesure SSIM ? | La similarité locale de luminance, contraste et structure. |
| 13. Que signifient UIQM et UCIQE ? | Des indices d’apparence sous-marine sans référence, sensibles notamment aux couleurs et au contraste. |
| 14. Qu’est-ce qu’une fuite ? | Une information du test, ou un exemple trop voisin, influence les choix ou l’apprentissage. |
| 15. Pourquoi séparer par séquence ? | Deux frames d’une même vidéo peuvent montrer le même objet depuis des positions proches. |
| 16. À quoi sert le HOG ? | À chercher des ressemblances en espace de caractéristiques. Un drapeau demande une revue visuelle. |
| 17. Comment préserver les labels lors de la restauration ? | L’inférence native conserve la taille, enlève le padding temporaire et réutilise les octets des labels. |
| 18. À quoi sert le letterbox ? | YOLO redimensionne à rapport constant puis complète au format voulu; ses boîtes suivent la même géométrie. |
| 19. Quelle différence entre P1 et P2 ? | P1 change uniquement les images d’entrée, P2 adapte aussi le détecteur à la restauration. |
| 20. Pourquoi trois graines YOLO ? | Elles mesurent la variabilité entre initialisations stochastiques des runs et ordres d’échantillons. |
| 21. Pourquoi les poids COCO sont-ils permis ? | La restriction d’entraînement depuis zéro porte sur le générateur. Le détecteur est indépendant. |
| 22. Que mesure mAP50–95 ? | Une moyenne d’AP entre classes et seuils d’IoU de 0,50 à 0,95. |
| 23. Comment définir précision et rappel ? | Précision = vrais positifs / prédictions positives; rappel = vrais positifs / annotations positives. |
| 24. Pourquoi 2 000 tirages par séquence ? | Les frames d’une vidéo sont corrélées et le même tirage permet des contrastes appariés. |
| 25. Que traduit l’écart train–validation ? | Une performance nettement moindre sur séquences nouvelles que sur les données vues. |
| 26. Pourquoi garder les essais négatifs ? | Ils documentent les changements évalués et évitent de sélectionner uniquement les succès. |
| 27. Pourquoi P2 V3 manque ? | Le calendrier a conduit à reporter uniquement ses trois entraînements, avant test. V3 reste dans P1 et la restauration. |
| 28. Pourquoi le test UIEB n’est-il pas indépendant ? | Les mêmes images de test avaient déjà été examinées lors de la série initiale à 30 époques. |
| 29. Comment reproduire les résultats ? | Utiliser le commit, la configuration et les empreintes; les notebooks techniques appellent les scripts réutilisables. |
| 30. Que ferait-on ensuite ? | Tester davantage de scènes et de graines de restauration avant de généraliser à un autre type d’acquisition. |
