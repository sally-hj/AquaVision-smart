# Consignes AquaVision Smart

- Projet academique, budget supplementaire : 0 MAD.
- Implementer uniquement la phase explicitement demandee.
- Attendre mon accord avant de commencer la phase suivante.
- Expliquer les changements en francais, avec des exemples simples.
- Lire docs/protocol.md et docs/progress.md avant de travailler.
- Verifier les exigences dans la fiche originale lorsqu'elle est disponible.
- CycleGAN : entrainement depuis zero, sans poids preentraines.
- YOLO : modele separe, fine-tuning autorise.
- Figer les partitions avant entrainement et generation.
- Ne jamais utiliser le test pour choisir les hyperparametres.
- Ne jamais inventer de resultats ou declarer un test non execute comme reussi.
- Garder les chemins configurables pour Mac et Colab.
- Ne pas ajouter de donnees ou poids volumineux dans Git.
- Documenter le code reutilise, sa licence et l'assistance IA.
- Pour chaque phase, fournir une explication dans docs/phases/.
- Donner les commandes, les verifications et les limites restantes.

## Decisions de phase 0

- Developper dans VS Code sur MacBook Air M5. Controles locaux legers sur CPU. Entrainements sur GPU CUDA gratuit dans Colab. Arreter avant tout entrainement long si CUDA manque.
- Dans Colab, monter Drive et utiliser par defaut `/content/drive/MyDrive/AquaVision-smart/`. Garder les archives intactes dans `data/raw/UIEB/` et `data/raw/TrashCan/`, extraire dans le stockage temporaire et verifier l'espace avant toute copie volumineuse.
- Faire appeler les scripts du depot par les notebooks, depuis un commit GitHub identifie. Sauvegarder regulierement les checkpoints et resultats dans Drive et tester la reprise.
- Appliquer les consignes generales (p. 1–2) et la Fiche 09 (p. 12–13). Construire trainA et trainB sur des sous-ensembles UIEB disjoints. Reserver TrashCan au volet detecteur.
- Declarer le code repris et l'assistance IA dans le README. Consigner les contributions des membres, les conditions de partage des donnees et les ecarts au protocole.
