# Dépendance CycleGAN officielle

Dépôt de Jun-Yan Zhu et Taesung Park. Commit épinglé : `2a7afba2895d52556dd5dfe07e8555ef657ced6f`. Le notebook clone ce commit hors de l’arborescence Git d’AquaVision. La copie du fichier LICENSE reprend les notices CycleGAN, pix2pix et DCGAN du checkout. Le code chargé pour cette expérience est CycleGAN classique. [Sources épinglées](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/tree/2a7afba2895d52556dd5dfe07e8555ef657ced6f)

Citer Jun-Yan Zhu, Taesung Park, Phillip Isola et Alexei A. Efros, *Unpaired Image-to-Image Translation Using Cycle-Consistent Adversarial Networks*, ICCV 2017. L’adaptateur et le suivi du protocole ont été développés dans AquaVision avec assistance IA. [Article](https://arxiv.org/abs/1703.10593)

Pour la V2 officielle, `src/aquavision/training/reference_cyclegan.py` adapte le calcul de `CycleGANModel.backward_G` du commit épinglé et conserve la boucle d’optimisation amont. Les notices de redistribution figurent dans [LICENSE](LICENSE).
