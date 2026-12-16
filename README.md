# AquaVision Smart

**Underwater Image Restoration and Marine Debris Detection**

A visual generative AI project at EMSI (IA & DATA). We ask whether underwater restoration helps a detector locate and classify marine debris when the model meets unseen video sequences.

[Academic notebook](presentation/AquaVision_Smart_FINAL_ACADEMIC.ipynb) · [Viewing instructions](presentation/README.md) · [Technical notebooks](notebooks/README.md) · [IEEE paper sources](report/main.tex) · [Figures and result tables](report) · [Data and access](docs/data_submission/README.md) · [Submission and reproducibility](docs/final_submission_checklist.md)

![AquaVision Smart pipeline, from UIEB and TrashCan through image restoration, detection and paired test evaluation](report/figures/pipeline.png)

## Project overview and contributions

- A frozen, sequence-aware data preparation workflow with duplicate review on UIEB and identical labels and frame IDs across five TrashCan domains.
- Three from-scratch CycleGAN variants and a non-learned Gray World + CLAHE baseline, with controlled architecture and training budgets across the learned variants.
- Native-resolution generation of 28,848 verified TrashCan restorations and 600 verified UIEB test restorations at 128 × 128.
- Twelve audited YOLOv8n training runs and a frozen final evaluation to isolate the input-domain change from retraining. The held-out benchmark covers 24 evaluations on 79 groups.

## How it works

On UIEB, each training domain uses a disjoint group of scenes. Original and improved reference images are paired for validation and test. The trained generators translate TrashCan frames at native resolution. Image and annotation identities stay fixed. On TrashCan test, P1 uses the same frozen detector per seed across all five image domains. P2 trains a separate detector for each of three restored domains and compares it with P1 on the same frame transformations.

## Datasets and splits

| Dataset | Training | Validation | Test |
|---|---:|---:|---:|
| UIEB paired records | 640; unpaired A/B use 320 images each | 100 | 150 |
| TrashCan Instance frames | 5,048 | 1,082 | 1,082 |
| TrashCan groups | 152 | 81 | 79 |

The dataset versions, 14-class mapping, annotation format and restrictions are documented in the [data card](docs/data_card.md) and [handover guide](docs/data_submission/README.md). Refer to the original [UIEB site](https://li-chongyi.github.io/proj_benchmark.html) and [Official TrashCan project page](https://irvlab.cs.umn.edu/resources/trashcan).

## Methods and experimental protocol

Classic combines Gray World and Lab CLAHE. V1 uses adversarial, cycle and identity losses. V2 adds a luminance-gradient consistency term (weight 1), and V3 adds a weak color term (weight 0.1). The official series uses 100 epochs, 32,000 steps, seed 42, batch size 1 and 128 × 128 training geometry. Each detector uses the same verified COCO initialization, seed 42, 43 or 44, batch size 16, letterboxing to 640, and 50 epochs. Validation selects the best CycleGAN by PSNR and the best YOLO by mAP50–95. Checkpoint hashes and common thresholds are locked before test inference. Final P1 includes all domains, and P2 includes Classic, V1 and V2. [Protocol and approved scope](docs/phases/phase_05d.md)

## Verified results

<!-- VERIFIED_RESULTS_START -->

| UIEB method | PSNR (dB) | SSIM | UIQM | UCIQE |
|---|---:|---:|---:|---:|
| Original | 17.735 | 0.763 | 2.775 | 0.322 |
| Classic | 16.329 | 0.818 | 3.280 | 0.308 |
| V1 | 18.750 | 0.646 | 3.428 | 0.385 |
| V2 | 19.028 | 0.702 | 3.426 | 0.374 |
| V3 | 19.222 | 0.708 | 3.470 | 0.374 |

| YOLO validation domain | mAP50–95, mean ± sample SD (%) |
|---|---:|
| original | 4.964 ± 0.805 |
| classic | 4.648 ± 0.606 |
| V1 | 5.083 ± 1.548 |
| V2 | 4.277 ± 0.817 |

| TrashCan test | mAP50 (%) | mAP50–95, mean ± SD (%) | 95% CI (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---:|---:|---:|---:|---:|---:|
| P1-original | 2.496 | 1.331 ± 0.122 | [1.061, 2.513] | 24.95 | 14.37 | 18.20 |
| P1-classic | 2.921 | 1.728 ± 0.293 | [1.235, 3.416] | 23.64 | 8.27 | 12.25 |
| P1-V1 | 1.631 | 0.909 ± 0.194 | [0.606, 1.876] | 11.71 | 5.59 | 7.56 |
| P1-V2 | 2.238 | 1.208 ± 0.292 | [0.922, 2.434] | 20.44 | 8.31 | 11.79 |
| P1-V3 | 2.058 | 1.084 ± 0.243 | [0.840, 2.136] | 20.63 | 9.41 | 12.89 |
| P2-classic | 3.604 | 1.831 ± 0.424 | [1.304, 3.747] | 24.92 | 17.60 | 20.52 |
| P2-V1 | 2.257 | 1.129 ± 0.263 | [0.932, 2.231] | 24.16 | 16.65 | 19.49 |
| P2-V2 | 2.924 | 1.465 ± 0.135 | [1.204, 3.004] | 27.21 | 17.97 | 21.44 |

<!-- VERIFIED_RESULTS_END -->

**CycleGAN did not establish a detection gain over Original.** Each frozen CycleGAN condition has lower mean mAP50–95 than P1 Original. P2 Classic has the highest mean (1.831% vs 1.331%; paired difference +0.500 points, 95% CI [−0.027, 1.566]). P2 V2 has the best F1 (21.44%) at confidence 0.25 and match IoU 0.50, with 466 of its 489 true positives in the unknown-instance class. These paired intervals are individual and unadjusted.

UIEB uses 150 previously consulted test pairs. Validation YOLO runs have matched image IDs but different visual domains. High train–validation gaps, small class supports and cross-sequence variation limit generalization. The negative Mosaic and Freeze10 pilots are preserved as development evidence. The final TrashCan benchmark follows the plan frozen before inference.

## Repository map and reproduction

| Location | Contents |
|---|---|
| [notebooks/](notebooks/README.md) | Technical workflows grouped by phase, with historical experiments in a dedicated folder |
| src/aquavision/ and scripts/ | Shared implementation and command line entry points |
| configs/ and requirements/ | Pinned settings and dependency versions |
| docs/ | Protocol, progress, data card, audit and handover |
| report/ | English IEEE sources, numerical records and figures |

The [executed academic notebook](presentation/AquaVision_Smart_FINAL_ACADEMIC.ipynb) has its results and illustrations embedded. The [viewing guide](presentation/README.md) explains how to open the saved outputs locally. The illustrated IEEE PDF and its Overleaf sources are provided separately through the authorized academic handover.

The repository includes the aggregate tables and the source of the numerical figures. To rebuild those figures locally, run these commands from the repository root.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install numpy matplotlib pandas
    python scripts/build_submission_results.py

Open the individual technical notebooks to reproduce data preparation, training or evaluation with the documented inputs and commit IDs. Their historical checkouts use the original project repository. Kaggle CUDA was used for official training. See the [final evaluation workflow](docs/phases/phase_05d.md) for package integrity, SHA approval and session resume. The [paper instructions](report/README.md) cover IEEE compilation and Overleaf. The academic paper and authorized data links are provided by the project owners once reader access is configured.

## Data and weights

This academic snapshot includes the executed presentation, reproducible code, configurations and aggregate results. The full datasets, prediction archives and weights remain in controlled storage. Use the handover guide for authorized access. Image-enhancement scores do not establish downstream utility. Previously viewed UIEB test data, a single generator seed per condition, detector overfitting and the deferred P2 V3 domain limit the claims.

## Authors, acknowledgments and attribution

Salma Ait Haji and Hayat Lakbakbi, EMSI · IA & DATA. Supervisor: Oumaima Ouderhiri. Salma Ait Haji carried out the project implementation and experiments.

The project uses the [official CycleGAN implementation](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) at the commit pinned in its configuration, with the [upstream license](third_party/cyclegan/LICENSE). The detector uses [Ultralytics YOLOv8n and COCO weights](https://github.com/ultralytics/ultralytics) under the upstream AGPL-3.0 terms. The image-quality implementation adapts UIQM from the MIT-licensed [FUnIE-GAN repository](https://github.com/xahidbuffon/FUnIE-GAN). Dataset and method references appear in the [bibliography](report/references.bib).

Generative AI assistance was used for code implementation and review, artifact analysis, and documentation. The results come from recorded experiments. An offline CPU audit recomputed AP and sequence-bootstrap intervals from the archived detections.
