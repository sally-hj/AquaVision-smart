# AquaVision Smart

**Underwater Image Restoration and Marine Debris Detection**

A visual generative AI project at EMSI (IA & DATA). We ask whether underwater restoration helps a detector locate and classify marine debris when the model meets unseen video sequences.

[Executed presentation notebook](AquaVision_Smart_Final.ipynb) · [IEEE paper sources](report/main.tex) · [Figures and validation tables](report) · [Data and access](docs/data_submission/README.md) · [Reproduction and delivery status](docs/final_submission_checklist.md)

![AquaVision Smart pipeline, from UIEB and TrashCan through image restoration, detection and paired test evaluation](report/figures/pipeline.png)

## Project overview and contributions

- A frozen, sequence-aware data preparation workflow with duplicate review on UIEB and identical labels and frame IDs across five TrashCan domains.
- Three from-scratch CycleGAN variants and a non-learned Gray World + CLAHE baseline, with controlled architecture and training budgets across the learned variants.
- Native-resolution generation and verification of 28,848 PNGs across four restoration conditions.
- Twelve audited YOLOv8n training runs and a frozen final evaluation to isolate the input-domain change from retraining. The final TrashCan detector results are pending.

## How it works

On UIEB, each training domain uses a disjoint group of scenes. Original and improved reference images are paired for validation and test. The trained generators translate TrashCan frames at native resolution. Image and annotation identities stay fixed. On TrashCan test, P1 uses the same frozen detector per seed across all five image domains. P2 trains a separate detector for each of three restored domains and compares it with P1 on the same frame transformations.

## Datasets and splits

| Dataset | Training | Validation | Test |
|---|---:|---:|---:|
| UIEB paired records | 640; unpaired A/B use 320 images each | 100 | 150 |
| TrashCan Instance frames | 5,048 | 1,082 | 1,082 |
| TrashCan groups | 152 | 81 | 79 |

The dataset versions, 14-class mapping, annotation format and restrictions are documented in the [data card](docs/data_card.md) and [handover guide](docs/data_submission/README.md). Refer to the original [UIEB site](https://li-chongyi.github.io/proj_benchmark.html) and [TrashCan archive](https://conservancy.umn.edu/handle/11299/214865).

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

<!-- VERIFIED_RESULTS_END -->

UIEB uses 150 previously consulted test pairs. Validation YOLO runs have matched image IDs but different visual domains. High train–validation gaps, small class supports and cross-sequence variation limit generalization. The negative Mosaic and Freeze10 pilots are preserved as development evidence. The final TrashCan benchmark requires the approved test export.

## Repository map and reproduction

| Location | Contents |
|---|---|
| AquaVision_Smart_Final.ipynb | Executed overview, numerical results and figures |
| notebooks/ | Phase notebooks for data, CycleGAN, YOLO and final evaluation |
| src/aquavision/ and scripts/ | Shared implementation and command line entry points |
| configs/ and requirements/ | Pinned settings and dependency versions |
| docs/ | Protocol, progress, data card, audit and handover |
| report/ | English IEEE sources, numerical records and figures |

Clone the repository and open the main notebook from the root. To regenerate its numerical figures and article tables, install matplotlib and NumPy, then run:

    python scripts/build_submission_results.py

Open the individual technical notebooks to reproduce data preparation, training or evaluation with the documented inputs and commit IDs. Kaggle CUDA was used for official training. See the [final evaluation workflow](docs/phases/phase_05d.md) for package integrity, SHA approval and session resume. The [Overleaf instructions](report/README.md) cover report compilation.

## Data and weights

The public-facing repository contains the code, configurations and aggregate results. Original images, private visual panels, data ZIPs and weights remain in controlled storage. Use the handover guide for authorized access. Image-enhancement scores do not establish downstream utility. Previously viewed UIEB test data, a single generator seed per condition, detector overfitting and the deferred P2 V3 domain limit the claims.

## Authors, acknowledgments and attribution

Salma Ait Haji and Hayat Lakbakbi, EMSI · IA & DATA. Supervisor: Oumaima Ouderhiri. Salma Ait Haji carried out the project implementation and experiments.

The project uses the [official CycleGAN implementation](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) at the commit pinned in its configuration, with the [upstream license](third_party/cyclegan/LICENSE). The detector uses [Ultralytics YOLOv8n and COCO weights](https://github.com/ultralytics/ultralytics) under the upstream AGPL-3.0 terms. The image-quality implementation adapts UIQM from the MIT-licensed [FUnIE-GAN repository](https://github.com/xahidbuffon/FUnIE-GAN). Dataset and method references appear in the [bibliography](report/references.bib).

Generative AI assistance was used for code implementation and review, artifact analysis, and documentation. The empirical results come from recorded experiments; the submission separates measured outputs from interpretations and pending results.
