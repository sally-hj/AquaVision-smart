"""Construct the presentation notebook and optionally record its CPU outputs."""

import os
from pathlib import Path
import sys

import nbformat as nb
from nbclient import NotebookClient
M,C=nb.v4.new_markdown_cell,nb.v4.new_code_cell
root=Path.cwd()
private=os.environ.get("AQUA_BUILD_PRIVATE", "1")=="1"
sections=[
("Project Overview","Underwater color attenuation and scattering hide useful cues. We test whether improving image fidelity also helps marine debris detection. We compare baseline images, a training-free transform and three controlled CycleGAN variants."),
("Global Pipeline","UIEB trains the generators. TrashCan supplies detector frames and unchanged labels. P1 applies five domains to one frozen detector per seed. P2 trains a separate detector for Classic, V1 and V2, then compares it against same-domain P1."),
("Environment and Reproducibility","Python, PyTorch, Pillow, OpenCV, scikit-image and Ultralytics 8.3.228 power the experiments. Kaggle Tesla T4 supplied training GPUs, Colab CPU supported data and image evaluation, and Apple Silicon CPU checked artifacts. Detector seeds are 42, 43 and 44; CycleGAN uses seed 42. Reproduce technical runs with pinned configurations and checkout IDs."),
("Dataset Presentation","[UIEB](https://li-chongyi.github.io/proj_benchmark.html) supplies 890 paired observations. [TrashCan Instance](https://conservancy.umn.edu/handle/11299/214865) supplies 7,212 frozen frames, 6,006 retained boxes and 14 debris classes. TrashCan source videos are credited to JAMSTEC. UIEB references represent selected enhancements."),
("Exploratory Data Analysis","TrashCan frames are either 480 × 270 or 480 × 360. Box sizes are measured in native pixels. Empty labels provide detector background examples. The class distribution changes across partitions even though the split retains complete video groups."),
("Data Preparation and Leakage Prevention","UIEB pairing uses IDs; decoded duplicate images are verified and near-duplicate decisions are grouped transitively. The training domains draw from distinct scene groups. A rare-class-aware, sequence-level split replaces conflicting official TrashCan partitions. COCO labels become normalized YOLO centers and sizes. Subpixel clipping is logged. The RGB audit found no exact train–validation duplicates or shared video IDs. UIEB HOG distances use a validation-calibrated threshold and require visual interpretation."),
("Classical Image Enhancement","Gray World corrects mean RGB channel balance with gains bounded at 0.5 and 2.0. CLAHE acts on the Lab lightness channel using clip limit 2 and an 8 × 8 tile grid. These operations preserve image geometry but may amplify contrast or shift color."),
("CycleGAN Architecture","Two width-64 ResNet-6 generators with paired downsampling and transposed-convolution upsampling blocks translate in both directions. Two PatchGAN discriminators learn to judge local patches. Cycle consistency encourages round-trip reconstruction and identity mapping limits unwanted changes within a target domain."),
("Mathematical Formulation",r"""Let $G:A\to B$ and $F:B\to A$. The objective is
$$L = L_{\mathrm{adv}}+10L_{\mathrm{cycle}}+5L_{\mathrm{id}}+\lambda_e L_{\mathrm{edge}}+\lambda_c L_{\mathrm{color}}.$$
The adversarial objective uses least squares. Cycle and identity reconstruction use mean absolute differences. The edge term compares horizontal and vertical luminance differences between each input and its translation. The color term compares each translation's centered RGB mean with that of an unpaired target-domain sample."""),
("CycleGAN Variants","| Variant | Edge weight | Color weight |\n|:--|--:|--:|\n| V1 | 0 | 0 |\n| V2 | 1 | 0 |\n| V3 | 1 | 0.1 |\n\nV2 − V1 compares the added contour loss. V3 − V2 compares the added weak color term."),
("CycleGAN Training","Each generator starts randomly and runs 32,000 steps over 100 epochs with batch size 1, 128 × 128 training geometry and Adam at 0.0002. The scheduler holds the first 50 epochs and decays linearly. Checkpoints maximize PSNR over all 100 validation pairs. The 30-epoch preliminary series also changed infrastructure and architecture, so its results cannot isolate training length."),
("UIEB Quantitative Evaluation","PSNR measures pixel-error power against the paired reference, SSIM local structure, and UIQM/UCIQE no-reference underwater appearance. The UIEB test was previously consulted. The official re-evaluation uses 150 pairs and 2,000 bootstrap resamples. The CycleGAN variants improve mean PSNR while Classic reaches the highest mean SSIM."),
("UIEB Qualitative Evaluation","The fish in 493_img_ keeps its outline but loses fine texture. The periodic pattern of V1 is less prominent in one V2 gain case at 441_img_. In 756_img_, generated water exhibits grids and boundaries soften. The HOG flags include different reefs with similar textures. The private review copy contains the original visual sheets."),
("TrashCan Image Restoration","The development pilot compared overlapping tiles with full-frame inference. Native geometry with mirror padding and trimming reduced visible seams and avoided stretching small debris. The four methods produced 28,848 images with matched original labels and frame IDs."),
("YOLOv8n Object Detection","YOLOv8n fine-tunes identical COCO weights independently for 50 epochs per run, using 640 × 640 letterbox input, batches of 16, AdamW at 0.001, warmup of three epochs, cosine scheduling and train-only horizontal flipping. The best checkpoint maximizes validation mAP50–95. mAP50 tests IoU 0.50; mAP50–95 averages IoU 0.50 to 0.95. The frozen operating metrics use confidence 0.25 and IoU 0.50."),
("YOLO Training and Generalization","A common sample of 602 train frames and all 1,082 validation frames supports FP32 gap diagnostics where available. In V2, the gap grows from 80.16 points at the best checkpoints to 96.15 points at epoch 50. In the RGB audit 93.62% of train frames have their closest neighbor within the same video; eight classes appear in at most five training videos. Small gains across different validation domains cannot identify a downstream causal effect."),
("Corrective Experiments","Mosaic (seed 42, exact epoch 25) changes FP32 validation mAP50–95 from 5.92% to 3.22%, difference −2.70 points with paired 95% CI [−5.52, +0.15]. Freeze10 (best checkpoints, seed 42) reaches 4.92%, difference −1.00 points with CI [−3.97, +0.98]. Micro recall moves from 17.00% to 12.04% and 14.47%. They are development experiments. The official recipe keeps horizontal flipping without either correction."),
("P1 — Frozen Detector Evaluation","The same validation-selected checkpoint per seed is applied to Original, Classic, V1, V2 and V3. The full matrix is 15 evaluations. Each contrast versus Original measures domain shift for a fixed detector. Original reaches 1.331% mean mAP50–95. All three frozen CycleGAN conditions have lower point estimates. V1 falls by 0.422 points, with an unadjusted paired interval below zero. The V2 and V3 intervals cross zero."),
("P2 — Retrained Detector Evaluation","Classic, V1 and V2 each train three independent detectors and evaluate matching domains, for nine evaluations. A paired difference versus same-domain P1 measures adaptation. All three point estimates increase with adaptation; each paired interval crosses zero. P2 Classic has the largest mAP50–95 estimate (1.831%). P2 V2 has the highest working-threshold precision (27.21%), recall (17.97%) and F1 (21.44%). P2 V3 was deferred before test scoring."),
("Final Benchmark and Statistical Analysis","The frozen design specifies 24 evaluations, 13 contrasts, 1,082 paired test frames and 79 groups. Two thousand bootstrap draws repeat whole sequences jointly across seeds and methods. Sample SD across seeds measures training variability. Per-class metrics and small-object recall use the frozen labels and thresholds. V2 exceeds V1 by 0.299 points in P1 (95% CI [0.164, 0.742]) and 0.336 in P2 ([0.063, 1.057]). These individual intervals do not adjust for thirteen contrasts or variation across other restoration seeds. None of the comparisons to P1 Original has a wholly positive interval."),
("Failure Analysis","Panel 02 shows two true positives for P2 V2 and no true positive in any P1 condition. Panel 05 shows a shared success. In panel 07 the frozen V1 and V2 detectors each output five unmatched wrapper boxes, whereas adapted Classic detects the annotated can. In panel 08 all eight conditions miss or misclassify both small objects. At confidence 0.25 and IoU 0.50, 466 of P2 V2's 489 pooled true positives are unknown instances. This class accounts for 509 of 907 ground-truth boxes. Named-class micro recall remains 1.93% for P2 V2. Small-object recall uses 191 native boxes with area below 1,024 px²."),
("Discussion","Color correction can reduce mean squared pixel error while smoothing local structure. Enhancements can also alter the input distribution or introduce textures. Validation shows the detector's generalization difficulty but cannot separate adaptation from restoration. The matched test separates those effects. UIEB PSNR is highest for V3, while frozen V2 scores higher in detection. Better fidelity at the pixel level may coexist with lost contours; the darker areas and periodic patterns seen in restoration panels are plausible sources of domain shift, not established causes of individual errors. The most frequent class drives fixed-threshold counts, whereas mAP gives each class equal weight."),
("Limitations and Future Work","Persistent blur and periodic artifacts, limited scene diversity, rare classes, a single restoration seed, previous UIEB test consultation, and missing P2 V3 constrain interpretation. Further work can sample more sites and future sequences and rerun the generators across seeds."),
("Conclusion","The official restoration series improves mean UIEB PSNR; V2/V3 partly recover the structural similarity lost by V1. Classical enhancement gives the largest mean SSIM. On the paired TrashCan test, CycleGAN does not establish a gain over original inputs. Adaptation raises matched-domain means but the intervals include zero. Highest observed mAP50–95 is 1.831% with Classic P2, compared with 1.331% for Original (difference +0.500 points; 95% CI [−0.027, +1.566]). The modest detector performance and class imbalance limit practical use."),
("References and Reproducibility","[CycleGAN](https://junyanz.github.io/CycleGAN/) · [Color balance and fusion](https://doi.org/10.1109/TIP.2017.2759252) · [UIEB](https://doi.org/10.1109/TIP.2019.2955241) · [TrashCan](https://arxiv.org/abs/2007.08097) · [Ultralytics](https://github.com/ultralytics/ultralytics). Rebuild the report figures with python scripts/build_submission_results.py. Inspect the [CycleGAN training implementation](src/aquavision/training/reference_cyclegan.py), [YOLO training implementation](src/aquavision/detection/training.py), [frozen test evaluator](scripts/evaluate_trashcan_final.py), and [CPU audit](scripts/audit_trashcan_final.py). See the [IEEE sources](report/main.tex), [data card](docs/data_card.md) and [evaluation guide](docs/phases/phase_05d.md).")
]
cells=[M("""# AquaVision Smart
**Underwater Image Restoration and Marine Debris Detection**

Salma Ait Haji · Hayat Lakbakbi<br>
EMSI · IA & DATA · Supervisor: Oumaima Ouderhiri

Salma Ait Haji carried out the project implementation and experiments.

## Quick Presentation Guide — 5 to 7 minutes

1. [Question and pipeline](#phase-01) · 45 s
2. [Data and leakage checks](#phase-04) · 55 s
3. [Restoration methods](#phase-07) · 65 s
4. [UIEB benchmark and examples](#phase-12) · 75 s
5. [Detector generalization and test protocols](#phase-15) · 100 s
6. [Limitations and conclusion](#phase-23) · 40 s

Kaggle produced the archived model predictions and training logs. The code below reads the verified results, computes display tables, and shows figures. An offline CPU audit recomputed AP and the paired bootstrap from the archived records. Executing this notebook does not train models or run inference. Authentic dataset panels are embedded in the academic copy.
"""),M("## Contents\n\n"+"\n".join(f"{i:02d}. [{title}](#phase-{i:02d})" for i,(title,_) in enumerate(sections,1)))]
setup="""from pathlib import Path
import json
import pandas as pd
from IPython.display import Image, display

# Every released number comes from audited run or dataset aggregates.
R = Path("report")
D = json.loads((R / "tables/verified_results.json").read_text())
T, U = D["trashcan"], D["uieb"]
test_file = R / "tables/trashcan_final.json"
TEST = json.loads(test_file.read_text())
print(f"Loaded {TEST['evaluations']} archived test evaluations; display only.")

def plot(name):
    display(Image(filename=str(R / f"figures/{name}.png")))

def private_image(name, label):
    if PRIVATE_SWITCH:
        path = Path("data/processed/phase_06-private/figures") / name
        print(label)
        display(Image(filename=str(path), width=900, embed=True))

def benchmark(protocol):
    values = pd.DataFrame(TEST["benchmark"])
    fields = ["model", "mAP50_mean", "mAP50_95_mean", "mAP50_95_sd",
              "precision_mean", "recall_mean", "f1_mean", "ci95_low", "ci95_high"]
    selected = values[values.model.str.startswith(protocol)][fields].copy()
    selected[fields[1:]] *= 100
    display(selected.round(3))
""".replace("PRIVATE_SWITCH",str(private))
code={
1:setup,
2:'plot("pipeline")',
3:'print("Restoration: 3 variants, 1 seed per variant. Detection: 4 training domains, 3 seeds each.")',
4:'''split = ["train", "val", "test"]
display(pd.DataFrame({
    "UIEB pairs": [640, 100, 150],
    "TrashCan images": [T["images"][p] for p in split],
    "TrashCan groups": [T["archive_source"]["groupes_par_partition"][p] for p in split],
    "No retained box": [T["archive_source"]["images_sans_boite_par_partition"][p] for p in split]
}, index=split))''',
5:'plot("trashcan-distribution")',
6:'''display(pd.DataFrame(U["neighbor_flags"]).T.rename(columns={"count": "HOG flags", "rate": "Rate"}))
print(f"Calibration threshold: {U['threshold']:.6f}")''',
7:'private_image("uieb-extremes-V1.png", "Classical enhancement and generators on paired cases")',
8:'plot("cyclegan-architecture")',
11:'''plot("cyclegan-training")
display(pd.DataFrame([{"Variant": k, "Best epoch": v["epoch"], "Measured hours": v["seconds"]/3600}
                      for k, v in U["run"].items()]).round(3))''',
12:'''display(pd.DataFrame({m:{k.upper():v["mean"] for k,v in row.items()}
                      for m,row in U["aggregate"].items()}).T.round(4))
display(pd.DataFrame([{"Contrast": k, "Mean PSNR change (dB)": v["psnr"]["mean"],
                      "95% low": v["psnr"]["ci"][0], "95% high": v["psnr"]["ci"][1],
                      "PSNR improved (%)": v["psnr"]["percent"]["improved"],
                      "SSIM improved (%)": v["ssim"]["percent"]["improved"]}
                     for k,v in U["comparisons"].items()]).round(3))
plot("uieb-distribution")''',
13:'''private_image("uieb-representative.png", "Six prespecified examples")
private_image("uieb-ablation-V2-V1.png", "V2–V1 PSNR extremes")
private_image("uieb-neighbors-flagged.png", "HOG neighbors flagged for review")''',
14:'''print(f'{T["sommes"]["images"]:,} images; {T["sommes"]["lots_verifies"]} verified batches; {T["sommes"]["lots_manquants"]} missing')
print(f'{T["sommes"]["archives_octets"]/1e9:.3f} GB archived; modified labels: {T["sommes"]["labels_modifies"]}')
private_image("trashcan-pilot.png", "TrashCan restoration pilot")''',
15:'plot("yolo-architecture")',
16:'''rows=pd.read_csv("report/tables/yolo_validation.csv")
ap="metrics/mAP50-95(B)"
display(rows.groupby("condition", sort=False)[["metrics/mAP50(B)",ap,"metrics/precision(B)",
    "metrics/recall(B)","best_epoch","seconds_train_val"]].agg(["mean","std"]).round(3))
display(rows[["condition","seed","best_epoch",ap,"train_val_gap_best_points",
    "train_val_gap_last_points","peak_reserved_gib"]].round(3))
plot("yolo-validation")
plot("generalisation")''',
17:'''display(pd.DataFrame([("Mosaic",25,5.92,3.22,12.04),("Freeze10",15,5.92,4.92,14.47)],
    columns=["Pilot","Checkpoint epoch","Reference mAP50–95 (%)",
             "Pilot mAP50–95 (%)","Pilot micro recall (%)"]))''',
18:'plot("p1-p2-design")\nbenchmark("P1")',
19:'benchmark("P2")\nplot("test-adaptation")',
20:'''
plot("draw-final")
plot("test-contrasts")
plot("test-per-class")
paired = pd.DataFrame(TEST["contrasts"])
delta_cols = ["delta_map50_95", "sd_seed_delta", "ci95_low", "ci95_high"]
paired[delta_cols] *= 100
display(paired.round(3).rename(columns={"delta_map50_95":"delta (points)"}))
class_rows = pd.DataFrame(TEST["per_class"])
class_rows["condition"] = class_rows["run"].str.rsplit("-s", n=1).str[0]
for key in ("ap50_95", "recall"):
    class_rows[key] = 100 * pd.to_numeric(class_rows[key])
# The table uses a mean across the same three seeds for every category.
class_table = class_rows.pivot_table(index="name", columns="condition", values=["ap50_95", "recall"])
display(class_table.round(2))
''',
21:'''
plot("test-confusion")
plot("test-small-recall")
breakdown = pd.DataFrame(TEST["class_breakdown"])
breakdown[["unknown_tp_share", "named_recall"]] *= 100
display(breakdown.round(2).rename(columns={"unknown_tp_share":"Unknown share of TP (%)",
                                           "named_recall":"Named-class micro recall (%)"}))
# These captions refer to the frozen sample and seed 42 in every condition.
cases = [
    "Prespecified: one object missed by every model",
    "Prespecified: adapted V2 correctly localizes two unknown instances",
    "Prespecified: a right-edge object is missed by every model",
    "Prespecified: a small wrapper is missed or confused",
    "Common success on the annotated unknown object",
    "Four objects; P1 V1 misses them and P2 V2 recovers one",
    "Multiple false positives for frozen V1 and V2; adapted Classic detects the can",
    "Two small objects, neither correctly detected",
]
if PRIVATE_SWITCH:
    for i, label in enumerate(cases, 1):
        private_image(f"test-case-{i:02d}.jpg", f"Case {i:02d} — {label}")
else:
    display(pd.DataFrame({"Case": range(1,9), "Observed result": cases}))
'''.replace("PRIVATE_SWITCH",str(private)),
24:'''
# These are the two comparisons that separate restoration from adaptation.
picked = paired[paired["second"].eq("P1-original") | (
    paired["first"].str.startswith("P2-") &
    paired["first"].str[3:].eq(paired["second"].str[3:])
)]
display(picked[["first","second","delta_map50_95","ci95_low","ci95_high"]].round(3))
'''
}
if private:
    code[4] += '''
private_image("datasets-authentic.jpg", "UIEB source and paired reference, and real TrashCan frames")
private_image("trashcan-class-examples.jpg", "One annotated training frame per retained class")
'''
    code[6] += '''
private_image("trashcan-pilot-boxes.png", "Conversion check using the pilot's archived YOLO labels")
private_image("trashcan-letterbox.jpg", "Native boxes and the 640 × 640 input geometry")
private_image("uieb-neighbors-flagged.png", "Archived HOG visual review")
'''
    code[13] += '''
private_image("uieb-ablation-V3-V2.png", "V3–V2 color-loss ablation, archived PSNR extremes")
for method in ("classic", "V2", "V3"):
    private_image(f"uieb-extremes-{method}.png", f"{method}: strongest and weakest archived PSNR changes")

# Report the recorded per-image metrics for the same representative UIEB frames.
visual_root = Path("data/processed/phase_06-private/figures")
selection = json.loads((visual_root / "uieb-figure_selection.json").read_text())
score_rows = pd.read_csv(visual_root / "uieb-scores.csv", dtype={"id": str})
representatives = score_rows[score_rows["id"].isin(selection["representative_ids"])]
display(representatives.pivot(index="id", columns="method",
                             values=["psnr", "ssim", "uiqm", "uciqe"]).round(3))
'''
    code[14] += '''
private_image("trashcan-restoration-authentic.jpg", "Two matched native TrashCan outputs, Original / Classic / V1 / V2 / V3")
for model in ("V1", "V2", "V3"):
    private_image(f"trashcan-pilot-geometry-{model.lower()}.png", f"{model}: archived tile versus native pilot")
'''
    code[16] += '''
private_image("v2-visuels-3.jpg", "Archived validation ground truth and three independently trained V2 detectors")
'''
    code[17] += '''
private_image("mosaic-example.jpg", "Archived Mosaic validation comparison")
private_image("freeze10-example.jpg", "Archived Freeze10 validation predictions")
'''
    supplements = {
        4: "The UIEB samples come from the frozen validation inputs. TrashCan class examples show the saved normalized YOLO annotations projected back onto the original frames. Sources: Li et al. (UIEB), Hong et al. (TrashCan), and JAMSTEC/J-EDI (original TrashCan imagery).",
        6: "The letterbox illustration uses an unchanged training frame and its saved annotation. Image and label coordinates receive the same scale and padding.",
        13: "The figures and per-image metrics come from the same Reference 100 evaluation. Each earned score is read directly from the archived CSV. The reference is the comparison target.",
        14: "The CycleGAN A-to-B generator produces each official restoration. Every variant was trained using two generators and two discriminators. The official output inventory is 450 CycleGAN and 150 Classic images on UIEB, plus 21,636 CycleGAN and 7,212 Classic images on TrashCan. This totals 29,448 restored images, including 7,362 Classic outputs. The 300 original and reference PNGs in the UIEB test export are additional.",
        21: "Cases 01–04 were prespecified. Cases 05–08 illustrate a success, omissions, false positives and misses on small objects under the frozen selection rule. All panels show seed 42 at the fixed threshold. Cyan is ground truth, green is a correct match, orange is a class error, and pink is an unmatched prediction.",
    }
else:
    supplements = {}
for i,(title,body) in enumerate(sections,1):
    if i in supplements:
        body += "\n\n" + supplements[i]
    cells.append(M(f'<a id="phase-{i:02d}"></a>\n\n## {i:02d}. {title}\n\n{body}'))
    if i in code:
        cells.append(C(code[i]))
notebook=nb.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}})
delivery = root / "data/processed/phase_06-private/delivery"
target = delivery / ("AquaVision_Smart_FINAL_ACADEMIC.ipynb"
                     if private else "AquaVision_Smart_Final-public.ipynb")
if "--execute" in sys.argv:
    NotebookClient(notebook, kernel_name="python3", timeout=120,
                   resources={"metadata":{"path":str(root)}}).execute()
nb.validate(notebook)
target.parent.mkdir(parents=True, exist_ok=True)
nb.write(notebook,target)
