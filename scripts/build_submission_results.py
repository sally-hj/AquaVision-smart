"""Build report figures and tables from audited, non-image experimental records."""
import argparse
import csv
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LogNorm
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "report/tables"
FIGURES = ROOT / "report/figures"
NAMES = ("Original", "Classic", "V1", "V2", "V3")
COLORS = ("#102b46", "#247ba0", "#0a8a81", "#4756a1", "#8f6159")
MAP = "metrics/mAP50-95(B)"
METRICS = ("metrics/mAP50(B)", MAP, "metrics/precision(B)", "metrics/recall(B)")


def draw_pipeline():
    fig, ax = plt.subplots(figsize=(7.8, 3.2), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    groups = [
        (.13, .73, "UIEB\ntrain A / train B"), (.40, .73, "CycleGAN\nV1 / V2 / V3"),
        (.70, .73, "UIEB\npaired evaluation"), (.13, .27, "TrashCan\noriginal + labels"),
        (.40, .27, "Classic or CycleGAN\nnative geometry"), (.70, .27, "YOLOv8n\nfrozen P1 / adapted P2"),
        (.91, .27, "Paired\ntest"),
    ]
    for idx, (x, y, name) in enumerate(groups):
        width = .21 if idx < 6 else .14
        ax.add_patch(FancyBboxPatch((x-width/2, y-.105), width, .21, boxstyle="round,pad=.012",
                                   facecolor="#e8f4f6", edgecolor=COLORS[1]))
        ax.text(x, y, name, ha="center", va="center", fontsize=10)
    arrows = [((.24,.73),(.285,.73)), ((.52,.73),(.58,.73)), ((.24,.27),(.285,.27)),
              ((.52,.27),(.58,.27)), ((.81,.27),(.83,.27)), ((.40,.61),(.40,.39))]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle":"->", "color":COLORS[0], "lw":1.2})
    return fig


def draw_design(kind):
    fig, ax = plt.subplots(figsize=(7.8, 3.3), layout="constrained")
    ax.set(xlim=(0,1), ylim=(0,1))
    ax.axis("off")
    if kind == "architecture":
        rows = (
            ("A · degraded", "G · ResNet-6", "Fake B · restored", "Dᴮ · PatchGAN"),
            ("B · improved", "F · ResNet-6", "Fake A · degraded", "Dᴬ · PatchGAN"),
        )
        notes = ("Cycle A: F(G(A)) → A; cycle B: G(F(B)) → B",
                 "Identity G(B), F(A) · bidirectional luminance edges (V2/V3) · color means (V3)")
    elif kind == "detection":
        rows = (
            ("P1 · Original train", "Best on original val", "Frozen YOLO per seed", "Five test domains"),
            ("P2 · Restored train", "Best on matching val", "Independent YOLO", "Matching test domain"),
        )
        notes = ("Same 1,082 frame IDs and labels in both protocols",
                 "P1: 5 domains × 3 seeds · P2: 3 domains × 3 seeds · 24 evaluations")
    else:
        rows = (
            ("640 × 640\nletterboxed input", "Conv / C2f\nbackbone", "SPPF + multi-scale\nfeature fusion", "Anchor-free\nP3 / P4 / P5 heads"),
            ("Native boxes\nand classes", "IoU matching and\nevaluation", "Class-aware NMS\nand inverse geometry", "Box distributions\nand class scores"),
        )
        notes = ("Top row left to right. Head outputs feed the lower row, which runs right to left.",
                 "Scores and boxes are evaluated against the unchanged native annotations.")
    coords=(.13,.375,.625,.87)
    for y,row in zip((.75,.45),rows,strict=True):
        for i,(x,label) in enumerate(zip(coords,row,strict=True)):
            ax.add_patch(FancyBboxPatch((x-.104,y-.09),.208,.18,boxstyle="round,pad=.008",
                                       facecolor="#e8f4f6",edgecolor=COLORS[1]))
            ax.text(x,y,label,ha="center",va="center",fontsize=9)
            if i:
                forward = kind != "yolo" or y > .5
                ends = ((coords[i-1]+.115,y),(x-.116,y))
                start, end = ends if forward else ends[::-1]
                ax.annotate("",xy=end,xytext=start,
                            arrowprops={"arrowstyle":"->","color":COLORS[0],"lw":1.1})
    if kind == "yolo":
        ax.annotate("",xy=(coords[-1],.55),xytext=(coords[-1],.65),
                    arrowprops={"arrowstyle":"->","color":COLORS[0],"lw":1.1})
    for y,line in zip((.21,.10),notes,strict=True):
        ax.text(.5,y,line,ha="center",va="center",fontsize=9,color=COLORS[0])
    return fig


def draw_data(data):
    t = data["trashcan"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained", gridspec_kw={"width_ratios":[1.6,1]})
    classes = t["classes"]
    bins = np.arange(len(classes))
    partition = ("train","val","test")
    for i, p in enumerate(partition):
        content=t["boites_par_classe_et_partition"]
        series=[content[p][c] if p in content else content[c][p] for c in classes]
        axes[0].barh(bins+(i-1)*.24,series,.22,label=p,color=COLORS[i])
    axes[0].set(yticks=bins,yticklabels=[c.removeprefix("trash_").replace("_"," ") for c in classes],
                xlabel="Annotated objects", title="Class distribution")
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False)
    values=np.array([t["area_native"][p] for p in partition])
    for i, label in enumerate(("<32² px²","32²–96² px²","≥96² px²")):
        axes[1].bar(partition,values[:,i],bottom=values[:,:i].sum(axis=1),color=COLORS[i],label=label)
    axes[1].set(title="Box areas at native resolution", ylabel="Annotated objects")
    axes[1].legend(frameon=False)
    return fig


def draw_restoration(data):
    fig, axes = plt.subplots(2, 2, figsize=(7.8, 5.7), layout="constrained")
    for axis, field, title in zip(axes.flat, ("psnr","ssim","uiqm","uciqe"),
                                  ("PSNR (dB)","SSIM","UIQM","UCIQE"), strict=True):
        score = data["uieb"]["values"]
        parts = axis.boxplot([score[key][field] for key in ("raw","classic","V1","V2","V3")],
                             tick_labels=NAMES, patch_artist=True, widths=.55, flierprops={"markersize":2})
        for box, color in zip(parts["boxes"], COLORS, strict=True):
            box.set_facecolor(color)
            box.set_alpha(.75)
        axis.set_ylabel(title)
        axis.grid(axis="y", alpha=.22)
    return fig


def draw_cyclegan(data):
    fig, axes = plt.subplots(1, 2, figsize=(7.7, 3.4), layout="constrained")
    for name, color in zip(("V1","V2","V3"), COLORS[2:], strict=True):
        run=data["uieb"]["run"][name]
        for ax, metric, label in zip(axes, ("validation_psnr_db","validation_ssim"), ("Validation PSNR (dB)","Validation SSIM"), strict=True):
            ax.plot([r["epoch"] for r in run["curve"]],[r[metric] for r in run["curve"]],label=name,color=color,lw=1)
            row=run["curve"][run["epoch"]-1]
            ax.scatter(row["epoch"],row[metric],color=color,s=24,zorder=4)
            ax.set(xlabel="Epoch",ylabel=label)
            ax.grid(alpha=.2)
    axes[0].legend(frameon=False)
    return fig


def draw_detector(data):
    fig, axes = plt.subplots(2, 2, figsize=(8, 5), layout="constrained", sharex=True)
    for ax, (domain, entries), color in zip(axes.flat, data["yolo"].items(), COLORS[:4], strict=True):
        for run, style in zip(entries, ("-","--",":"), strict=True):
            bars=run["curves"]
            ax.plot([b["epoch"] for b in bars],[100*b[MAP] for b in bars],ls=style,color=color,label=f"Seed {run['seed']}")
            ax.scatter(run["best_epoch"],100*run["best"][MAP],color=color,s=16)
        ax.set(title=domain.capitalize() if domain in ("original","classic") else domain,ylim=(0,8))
        ax.grid(alpha=.2)
    for ax in axes[:,0]: ax.set_ylabel("Validation mAP50–95 (%)")
    for ax in axes[-1]: ax.set_xlabel("Epoch")
    axes[0,0].legend(frameon=False,fontsize=8)
    return fig


def draw_generalisation(data):
    fig, axes=plt.subplots(1,2,figsize=(8.0,3.4),layout="constrained")
    example=data["yolo"]["V2"][0]["curves"]
    for prefix, label, color in (("train","Train",COLORS[0]),("val","Validation",COLORS[2])):
        axes[0].plot([b["epoch"] for b in example],[b[prefix+"/cls_loss"] for b in example],label=label,color=color)
    axes[0].set(xlabel="Epoch",ylabel="Classification loss",title="V2, seed 42")
    axes[0].legend(frameon=False)
    for i,(domain, entries) in enumerate(((k,v) for k,v in data["yolo"].items() if k!="original")):
        for run in entries:
            axes[1].plot([i-.15,i+.15],[100*run["fp32"][x]["gap"] for x in ("best","last")],
                         marker="o",color=COLORS[i+1],alpha=.85)
    axes[1].set(xticks=[0,1,2],xticklabels=["Classic","V1","V2"],ylabel="Train − validation (points)",title="Gap grows from best to last")
    for ax in axes: ax.grid(axis="y",alpha=.2)
    return fig


def draw_final(data):
    fig, ax=plt.subplots(figsize=(7.5,3.6),layout="constrained")
    rows=data["benchmark"]
    for i,row in enumerate(rows):
        val=row["mAP50_95_mean"]
        color = COLORS[0 if row["model"].startswith("P1") else 2]
        ax.hlines(i,100*row["ci95_low"],100*row["ci95_high"],color=color,lw=1.6)
        ax.scatter(100*val,i,color=color)
    ax.set(yticks=range(len(rows)),yticklabels=[r["model"] for r in rows],xlabel="Test mAP50–95 (%)")
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.2)
    return fig


def draw_final_details(data):
    figures={}
    fig, ax=plt.subplots(figsize=(8,5.5),layout="constrained")
    rows=data["contrasts"]
    for i,r in enumerate(rows):
        v=r["delta_map50_95"]*100
        lo,hi=r["ci95_low"]*100,r["ci95_high"]*100
        ax.hlines(i,lo,hi,color=COLORS[1],lw=1.7)
        ax.scatter(v,i,color=COLORS[0])
    ax.axvline(0,color="#5d6470",ls="--")
    ax.set(yticks=range(len(rows)),yticklabels=[r["first"]+" − "+r["second"] for r in rows],xlabel="Paired mAP50–95 difference (points)")
    ax.invert_yaxis()
    figures["test-contrasts"]=fig
    categories=list(data["class_objects"])
    models=[r["model"] for r in data["benchmark"]]
    values=[]
    for model in models:
        values.append([mean(v) if (v:=[float(r["ap50_95"])*100 for r in data["per_class"] if r["name"]==category
                      and r["run"].rsplit("-s",1)[0]==model and r["ap50_95"]!=""]) else float("nan") for category in categories])
    fig, ax=plt.subplots(figsize=(8,5),layout="constrained")
    im=ax.imshow(np.asarray(values).T,aspect="auto",cmap="YlGnBu")
    ax.set(xticks=range(len(models)),xticklabels=models,yticks=range(len(categories)),
           yticklabels=[c.removeprefix("trash_").replace("_"," ") for c in categories])
    ax.tick_params(axis="x",labelrotation=35)
    fig.colorbar(im,ax=ax,label="Mean AP50–95 (%)")
    figures["test-per-class"]=fig
    fig, ax=plt.subplots(figsize=(7.4,3.1),layout="constrained")
    fields = ("recall_mean","small_recall_mean")
    items = np.array([[100*r[key] for key in fields] for r in data["benchmark"]])
    pos = np.arange(len(models))
    ax.bar(pos-.18,items[:,0],.36,color=COLORS[0],label="All 907 annotations")
    ax.bar(pos+.18,items[:,1],.36,color=COLORS[2],label="191 small annotations")
    ax.set(xticks=pos,xticklabels=models,ylabel="Mean recall (%)",title="Fixed confidence 0.25 and match IoU 0.50")
    ax.tick_params(axis="x",labelrotation=25)
    ax.legend(frameon=False,fontsize=8)
    figures["test-small-recall"]=fig
    fig, ax=plt.subplots(figsize=(6.7,2.8),layout="constrained")
    adapted = [r for r in rows if r["first"].startswith("P2-") and r["first"][3:] == r["second"][3:]]
    for i,r in enumerate(adapted):
        ax.hlines(i,100*r["ci95_low"],100*r["ci95_high"],color=COLORS[1],lw=2)
        ax.scatter(100*r["delta_map50_95"],i,color=COLORS[0])
    ax.axvline(0,color="#5d6470",ls="--")
    ax.set(yticks=range(len(adapted)),yticklabels=[r["first"][3:] for r in adapted],
           xlabel="P2 − P1 mAP50–95 (points; paired 95% CI)")
    ax.invert_yaxis()
    figures["test-adaptation"]=fig
    fig, axes = plt.subplots(1, 2, figsize=(9,5.2), layout="constrained")
    class_labels = [name.removeprefix("trash_").replace("_"," ") for name in categories]+["background"]
    for ax, model in zip(axes, ("P1-original", "P2-V2"), strict=True):
        counts = np.asarray([data["confusion"][f"{model}-s{seed}"] for seed in (42,43,44)]).sum(axis=0)
        im = ax.imshow(np.ma.masked_less(counts,1),norm=LogNorm(vmin=1,vmax=1600),cmap="YlGnBu")
        ax.set(xticks=range(len(class_labels)),xticklabels=class_labels,yticks=range(len(class_labels)),
               yticklabels=class_labels if ax is axes[0] else [],xlabel="Predicted class",title=model)
        ax.tick_params(axis="x",labelrotation=65,labelsize=7)
        ax.tick_params(axis="y",labelsize=7)
    axes[0].set_ylabel("Annotated class")
    fig.colorbar(im,ax=axes,label="Count, pooled across seeds",shrink=.8)
    figures["test-confusion"]=fig
    return figures


def load_test(path, expected):
    with ZipFile(path) as archive:
        if len(set(archive.namelist()))!=len(archive.namelist()) or archive.testzip():
            raise ValueError("Invalid evaluation archive.")
        plan_raw=archive.read("evaluation-plan.json")
        if hashlib.sha256(plan_raw).hexdigest()!=expected or archive.read("evaluation-plan.sha256").decode().strip()!=expected:
            raise ValueError("The returned archive uses a different plan.")
        plan=json.loads(plan_raw)
        summary=json.loads(archive.read("summary.json"))
        if summary["plan_sha256"]!=expected or summary["evaluations"]!=24 or summary["bootstrap"]["draws"]!=2000:
            raise ValueError("Incomplete or inconsistent final evaluation.")
        by_class=list(csv.DictReader(StringIO(archive.read("per-class.csv").decode())))
        runs=list(csv.DictReader(StringIO(archive.read("runs.csv").decode())))
        expected_runs={(f"{r['protocol']}-{r['domain']}",str(r["seed"])) for r in plan["runs"]}
        if len(runs)!=24 or {(r["model"],r["seed"]) for r in runs}!=expected_runs or len(by_class)!=24*14:
            raise ValueError("Wrong run or per-class inventory.")
        if [list((r["first"],r["second"])) for r in summary["contrasts"]]!=plan["contrasts"]:
            raise ValueError("Wrong comparison inventory.")
        for group in summary["benchmark"]:
            rows=[r for r in runs if r["model"]==group["model"]]
            for field in ("mAP50","mAP50_95","precision","recall","f1","small_recall"):
                x=[float(r[field]) for r in rows]
                if not all(0<=v<=1 for v in x) or not math.isclose(mean(x),group[field+"_mean"],abs_tol=1e-10) or not math.isclose(stdev(x),group[field+"_sd"],abs_tol=1e-10):
                    raise ValueError(f"Inconsistent aggregate: {group['model']} / {field}")
        if len(summary["benchmark"])!=8:
            raise ValueError("The eight conditions are required.")
        summary["per_class"]=by_class
        summary["runs"]=runs
        summary["confusion"]=json.loads(archive.read("confusion.json"))
        summary["evaluation_runtime"]=json.loads(archive.read("evaluation-runtime.json"))
        summary["archive_sha256"]=file_sha(path)
        return summary


def file_sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def add_class_breakdown(test):
    unknown = "trash_unknown_instance"
    breakdown = []
    for row in test["benchmark"]:
        group = [r for r in test["per_class"] if r["run"].rsplit("-s",1)[0] == row["model"]]
        unknown_tp = sum(int(r["tp"]) for r in group if r["name"] == unknown)
        all_tp = sum(int(r["tp"]) for r in group)
        named_support = sum(int(r["support"]) for r in group if r["name"] != unknown)
        breakdown.append({"model":row["model"], "total_tp":all_tp, "unknown_tp":unknown_tp,
                          "unknown_tp_share":unknown_tp/all_tp,
                          "named_recall":(all_tp-unknown_tp)/named_support})
    test["class_breakdown"] = breakdown


def tex_table(name, cols, rows):
    text="\\begin{tabular}{"+cols+"}\n\\hline\n"
    text+="".join(" & ".join(str(cell) for cell in row)+r" \\"+"\n" for row in rows)
    (TABLES/f"{name}.tex").write_text(text+"\\hline\n\\end{tabular}\n")


def save_validation_tables(data):
    tex_table("restoration","lrrrr",[["Method","PSNR","SSIM","UIQM","UCIQE"]]+[
        [name,*(f"{data['uieb']['aggregate'][k][m]['mean']:.3f}" for m in ("psnr","ssim","uiqm","uciqe"))]
        for name,k in zip(NAMES,("raw","classic","V1","V2","V3"),strict=True)])
    tex_table("validation","lrrrr",[["Domain","mAP50","mAP50--95","Prec.","Recall"]]+[
        [domain if domain in ("V1","V2") else domain.capitalize(),*
         (f"${mean(x):.2f}\\pm{stdev(x):.2f}$" for m in METRICS if (x:=[r["best"][m]*100 for r in runs]))]
         for domain,runs in data["yolo"].items()])
    rows=[]
    for domain,runs in data["yolo"].items():
        for run in runs:
            b=run["best"]
            rows.append({"condition":domain,"seed":run["seed"],"best_epoch":run["best_epoch"],
                         **{m:100*b[m] for m in METRICS},
                         **{f"{p}/{m}_loss":b[f"{p}/{m}_loss"] for p in ("train","val") for m in ("box","cls","dfl")},
                         "train_val_gap_best_points":100*run["fp32"]["best"]["gap"] if run["fp32"] else "",
                         "train_val_gap_last_points":100*run["fp32"]["last"]["gap"] if run["fp32"] else "",
                         "seconds_train_val":run["seconds"],"peak_allocated_gib":run["peak_allocated_gib"],
                         "peak_reserved_gib":run["peak_reserved_gib"],"amp_skipped":run["amp_skipped"]})
    with (TABLES/"yolo_validation.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def update_readme(data, test):
    lines = ["| UIEB method | PSNR (dB) | SSIM | UIQM | UCIQE |",
             "|---|---:|---:|---:|---:|"]
    for name, key in zip(NAMES, ("raw","classic","V1","V2","V3"), strict=True):
        metrics = data["uieb"]["aggregate"][key]
        lines.append("| "+" | ".join([name,*(f"{metrics[m]['mean']:.3f}" for m in ("psnr","ssim","uiqm","uciqe"))])+" |")
    lines += ["", "| YOLO validation domain | mAP50–95, mean ± sample SD (%) |", "|---|---:|"]
    for name,runs in data["yolo"].items():
        scores=[100*r["best"][MAP] for r in runs]
        lines.append(f"| {name} | {mean(scores):.3f} ± {stdev(scores):.3f} |")
    if test:
        lines += ["", "| TrashCan test | mAP50 (%) | mAP50–95, mean ± SD (%) | 95% CI (%) | Precision (%) | Recall (%) | F1 (%) |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for row in test["benchmark"]:
            lines.append(f"| {row['model']} | {100*row['mAP50_mean']:.3f} "
                         f"| {100*row['mAP50_95_mean']:.3f} ± {100*row['mAP50_95_sd']:.3f} "
                         f"| [{100*row['ci95_low']:.3f}, {100*row['ci95_high']:.3f}] | "
                         + " | ".join(f"{100*row[m+'_mean']:.2f}" for m in ("precision","recall","f1")) +" |")
    path = ROOT/"README.md"
    start, end = "<!-- VERIFIED_RESULTS_START -->", "<!-- VERIFIED_RESULTS_END -->"
    content = re.sub(rf"(?s){start}.*?{end}", lambda _: start+"\n\n"+"\n".join(lines)+"\n\n"+end, path.read_text())
    if test:
        content = content.replace("The final TrashCan detector results are pending.",
                                  "The table below reports the approved TrashCan test.")
        content = content.replace("The final TrashCan benchmark requires the approved test export.",
                                  "The final TrashCan benchmark follows the plan frozen before inference.")
    path.write_text(content)


def write_test_sections(test):
    rows = {r["model"]: r for r in test["benchmark"]}
    original, classic, v2 = (rows[key] for key in ("P1-original", "P2-classic", "P2-V2"))
    diff = next(r for r in test["contrasts"] if r["first"]=="P2-classic" and r["second"]=="P1-original")
    result = (f"Classic with adaptation attains {100*classic['mAP50_95_mean']:.2f}\\% mAP50--95 versus "
              f"{100*original['mAP50_95_mean']:.2f}\\% for the original-input detector "
              f"(paired difference {100*diff['delta_map50_95']:+.2f} points; 95\\% CI "
              f"[{100*diff['ci95_low']:+.2f}, {100*diff['ci95_high']:+.2f}]).")
    (TABLES/"test-abstract.tex").write_text(result+" All three CycleGAN transformations lower the frozen "
        "detector's mean mAP50--95. No transformation or adaptation establishes a gain over the "
        "original-input detector by the paired intervals.\n")
    (TABLES/"test-conclusion.tex").write_text(
        "CycleGAN enhancement did not demonstrate an improvement in marine-debris detection over the original-input "
        "detector on this held-out benchmark. "+result+f" At the operating threshold, adapted V2 gives the highest "
        f"mean F1 ({100*v2['f1_mean']:.2f}\\%). The frequent unknown-instance class limits the interpretation "
        "of that F1 as evidence of reliable fine-grained recognition.\n")
    content = r"""
The 24 evaluations used the same 1,082 test frames (79 groups and 907 objects). Table~\ref{tab:test}
reports all eight conditions. Fig.~\ref{fig:contrasts} shows the sequence-bootstrap contrasts.
\begin{table*}[!t]\small\centering
\caption{Held-out detection results in percent. Values are mean $\pm$ sample SD over three seeds. Precision, recall and F1 use confidence 0.25 and match IoU 0.50. The CI is for mean mAP50--95.}
\label{tab:test}
\input{tables/test-all.tex}
\end{table*}
\figurefile{test-contrasts.pdf}{Paired test differences in mAP50--95. Individual 95\% intervals do not account for multiplicity.}{fig:contrasts}
\figurefile{test-per-class.pdf}{Mean test AP50--95 by class and condition across seeds.}{fig:testclasses}
"""
    (TABLES/"test-results-en.tex").write_text(content)
    columns = ("mAP50","mAP50_95","precision","recall","f1")
    table = [["Condition","mAP50","mAP50--95","Prec.","Recall","F1","95\\% CI"]]
    for r in test["benchmark"]:
        metrics = ["$%.2f\\pm%.2f$" % (100*r[m+"_mean"],100*r[m+"_sd"]) for m in columns]
        ci = "$[%.2f,\\ %.2f]$" % (100*r["ci95_low"],100*r["ci95_high"])
        table.append([r["model"],*metrics,ci])
    tex_table("test-all","lrrrrrr",table)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-report",type=Path)
    ap.add_argument("--audit-report",type=Path)
    args=ap.parse_args()
    data=json.loads((TABLES/"verified_results.json").read_text())
    FIGURES.mkdir(exist_ok=True)
    figures={"pipeline": draw_pipeline(),"cyclegan-architecture": draw_design("architecture"),
             "p1-p2-design": draw_design("detection"),"yolo-architecture": draw_design("yolo"),
             "trashcan-distribution": draw_data(data),
             "uieb-distribution":draw_restoration(data),"cyclegan-training":draw_cyclegan(data),
             "yolo-validation":draw_detector(data),"generalisation":draw_generalisation(data)}
    test_path = TABLES/"trashcan_final.json"
    test = load_test(args.test_report,data["plan_sha256"]) if args.test_report else (
        json.loads(test_path.read_text()) if test_path.is_file() else None)
    if test:
        if args.test_report:
            if not args.audit_report:
                ap.error("--audit-report is required for importing the final evaluation.")
            audit = json.loads(args.audit_report.read_text())
            if (audit["final_sha256"], audit["plan_sha256"], audit["bootstrap"], audit["evaluations"]) != (
                    test["archive_sha256"], test["plan_sha256"], test["bootstrap"], test["evaluations"]):
                raise ValueError("The audit does not certify this final result archive.")
            test["resume_sha256"] = audit["resume_sha256"]
            test["audit_native_box_check"] = {
                "affected_run_images": sum(len(r["differences"]) for r in audit["native_crosscheck"].values()),
                "native_tp_delta": sum(r["native_tp"]-r["archived_tp"] for r in audit["native_crosscheck"].values()),
                "native_small_tp_delta": sum(r["native_small_tp"]-r["archived_small_tp"] for r in audit["native_crosscheck"].values()),
            }
            add_class_breakdown(test)
            test_path.write_text(json.dumps(test,allow_nan=False,indent=2)+"\n")
        figures["draw-final"]=draw_final(test)
        figures.update(draw_final_details(test))
        write_test_sections(test)
    for name, fig in figures.items():
        fig.savefig(FIGURES / f"{name}.pdf")
        fig.savefig(FIGURES / f"{name}.png",dpi=170)
        plt.close(fig)
    save_validation_tables(data)
    update_readme(data,test)


if __name__ == "__main__":
    main()
