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
    else:
        rows = (
            ("P1 · Original train", "Best on original val", "Frozen YOLO per seed", "Five test domains"),
            ("P2 · Restored train", "Best on matching val", "Independent YOLO", "Matching test domain"),
        )
        notes = ("Same 1,082 frame IDs and labels in both protocols",
                 "P1: 5 domains × 3 seeds · P2: 3 domains × 3 seeds · 24 evaluations")
    coords=(.13,.375,.625,.87)
    for y,row in zip((.75,.45),rows,strict=True):
        for i,(x,label) in enumerate(zip(coords,row,strict=True)):
            ax.add_patch(FancyBboxPatch((x-.104,y-.09),.208,.18,boxstyle="round,pad=.008",
                                       facecolor="#e8f4f6",edgecolor=COLORS[1]))
            ax.text(x,y,label,ha="center",va="center",fontsize=9)
            if i:
                ax.annotate("",xy=(x-.116,y),xytext=(coords[i-1]+.115,y),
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
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    for axis, field, title in zip(axes, ("psnr", "ssim"), ("PSNR (dB)", "SSIM"), strict=True):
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
        return summary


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
        lines += ["", "| TrashCan test | mAP50–95, mean ± sample SD (%) | Sequence-bootstrap 95% CI (%) |",
                  "|---|---:|---:|"]
        for row in test["benchmark"]:
            lines.append(f"| {row['model']} | {100*row['mAP50_95_mean']:.3f} ± {100*row['mAP50_95_sd']:.3f} "
                         f"| [{100*row['ci95_low']:.3f}, {100*row['ci95_high']:.3f}] |")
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
    p1 = [r["first"].split("-",1)[1] for r in test["contrasts"] if r["ci95_low"]>0
          and r["first"].startswith("P1-") and r["second"]=="P1-original"]
    p2 = [r["first"].split("-",1)[1] for r in test["contrasts"] if r["ci95_low"]>0
          and r["first"].startswith("P2-") and r["first"][3:]==r["second"][3:]]
    a = ("The paired interval is wholly above zero for P1 "+", ".join(p1)+".") if p1 else (
         "No P1 restoration contrast against the original has a wholly positive paired interval.")
    b = ("Same-domain retraining has a wholly positive interval for "+", ".join(p2)+".") if p2 else (
         "No same-domain P2 versus P1 contrast has a wholly positive paired interval.")
    (TABLES/"test-abstract.tex").write_text(a+" "+b+"\n")
    (TABLES/"test-conclusion.tex").write_text(a+" "+b+" The intervals are conditional on the study split and recipes.\n")
    content = r"""
The 24 prespecified evaluations used the same 1,082 test frames. Tables~\ref{tab:p1test} and~\ref{tab:p2test}
report percentages, mean $\pm$ sample SD over three seeds. Figures~\ref{fig:test}--\ref{fig:testclasses} give
sequence-bootstrap inference and mean AP by class. The full export includes operating precision and recall per class.
\begin{table}[!t]\centering\small
\caption{Frozen detector on the held-out frames}\label{tab:p1test}
\input{tables/test-p1.tex}
\end{table}
\begin{table}[!t]\centering\small
\caption{Restored-domain detectors on matching test frames}\label{tab:p2test}
\input{tables/test-p2.tex}
\end{table}
\figurefile{draw-final.pdf}{Test mAP50--95 with 95 \% sequence-bootstrap intervals.}{fig:test}
\figurefile{test-contrasts.pdf}{Prespecified paired contrasts and 95 \% percentile intervals.}{fig:contrasts}
\figurefile{test-per-class.pdf}{Mean test AP50--95 by class and condition across seeds.}{fig:testclasses}
"""
    (TABLES/"test-results-en.tex").write_text(content)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-report",type=Path)
    args=ap.parse_args()
    data=json.loads((TABLES/"verified_results.json").read_text())
    FIGURES.mkdir(exist_ok=True)
    figures={"pipeline": draw_pipeline(),"cyclegan-architecture": draw_design("architecture"),
             "p1-p2-design": draw_design("detection"),"trashcan-distribution": draw_data(data),
             "uieb-distribution":draw_restoration(data),"cyclegan-training":draw_cyclegan(data),
             "yolo-validation":draw_detector(data),"generalisation":draw_generalisation(data)}
    test_path = TABLES/"trashcan_final.json"
    test = load_test(args.test_report,data["plan_sha256"]) if args.test_report else (
        json.loads(test_path.read_text()) if test_path.is_file() else None)
    if test:
        if args.test_report:
            test_path.write_text(json.dumps(test,allow_nan=False,indent=2)+"\n")
        figures["draw-final"]=draw_final(test)
        figures.update(draw_final_details(test))
        for protocol in ("P1","P2"):
            tex_table("test-"+protocol.lower(),"lrrr",[["Domain","mAP50","mAP50--95","Recall"]]+[
                [r["model"].split("-",1)[1],*(f"${100*r[m+'_mean']:.2f}\\pm{100*r[m+'_sd']:.2f}$"
                for m in ("mAP50","mAP50_95","recall"))] for r in test["benchmark"] if r["model"].startswith(protocol)])
        write_test_sections(test)
    for name, fig in figures.items():
        fig.savefig(FIGURES / f"{name}.pdf")
        fig.savefig(FIGURES / f"{name}.png",dpi=170)
        plt.close(fig)
    save_validation_tables(data)
    update_readme(data,test)


if __name__ == "__main__":
    main()
