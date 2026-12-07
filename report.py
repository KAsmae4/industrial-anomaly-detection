"""Build the eight-page report and its figures from measured results."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.pdfgen.canvas import Canvas

from benchmark import MVTEC_CATEGORIES, OUT, PIXELS, SIZE, category_path, write_csv

# The assessed core is the documented six-category MVTec AD subset. VisA
# measurements remain in output/results.csv as a supplementary experiment.
REPORT_CATEGORIES = MVTEC_CATEGORIES

FIG = OUT / "figures"
NAVY = "#152D46"
TEAL = "#007D7F"
GRAY = "#516478"
STYLE = ParagraphStyle("body", fontName="Helvetica", fontSize=11,
                       leading=16, textColor=colors.HexColor(NAVY))


def read(name):
    with (OUT/name).open(encoding="utf-8",newline="") as file:
        return list(csv.DictReader(file))


def value(row, key):
    return float(row[key])


def design_figure(path):
    plt.savefig(FIG/path,dpi=160,bbox_inches="tight",facecolor="white")
    plt.close()


def bank_plot(rows):
    fig, axes = plt.subplots(1,3,figsize=(9,2.8))
    for ax, key, name in zip(axes, ("auroc_img","time_ms","bank_mib"),
                            ("Image AUROC","Inference (ms)","Bank (MiB)")):
        for category in REPORT_CATEGORIES:
            data=sorted((r for r in rows if r["category"]==category),
                        key=lambda row:value(row,"ratio"))
            ax.plot([100*value(r,"ratio") for r in data],[value(r,key) for r in data],
                    "o-",label=category)
        ax.set_xscale("log")
        ax.set_xticks([1,10,25,100],labels=["1","10","25","100"])
        ax.set_xlabel("Coreset retained (%)")
        ax.set_title(name)
        ax.grid(alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,-.15),ncol=6,fontsize=8)
    fig.tight_layout()
    design_figure("coreset.png")


def threshold_plot(rows):
    fig,axes=plt.subplots(1,3,figsize=(9,2.6))
    for ax,key in zip(axes,("f1","recall","fpr")):
        for method in ("CAE","PaDiM","PatchCore"):
            y=[np.mean([value(r,key) for r in rows if r["method"]==method
                        and value(r,"quantile")==q]) for q in (.90,.95,.99)]
            ax.plot([90,95,99],y,"o-",label=method)
        ax.set(ylabel=key.upper(),xlabel="Normal calibration percentile",ylim=(-.02,1.02))
        ax.set_xticks([90,95,99])
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    design_figure("thresholds.png")


def heatmaps(predictions):
    for category in REPORT_CATEGORIES:
        subset=[r for r in predictions if r["category"]==category and r["method"]=="PatchCore"
                and value(r,"ratio")==.10]
        if any(r["label"]!=r["alarm"] for r in subset):
            break
    cases=[]
    for label,alarm,caption in (("1","1","True positive"),("1","0","Missed defect"),
                               ("0","1","False alarm"),("0","0","True negative")):
        indices=[i for i,r in enumerate(subset) if r["label"]==label and r["alarm"]==alarm]
        if indices:
            cases.append((indices[0],caption))
    if not any(name in ("Missed defect","False alarm") for _,name in cases):
        raise RuntimeError("Select another category for a measured failure example.")
    archive=np.load(OUT/"maps"/f"{category}_PatchCore_0.1.npz")
    directory=category_path(category)
    fig,axes=plt.subplots(len(cases),3,figsize=(7,2*len(cases)),squeeze=False)
    for axs,(index,caption) in zip(axes,cases):
        row=subset[index]
        kind,name=row["defect_type"],row["image"]
        rgb=Image.open(directory/"test"/kind/name).convert("RGB").resize((256,256))
        axs[0].imshow(rgb)
        axs[0].set_title(f"{caption} | {kind}/{name}",fontsize=8)
        axs[1].imshow(rgb)
        im=axs[1].imshow(archive["heat"][index],extent=(-.5,255.5,255.5,-.5),
                         vmin=0,vmax=float(archive["scale"]),cmap="inferno",
                         alpha=.62,interpolation="bilinear")
        mask=np.zeros((256,256))
        if kind!="good":
            mask=np.array(Image.open(directory/"ground_truth"/kind/
                                      (Path(name).stem+"_mask.png")).convert("L").resize(
                                          (256,256),Image.Resampling.NEAREST))
        axs[2].imshow(mask,cmap="gray",vmin=0,vmax=255)
        for ax in axs:
            ax.axis("off")
    fig.colorbar(im,ax=axes[:,1],fraction=.06,label="Raw regional anomaly score")
    fig.suptitle(f"{category} | PatchCore 10%")
    design_figure("heatmaps.png")
    return len(cases)


class Report:
    def __init__(self,path,title="Project 15 | Industrial visual anomaly detection",
                 footer="MVTec AD  |  Six-category CPU experiment",
                 header="PROJECT 15   /   INDUSTRIAL VISUAL INSPECTION"):
        self.canvas=Canvas(str(path),pagesize=A4)
        self.canvas.setTitle(title)
        self.footer=footer
        self.header=header
        self.page=0

    def start(self,title,subtitle):
        self.page+=1
        c=self.canvas
        c.setFillColor(colors.HexColor(NAVY))
        c.rect(0,700,595,142,fill=1,stroke=0)
        c.setFillColor(colors.HexColor("#A5E7DC"))
        c.setFont("Helvetica-Bold",10)
        c.drawString(48,797,self.header)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold",25)
        c.drawString(48,758,title)
        c.setFont("Helvetica",11)
        c.drawString(48,729,subtitle)
        c.setFillColor(colors.HexColor(GRAY))
        c.drawString(48,32,self.footer)
        c.drawRightString(547,32,f"{self.page} / 8")
        self.y=666

    def text(self,*paragraphs):
        for text in paragraphs:
            p=Paragraph(text,STYLE)
            _,height=p.wrap(499,700)
            self.y-=height
            p.drawOn(self.canvas,48,self.y)
            self.y-=16

    def table(self,rows,widths):
        table=Table(rows,colWidths=widths,repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),colors.HexColor(TEAL)),
            ("TEXTCOLOR",(0,0),(-1,0),colors.white),
            ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
            ("FONTSIZE",(0,0),(-1,-1),8),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#ECF4F7"),colors.white]),
            ("TOPPADDING",(0,0),(-1,-1),5),
            ("BOTTOMPADDING",(0,0),(-1,-1),5),
        ]))
        _,height=table.wrap(499,700)
        self.y-=height
        table.drawOn(self.canvas,48,self.y)
        self.y-=15

    def image(self,name,height):
        self.y-=height
        self.canvas.drawImage(str(FIG/name),48,self.y,width=499,height=height,
                              preserveAspectRatio=True,anchor="c")
        self.y-=10

    def end(self):
        assert self.y>48,(self.page,self.y)
        self.canvas.showPage()


def main():
    FIG.mkdir(parents=True,exist_ok=True)
    all_rows=read("results.csv")
    rows=[r for r in all_rows if r["category"] in REPORT_CATEGORIES]
    assert len(rows)==36 and {r["category"] for r in rows}==set(REPORT_CATEGORIES)
    primary=[r for r in rows if r["method"]!="PatchCore" or value(r,"ratio")==.10]
    thresholds=[r for r in read("thresholds.csv")
                if r["category"] in REPORT_CATEGORIES and
                (r["method"]!="PatchCore" or value(r,"ratio")==.10)]
    predictions=[r for r in read("predictions.csv") if r["category"] in REPORT_CATEGORIES]
    by_type=defaultdict(list)
    for row in predictions:
        key=(row["category"],row["method"],row["ratio"],row["defect_type"])
        by_type[key].append(int(row["alarm"]))
    write_csv(OUT/"results_by_defect.csv",[
        dict(category=c,method=m,ratio=r,defect_type=d,count=len(flags),
             alarms=sum(flags),alarm_rate=np.mean(flags))
        for (c,m,r,d),flags in sorted(by_type.items())
    ])
    # An explicit, reproducible confusion-matrix artifact for every assessed
    # method/category. Counts are evaluated only after q99 normal calibration.
    write_csv(OUT/"confusion_matrices.csv", [
        dict(category=r["category"], method=r["method"], ratio=r["ratio"],
             true_normal=r["tn"], false_alarm=r["fp"],
             missed_defect=r["fn"], detected_defect=r["tp"])
        for r in primary
    ])
    bank_plot([r for r in rows if r["method"]=="PatchCore"])
    threshold_plot(thresholds)
    heatmaps(predictions)
    methods=("CAE","PaDiM","PatchCore")
    macro=lambda selected,key:np.mean([value(r,key) for r in selected])
    report=Report(OUT/"Project15_Report.pdf")
    report.start("Industrial anomaly detection","Detection and localization with normal-only training")
    report.text("<b>Abstract</b> Three models were compared on six MVTec AD categories using a common, "
                "normal-only fitting and calibration protocol. We measured image ranking, pixel ranking, "
                "region overlap, thresholded decisions, and the CPU cost of running the models.",
                "The benchmark includes a custom convolutional autoencoder and Anomalib implementations "
                "of PaDiM and PatchCore. PatchCore was evaluated at four memory-bank retention levels. "
                "Values below are measured six-category macro averages. PatchCore at 10% is the primary configuration.")
    report.table([["Method","Image AUROC","Pixel AUROC","PRO@0.30","F1 @ q99"]]+[
        [m]+[f"{macro([r for r in primary if r['method']==m],k):.3f}"
             for k in ("auroc_img","auroc_pix","pro","f1")] for m in methods],[130,92,92,92,93])
    report.text("<b>Research question</b> How do pretrained features and a normal-patch memory bank "
                "affect detection, localization and computational cost under a fixed CPU budget?",
                "The report covers data and metrics, models, category results, the memory-bank experiment, "
                "decision thresholds, examples, limitations and reproducibility.")
    report.end()
    report.start("Data and evaluation","Normal-only training with independent public test labels")
    report.text("The study uses bottle and metal_nut as objects, and carpet, grid, leather and tile as textures. "
                "The subset includes two imaging scenarios and fits the available CPU budget. It is not representative "
                "of all 15 MVTec AD categories.",
                "<b>Split.</b> With seed 42, normal training images were split into model fitting and 20% calibration. "
                "The official test folders were kept intact. Defect labels and masks are used only for test scoring.",
                f"<b>Resolution.</b> Models receive {SIZE} × {SIZE} RGB inputs. Maps are bilinearly resized to a "
                f"shared {PIXELS} × {PIXELS} evaluation raster. Masks use nearest-neighbor resizing. These are "
                "pixel metrics on that raster, and should not be read as native-resolution benchmark scores.",
                "<b>Metrics.</b> Image AUROC and pixel AUROC rank examples before deciding on a threshold. "
                "PRO gives equal weight to each 8-connected defect region and integrates overlap over negative-pixel "
                "FPR from zero to 0.30, normalized by 0.30. The primary image threshold is the higher empirical "
                "99th percentile of normal calibration scores.",
                "<b>Resource accounting.</b> We report median warmed single-image CPU latency excluding decode and "
                "disk writes, process RSS at the start of the measurement window, serialized checkpoint size, and "
                "PatchCore bank size. RSS is a snapshot of the entire Python process and includes library allocations.")
    report.end()
    report.start("Three detection methods","Reconstruction, location-specific statistics and patch retrieval")
    report.text("<b>CAE.</b> A hand-written PyTorch encoder uses three strided convolutions with an eight-channel "
                "bottleneck. Three transposed convolutions reconstruct the RGB image. Adam minimizes normal-image "
                "MSE for 18 epochs. Mean channel-wise squared reconstruction error forms the map. An image score "
                "averages the 41 largest residuals, about 1% of model pixels.",
                "<b>PaDiM.</b> Anomalib extracts ImageNet-pretrained ResNet18 features from layers 1 to 3. Thirty-two "
                "selected channels are modeled with one fitted multivariate normal distribution per spatial position. "
                "Anomalib converts the Mahalanobis distances into the anomaly map.",
                "<b>PatchCore.</b> Anomalib builds normal patch embeddings from ResNet18 layers 2 and 3. Its K-center "
                "greedy ordering is used to construct nested banks. Nearest-neighbor distance produces local scores. "
                "All four ratios use the same source bank and one nearest neighbor.",
                "The shallow CAE and small input size are deliberate CPU constraints. ResNet18 and one-neighbor "
                "scoring differ from configurations using a Wide-ResNet backbone and weighted image scoring. "
                "Use this study to compare the configurations tested here.")
    report.end()
    report.start("Results by category","Image AUROC, localization and the calibrated decision")
    report.table([["Category","Method","Image AUC","Pixel AUC","PRO","F1","CPU ms"]]+[
        [r["category"],r["method"]]+[f"{value(r,k):.3f}" for k in ("auroc_img","auroc_pix","pro","f1","time_ms")]
        for r in primary],[95,79,65,65,63,56,76])
    for group,categories in (("Objects",("bottle", "metal_nut")),
                             ("Textures",("carpet", "grid", "leather", "tile"))):
        means=[f"{m} {macro([r for r in primary if r['method']==m and r['category'] in categories],'auroc_img'):.3f}"
               for m in methods]
        report.text(f"<b>{group} macro image AUROC.</b> " + " &nbsp; / &nbsp; ".join(means))
    report.end()
    report.start("PatchCore coreset study","Accuracy, latency and memory as the bank grows")
    report.image("coreset.png",230)
    bank=[r for r in rows if r["method"]=="PatchCore"]
    report.table([["Bank retained","Image AUROC","Pixel AUROC","CPU ms","Bank MiB"]]+[
        [f"{r:.0%}"]+[f"{macro([x for x in bank if value(x,'ratio')==r],k):.3f}"
        for k in ("auroc_img","auroc_pix","time_ms","bank_mib")] for r in (.01,.10,.25,1)],[105,98,98,98,100])
    report.text("Using one greedy ordering makes the subsets nested. Direct bank size grows with embeddings retained. "
                "Latency also includes feature extraction, so it need not grow proportionally. Read the category "
                "curves alongside the macro averages before selecting an operating point.")
    report.end()
    report.start("Threshold and defect type","Calibration on held-out normal images")
    report.image("thresholds.png",190)
    report.table([["Method","TP","FP","TN","FN","Macro F1","Macro FPR"]]+[
        [m]+[str(sum(int(r[k]) for r in primary if r["method"]==m)) for k in ("tp","fp","tn","fn")]+
        [f"{macro([r for r in primary if r['method']==m],k):.3f}" for k in ("f1","fpr")] for m in methods],
        [100,61,61,61,61,77,78])
    grouped=defaultdict(list)
    for r in predictions:
        if r["method"]=="PatchCore" and value(r,"ratio")==.10 and r["label"]=="1":
            grouped[(r["category"],r["defect_type"])].append(int(r["alarm"]))
    hardest=sorted(grouped,key=lambda key:(np.mean(grouped[key]),-len(grouped[key])))[:4]
    details=", ".join(f"{c}/{d} ({sum(grouped[c,d])}/{len(grouped[c,d])})" for c,d in hardest)
    report.text("<b>Lowest observed PatchCore recall by defect type.</b> "+details+".",
                "Image AUROC is independent of the chosen operating point. The same ranking can yield different "
                "false alarm rates and miss counts as the threshold changes. Calibration used no test labels.")
    report.end()
    report.start("Localization examples","Input, anomaly overlay and annotated mask")
    report.image("heatmaps.png",420)
    report.text("All overlays use the same raw score range for this method and category, set by the 99.5th percentile "
                "of normal calibration map values. The image decision is shown separately from the map. The examples "
                "were selected from recorded predictions to illustrate both successes and failures.")
    report.end()
    report.start("Limitations and demo","Interpret the operating limits before using an alarm")
    top=max(methods,key=lambda m:macro([r for r in primary if r["method"]==m],"auroc_img"))
    top_auc=macro([r for r in primary if r["method"]==top],"auroc_img")
    report.text(f"<b>What the benchmark supports.</b> {top} had the highest macro image AUROC "
                f"({top_auc:.3f}) in these configurations. The category tables expose differences "
                "between detection and localization. "
                "A strong pixel ranking can still miss a small connected region. PRO helps expose this because "
                "each connected region contributes equally.",
                "<b>Where errors come from.</b> An autoencoder may reconstruct defects or assign high residuals "
                "to normal edges. PaDiM assumes comparable spatial placement. ImageNet features may underrepresent "
                "small industrial textures, and 64-pixel inputs can remove fine defects. MVTec AD does not establish "
                "performance under new cameras, lighting, logical defects, or production prevalence.",
                "<b>Demo.</b> Run <font face='Courier'>python demo.py</font> from this project folder. "
                "It loads the trained bottle PatchCore checkpoint, scores one test image and saves a heatmap. "
                "Use <font face='Courier'>--image PATH</font> to inspect another image from the same category.",
                "<b>References</b><br/>Bergmann et al., MVTec AD, CVPR 2019. doi:10.1109/CVPR.2019.00982.<br/>"
                "Defard et al., PaDiM, 2020. arXiv:2011.08785.<br/>"
                "Roth et al., Towards Total Recall in Industrial Anomaly Detection, 2022. arXiv:2106.08265.<br/>"
                "Anomalib 2.1.0 documentation. anomalib.readthedocs.io/en/v2.1.0/")
    report.end()
    report.canvas.save()
    print(OUT/"Project15_Report.pdf")


if __name__=="__main__":
    main()
