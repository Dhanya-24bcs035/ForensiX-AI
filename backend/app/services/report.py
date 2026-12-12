from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

DISCLAIMER = ("AI predictions are probabilistic and may be wrong. This report is decision support only and must "
              "not be treated as definitive or legal proof of image manipulation. Grad-CAM maps show where the model "
              "focused, not verified forensic evidence.")


def _img(path: Path, w_mm=80):
    from PIL import Image as PI
    with PI.open(path) as im:
        w, h = im.size
    return Image(str(path), width=w_mm * mm, height=w_mm * mm * h / w)


def build_pdf(out: Path, report_id: str, analysis: dict, files: dict[str, Path], eval_info: dict | None):
    out.parent.mkdir(parents=True, exist_ok=True)
    st = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=st["Title"], textColor=colors.HexColor("#1d3a8a"), fontSize=20)
    h2 = ParagraphStyle("h2", parent=st["Heading2"], textColor=colors.HexColor("#1d3a8a"), fontSize=13, spaceBefore=10)
    small = ParagraphStyle("sm", parent=st["BodyText"], fontSize=8.5, leading=11, textColor=colors.HexColor("#444444"))
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=16 * mm, title=f"ForensiX AI report {report_id}")
    story = [Paragraph("ForensiX AI - Image Forensic Report", h1)]

    def table(rows):
        t = Table(rows, colWidths=[55 * mm, 115 * mm])
        t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9), ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#555555")),
                               ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#cccccc")),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        return t

    img = analysis["image"]
    story += [table([
        ["Report ID", report_id], ["Analysis ID", analysis["_id"]],
        ["Report created", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")],
        ["Analysis date", analysis["created_at"].strftime("%Y-%m-%d %H:%M UTC")],
        ["File name", analysis["filename"]],
        ["Image", f"{img['format']}, {img['width']} x {img['height']} px, {img['size_bytes'] / 1024:.0f} KB"],
    ])]
    story.append(Paragraph("Result", h2))
    cat = analysis.get("category")
    story.append(table([
        ["Classification", analysis["result"].upper()],
        ["Forgery probability", f"{analysis['forged_probability'] * 100:.1f}%"],
        ["Decision confidence", f"{analysis['confidence'] * 100:.1f}%"],
        ["Manipulation category", cat.replace("_", " ") if cat else "n/a (not classified as forged)"],
        ["Suspected area", f"{analysis['forged_area_pct']:.2f}% of image"],
        ["Processing time", f"{analysis['processing_ms']:.0f} ms"],
        ["Model", f"{analysis['model']['mode']} (checkpoint epoch {analysis['model'].get('epoch')})"],
    ]))
    story.append(Paragraph("Object removal is not a supported category: no training data with reliable object-removal "
                           "labels was used.", small))
    story.append(Paragraph("Visual evidence", h2))
    cells = []
    for key, cap in (("upload", "Original"), ("overlay", "Predicted mask overlay"), ("mask", "Localization mask"),
                     ("gradcam", "Grad-CAM (model attention)")):
        if key in files and files[key].exists():
            cells.append([_img(files[key]), Paragraph(cap, small)])
    rows = [[[c[0], c[1]] for c in cells[i:i + 2]] for i in range(0, len(cells), 2)]
    if rows:
        t = Table(rows, colWidths=[85 * mm, 85 * mm]); t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(t)
    story.append(Paragraph("Model evaluation", h2))
    if eval_info:
        f = lambda v: "n/a" if v is None else f"{v:.4f}"
        story.append(table([["Test split", f"{eval_info['n_test']} images ({eval_info['n_forged']} forged)"],
                            ["Accuracy / F1", f"{f(eval_info['accuracy'])} / {f(eval_info['f1'])}"],
                            ["Precision / Recall", f"{f(eval_info['precision'])} / {f(eval_info['recall'])}"],
                            ["ROC-AUC", f(eval_info.get("roc_auc"))],
                            ["IoU / Dice", f"{f(eval_info.get('iou'))} / {f(eval_info.get('dice'))}"]]))
        story.append(Paragraph("Values were measured on the held-out test split of the dataset the model was trained on and "
                               "may not hold for other image sources.", small))
    else:
        story.append(Paragraph("No evaluation results are available for the deployed model. Run the evaluation script to "
                               "produce them.", small))
    story += [Paragraph("Disclaimer", h2), Paragraph(DISCLAIMER, small)]
    doc.build(story)


def load_eval(checkpoint: Path) -> dict | None:
    p = checkpoint.parent / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None
