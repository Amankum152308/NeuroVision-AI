from __future__ import annotations

from io import BytesIO
from typing import Any


def create_scan_report(
    scan: dict[str, Any],
    checkpoint_available: bool,
    inference: dict[str, Any] | None = None,
    evaluation: dict[str, Any] | None = None,
) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    output = BytesIO()
    document = SimpleDocTemplate(output, pagesize=letter, title="NeuroVision AI Research Report")
    styles = getSampleStyleSheet()
    metadata = scan.get("metadata") or {}
    evaluation_metrics = evaluation.get("metrics") if evaluation and evaluation.get("available") else None
    metric_text = "Not available"
    if evaluation_metrics:
        metric_text = f"Dice {evaluation_metrics['dice']:.4f} · IoU {evaluation_metrics['iou']:.4f}"
        if evaluation_metrics.get("hd95_mm") is not None:
            metric_text += f" · HD95 {evaluation_metrics['hd95_mm']:.2f} mm"
    rows = [
        ["Field", "Value"],
        ["Scan reference", scan["id"][:8]],
        ["Uploaded file", scan["filename"]],
        ["Format", metadata.get("format", "Unavailable")],
        ["Dimensions", " x ".join(str(value) for value in metadata.get("dimensions", [])) or "Unavailable"],
        ["Voxel spacing (mm)", ", ".join(str(value) for value in metadata.get("voxel_spacing_mm", [])) or "Not available"],
        ["Processing status", scan["status"]],
        ["Model status", f"Checkpoint available · {inference['model_version']}" if inference else ("Checkpoint available; inference not confirmed" if checkpoint_available else "Not trained")],
        ["Segmentation status", "Completed" if inference else "Not generated"],
        ["Tumour volume (mL)", f"{inference['tumour_volume_ml']:.4f}" if inference else "Not calculated"],
        ["Evaluation metrics", metric_text],
    ]
    table = Table(rows, colWidths=[155, 340], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#143746")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F2F7F8")),
        ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#1B3038")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CDD9DD")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story = [
        Paragraph("NeuroVision AI — Research Scan Report", styles["Title"]),
        Paragraph("Generated from locally stored scan metadata.", styles["Normal"]),
        Spacer(1, 18),
        table,
        Spacer(1, 20),
        Paragraph(
            "<b>Educational research prototype only.</b> This software is not a clinical diagnostic system "
            "and must not be used to guide diagnosis or treatment. No segmentation or clinical metrics "
            "are reported unless produced by a verified model evaluation.",
            styles["BodyText"],
        ),
    ]
    document.build(story)
    return output.getvalue()
