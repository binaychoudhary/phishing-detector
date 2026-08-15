"""
report_generator.py
---------------------
Generates a downloadable PDF report for each analyzed email using ReportLab.
"""

import os
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
)

REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "reports")


def generate_pdf_report(email_text, prediction, confidence, suspicious_keywords, recommendation):
    """
    Creates a PDF report for a single email analysis and returns the file path.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"report_{timestamp}.pdf"
    filepath = os.path.join(REPORTS_DIR, filename)

    doc = SimpleDocTemplate(filepath, pagesize=A4,
                             topMargin=2*cm, bottomMargin=2*cm,
                             leftMargin=2*cm, rightMargin=2*cm)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleStyle", parent=styles["Title"], textColor=colors.HexColor("#1a237e")
    )
    heading_style = ParagraphStyle(
        "HeadingStyle", parent=styles["Heading2"], textColor=colors.HexColor("#283593"),
        spaceBefore=12, spaceAfter=6
    )
    normal_style = styles["Normal"]

    elements = []

    elements.append(Paragraph("AI-Driven Phishing Email Detection Report", title_style))
    elements.append(Spacer(1, 0.5*cm))

    now = datetime.now()
    meta_data = [
        ["Date:", now.strftime("%d-%m-%Y")],
        ["Time:", now.strftime("%H:%M:%S")],
        ["Prediction:", "PHISHING EMAIL" if prediction == 1 else "LEGITIMATE EMAIL"],
        ["Confidence Score:", f"{confidence:.2f}%"],
    ]
    meta_table = Table(meta_data, colWidths=[4*cm, 10*cm])
    meta_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TEXTCOLOR", (1, 2), (1, 2),
         colors.red if prediction == 1 else colors.green),
        ("FONTNAME", (1, 2), (1, 2), "Helvetica-Bold"),
    ]))
    elements.append(meta_table)
    elements.append(Spacer(1, 0.5*cm))

    elements.append(Paragraph("Analyzed Email (Excerpt)", heading_style))
    excerpt = (email_text[:800] + "...") if len(email_text) > 800 else email_text
    excerpt = excerpt.replace("\n", "<br/>")
    elements.append(Paragraph(excerpt, normal_style))
    elements.append(Spacer(1, 0.5*cm))

    elements.append(Paragraph("Suspicious Keywords Detected", heading_style))
    if suspicious_keywords:
        elements.append(Paragraph(", ".join(suspicious_keywords), normal_style))
    else:
        elements.append(Paragraph("No suspicious keywords detected.", normal_style))
    elements.append(Spacer(1, 0.5*cm))

    elements.append(Paragraph("Recommendation", heading_style))
    elements.append(Paragraph(recommendation, normal_style))
    elements.append(Spacer(1, 1*cm))

    footer_style = ParagraphStyle(
        "FooterStyle", parent=styles["Normal"], fontSize=8, textColor=colors.grey
    )
    elements.append(Paragraph(
        "Generated automatically by AI-Driven Phishing Email Detection System "
        "(Minor Project). This report is for academic demonstration purposes only.",
        footer_style
    ))

    doc.build(elements)
    return filepath
