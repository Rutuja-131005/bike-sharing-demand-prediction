"""Update the DIY Project PPT template with Bike Sharing Demand Prediction details."""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).parent
TEMPLATE_PPTX = ROOT / "DIY_Project_ppt_template.pptx"
OUTPUT_PPTX = ROOT / "Bike_Sharing_Demand_Prediction_Updated.pptx"
METRICS_JSON = ROOT / "outputs" / "metrics_summary.json"
EDA_IMG = ROOT / "outputs" / "eda_insights.png"
RESULTS_IMG = ROOT / "outputs" / "model_results.png"
CODE_IMG = ROOT / "outputs" / "code_screenshot.png"

FONT_NAME = "Trebuchet MS"
DARK_SLATE = RGBColor(0x2C, 0x3C, 0x43)
BODY_TEXT = RGBColor(0x1E, 0x29, 0x3B)
MUTED_TEXT = RGBColor(0x47, 0x55, 0x69)
ACCENT_GREEN = RGBColor(0x2E, 0x94, 0x6B)
ACCENT_BLUE = RGBColor(0x2E, 0x83, 0xC3)
ACCENT_MINT = RGBColor(0x42, 0xD0, 0xA2)
CARD_BG = RGBColor(0xF8, 0xFA, 0xFC)
CARD_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
HIGHLIGHT_BG = RGBColor(0xEC, 0xFD, 0xF5)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def remove_shape(shape) -> None:
    """Remove a shape element cleanly from its slide XML tree."""
    el = shape._element
    parent = el.getparent()
    if parent is not None:
        parent.remove(el)


def style_run(run, size: int, color: RGBColor, bold: bool = False) -> None:
    run.font.name = FONT_NAME
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def set_slide_title(shape, title_text: str, left: float = 0.72, top: float = 0.50,
                    width: float = 8.80, height: float = 0.78, size: int = 32) -> None:
    shape.left = Inches(left)
    shape.top = Inches(top)
    shape.width = Inches(width)
    shape.height = Inches(height)
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = title_text
    style_run(r, size=size, color=DARK_SLATE, bold=True)


def add_bullets(tf, items: list[tuple[str, str]], font_size: int = 16,
                space_after: int = 10, line_spacing: float = 1.2) -> None:
    """Populate a text frame with bold-lead-in bullets (no Wingdings glitches)."""
    tf.clear()
    tf.word_wrap = True
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        if lead:
            r_bullet = p.add_run()
            r_bullet.text = "▪  "
            style_run(r_bullet, size=font_size, color=ACCENT_GREEN, bold=True)
            r_lead = p.add_run()
            r_lead.text = lead + " "
            style_run(r_lead, size=font_size, color=DARK_SLATE, bold=True)
            r_body = p.add_run()
            r_body.text = body
            style_run(r_body, size=font_size, color=BODY_TEXT, bold=False)
        else:
            r_sub = p.add_run()
            r_sub.text = "    •  " + body
            style_run(r_sub, size=max(13, font_size - 1), color=MUTED_TEXT, bold=False)


def add_card(slide, left: float, top: float, width: float, height: float,
             title: str, body: str, accent: RGBColor = ACCENT_GREEN,
             title_size: int = 15, body_size: int = 13) -> None:
    """Add a rounded card with a top accent bar and clean title/body copy."""
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = CARD_BORDER
    card.line.width = Pt(1)

    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left + 0.08), Inches(top + 0.06), Inches(width - 0.16), Inches(0.06)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(
        Inches(left + 0.16), Inches(top + 0.18), Inches(width - 0.32), Inches(height - 0.28)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    p1 = tf.paragraphs[0]
    p1.space_after = Pt(5)
    r1 = p1.add_run()
    r1.text = title
    style_run(r1, size=title_size, color=DARK_SLATE, bold=True)

    p2 = tf.add_paragraph()
    p2.line_spacing = 1.18
    r2 = p2.add_run()
    r2.text = body
    style_run(r2, size=body_size, color=BODY_TEXT, bold=False)


def build_slide_1(slide) -> None:
    # [0] Text Placeholder 1 (Student Name), [1] Title 3, [2] Text Placeholder 1 (textbox)
    ph_student = slide.shapes[0]
    title_shape = slide.shapes[1]
    subtitle_box = slide.shapes[2]

    title_shape.left = Inches(6.55)
    title_shape.top = Inches(1.85)
    title_shape.width = Inches(5.45)
    title_shape.height = Inches(0.48)
    tf = title_shape.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = "PROJECT TITLE"
    style_run(r, size=15, color=ACCENT_GREEN, bold=True)

    subtitle_box.left = Inches(6.55)
    subtitle_box.top = Inches(2.38)
    subtitle_box.width = Inches(5.55)
    subtitle_box.height = Inches(1.85)
    tf2 = subtitle_box.text_frame
    tf2.clear()
    tf2.word_wrap = True
    p_main = tf2.paragraphs[0]
    p_main.alignment = PP_ALIGN.LEFT
    p_main.space_after = Pt(10)
    r_main = p_main.add_run()
    r_main.text = "Bike Sharing Demand Prediction"
    style_run(r_main, size=34, color=DARK_SLATE, bold=True)

    p_sub = tf2.add_paragraph()
    p_sub.alignment = PP_ALIGN.LEFT
    r_sub = p_sub.add_run()
    r_sub.text = "Hourly Rental Forecasting Using Weather & Temporal Features"
    style_run(r_sub, size=15, color=MUTED_TEXT, bold=False)

    ph_student.left = Inches(6.55)
    ph_student.top = Inches(4.55)
    ph_student.width = Inches(5.25)
    ph_student.height = Inches(1.05)
    tf3 = ph_student.text_frame
    tf3.clear()
    tf3.word_wrap = True
    ps1 = tf3.paragraphs[0]
    ps1.alignment = PP_ALIGN.LEFT
    ps1.space_after = Pt(6)
    rs1 = ps1.add_run()
    rs1.text = "Submitted by: [Student Name]"
    style_run(rs1, size=18, color=ACCENT_GREEN, bold=True)

    ps2 = tf3.add_paragraph()
    ps2.alignment = PP_ALIGN.LEFT
    rs2 = ps2.add_run()
    rs2.text = "Dataset: Seoul Bike Sharing (8,760 Hourly Records)"
    style_run(rs2, size=13, color=MUTED_TEXT, bold=False)


def build_slide_2(slide) -> None:
    # Keep Picture 4 (lightbulb at L=8.74) and Picture 5 (footer logo)
    body_ph = slide.shapes[0]
    title_ph = slide.shapes[1]

    set_slide_title(title_ph, "PROBLEM STATEMENT", left=0.75, top=0.55, width=7.80, height=0.78)

    body_ph.left = Inches(0.75)
    body_ph.top = Inches(1.55)
    body_ph.width = Inches(7.70)
    body_ph.height = Inches(5.00)
    add_bullets(
        body_ph.text_frame,
        [
            (
                "Core Problem:",
                "Predict the number of bikes rented from a bike-sharing system at a given time based on weather conditions, day of the week, and time of day.",
            ),
            (
                "Project Purpose:",
                "Build a predictive ML model to accurately forecast hourly rental demand, optimize station bike allocation, and improve overall system efficiency.",
            ),
            (
                "Key Objectives:",
                "",
            ),
            (
                "",
                "Understand the fundamentals of bike-sharing systems and their role in sustainable urban mobility.",
            ),
            (
                "",
                "Quantify how temperature, seasonal trends, holidays, and commute hours drive rental spikes.",
            ),
            (
                "",
                "Minimize dock shortages during rush hours and reduce idle fleet capacity off-peak.",
            ),
        ],
        font_size=16,
        space_after=9,
        line_spacing=1.18,
    )


def build_slide_3(slide, metrics: dict) -> None:
    # [0] Title 2, [1] Picture 4, [2] Picture 5
    title_ph = slide.shapes[0]
    set_slide_title(title_ph, "PROJECT DESCRIPTION", left=0.72, top=0.45, width=8.50, height=0.75)

    ds = metrics["dataset"]
    card_left_text = (
        f"• {ds['rows']:,} hourly records across {ds['cols']} attributes ({ds['date_min']} to {ds['date_max']}), 0 nulls.\n"
        f"• Target (Rented Bike Count): mean {ds['mean_demand']:.1f}, median {ds['median_demand']:.1f}, max {ds['max_demand']:,} bikes/hr.\n"
        "• Weather & calendar inputs: temperature, humidity, wind, visibility, dew point, solar radiation, rain, snow, season, holiday."
    )
    card_right_text = (
        "• Feature Engineering: derived Month, DayOfWeek, IsWeekend, and cyclical HourSin / HourCos encodings.\n"
        f"• Preprocessing: StandardScaler (numeric) + OneHotEncoder (categorical) in an 80/20 split ({metrics['train_size']:,} train / {metrics['test_size']:,} test).\n"
        "• Model Benchmarking: evaluated 5 regressors (HistGradientBoosting, Extra Trees, Random Forest, Decision Tree, Ridge)."
    )

    add_card(
        slide, left=0.72, top=1.28, width=5.15, height=2.42,
        title="1. Dataset & Exploratory Scope",
        body=card_left_text,
        accent=ACCENT_BLUE,
        title_size=15,
        body_size=12,
    )
    add_card(
        slide, left=6.05, top=1.28, width=5.15, height=2.42,
        title="2. Feature Engineering & ML Pipeline",
        body=card_right_text,
        accent=ACCENT_GREEN,
        title_size=15,
        body_size=12,
    )

    # EDA chart at bottom center-left (11.2 x 4.2 aspect ratio -> W=7.75, H=2.91)
    slide.shapes.add_picture(str(EDA_IMG), Inches(1.70), Inches(3.88), width=Inches(7.75))


def build_slide_4(slide) -> None:
    # [0] Text Placeholder 1, [1] Title 3, [2] Picture 5
    body_ph = slide.shapes[0]
    title_ph = slide.shapes[1]
    set_slide_title(title_ph, "WHO ARE THE END USERS?", left=0.72, top=0.50, width=9.80, height=0.78)
    remove_shape(body_ph)

    users = [
        (
            "Bike-Sharing Operators & Fleet Managers",
            "Forecast hourly station demand ahead of morning (8 AM) and evening (6 PM) commute peaks to guide proactive truck rebalancing.",
            ACCENT_GREEN,
        ),
        (
            "Urban Mobility & City Planners",
            "Determine optimal docking station locations, rack capacities, and cycling infrastructure expansion aligned with seasonal demand.",
            ACCENT_BLUE,
        ),
        (
            "Maintenance & Field Operations Teams",
            "Schedule routine bike inspections, repairs, and logistics during predictable low-utilization windows (late night or winter rain).",
            ACCENT_MINT,
        ),
        (
            "Daily Commuters & City Tourists",
            "Experience reliable bike availability and fewer empty stations or full-dock drop-off delays across peak travel hours.",
            DARK_SLATE,
        ),
    ]

    coords = [(0.72, 1.55), (5.85, 1.55), (0.72, 4.15), (5.85, 4.15)]
    for (title, body, accent), (lx, ty) in zip(users, coords):
        add_card(
            slide, left=lx, top=ty, width=4.90, height=2.30,
            title=title, body=body, accent=accent, title_size=17, body_size=14
        )


def build_slide_5(slide) -> None:
    # [0] Picture 5 (footer), [1] Picture 1 (cartoon bottom-left L=0.06..1.95), [2] Text Placeholder 6, [3] Title 8
    body_ph = slide.shapes[2]
    title_ph = slide.shapes[3]
    set_slide_title(title_ph, "TECHNOLOGY USED", left=0.72, top=0.48, width=7.00, height=0.78)
    remove_shape(body_ph)

    tech_cards = [
        (
            "Core Language & Runtime",
            "Python 3.13 — modular pipeline for data loading, feature engineering, model evaluation, and artifact generation.",
            ACCENT_GREEN,
        ),
        (
            "Data Processing & Math",
            "Pandas 2.3 & NumPy — CSV ingestion, datetime parsing, cyclical trigonometric hour encoding, and aggregations.",
            ACCENT_BLUE,
        ),
        (
            "Machine Learning & Preprocessing",
            "Scikit-learn 1.8 — ColumnTransformer, StandardScaler, OneHotEncoder, Pipeline, HistGradientBoosting, ExtraTrees, RandomForest, Ridge.",
            ACCENT_MINT,
        ),
        (
            "Visualization & Presentation",
            "Matplotlib, Pillow (PIL) & python-pptx — evaluation plots, permutation importance charts, code capture, and automated deck updates.",
            DARK_SLATE,
        ),
    ]

    coords = [(2.25, 1.55), (6.80, 1.55), (2.25, 4.15), (6.80, 4.15)]
    for (title, body, accent), (lx, ty) in zip(tech_cards, coords):
        add_card(
            slide, left=lx, top=ty, width=4.30, height=2.30,
            title=title, body=body, accent=accent, title_size=16, body_size=13
        )


def build_slide_6(slide, metrics: dict) -> None:
    # [0] Picture 4 (footer), [1] Title 3 ('RESULTS '), [2] TB, [3] TB, [4] TB (' Demo Link'), [5] Text Placeholder 1
    set_slide_title(slide.shapes[1], "RESULTS", left=0.72, top=0.38, width=4.50, height=0.72)

    demo_tb = slide.shapes[4]
    for sh in [slide.shapes[2], slide.shapes[3], slide.shapes[5]]:
        remove_shape(sh)

    # Model Evaluation Table at top
    models = metrics["models"]
    rows = len(models) + 1
    cols = 5
    table_shape = slide.shapes.add_table(
        rows, cols, Inches(0.72), Inches(1.18), Inches(10.50), Inches(1.68)
    )
    table = table_shape.table
    for row in table.rows:
        row.height = Inches(0.28)
    col_widths = [Inches(3.20), Inches(1.60), Inches(1.75), Inches(1.75), Inches(2.20)]
    for ci, w in enumerate(col_widths):
        table.columns[ci].width = w

    headers = ["Model", "R² Score", "RMSE (Bikes/hr)", "MAE (Bikes/hr)", "Notes"]
    for ci, h in enumerate(headers):
        cell = table.cell(0, ci)
        cell.margin_top = Inches(0.03)
        cell.margin_bottom = Inches(0.03)
        cell.fill.solid()
        cell.fill.fore_color.rgb = DARK_SLATE
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.clear()
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        style_run(r, size=12, color=WHITE, bold=True)

    for ri, m in enumerate(models, 1):
        is_best = m["Model"] == metrics["best_model"]
        bg = HIGHLIGHT_BG if is_best else (WHITE if ri % 2 == 1 else CARD_BG)
        note = "Best Model (Selected)" if is_best else "Baseline / Comparison"
        vals = [m["Model"], f"{m['R2']:.4f}", f"{m['RMSE']:.2f}", f"{m['MAE']:.2f}", note]
        for ci, val in enumerate(vals):
            cell = table.cell(ri, ci)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.clear()
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if ci in (1, 2, 3) else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            style_run(
                r,
                size=11,
                color=ACCENT_GREEN if is_best else BODY_TEXT,
                bold=is_best,
            )

    # Bottom-left: Code + terminal screenshot (1180x740 -> W=4.85, H=3.04)
    slide.shapes.add_picture(str(CODE_IMG), Inches(0.72), Inches(3.05), width=Inches(4.85))

    # Bottom-right: Model comparison & scatter chart (11.2x4.3 -> W=5.55, H=2.13)
    slide.shapes.add_picture(str(RESULTS_IMG), Inches(5.75), Inches(3.05), width=Inches(5.55))

    # Concise key insight callout right below the results plot
    best = models[0]
    insight_tb = slide.shapes.add_textbox(Inches(5.75), Inches(5.26), Inches(5.55), Inches(0.84))
    tf_in = insight_tb.text_frame
    tf_in.word_wrap = True
    p_in = tf_in.paragraphs[0]
    p_in.line_spacing = 1.15
    r1 = p_in.add_run()
    r1.text = "Key Finding: "
    style_run(r1, size=12, color=ACCENT_GREEN, bold=True)
    r2 = p_in.add_run()
    r2.text = (
        f"{best['Model']} explains {best['R2']*100:.2f}% of hourly demand variance "
        f"(MAE {best['MAE']:.1f} bikes). Temperature (°C) and Hour are the top predictors."
    )
    style_run(r2, size=12, color=BODY_TEXT, bold=False)

    # Demo Link box cleanly positioned above footer on a single line
    demo_tb.left = Inches(0.72)
    demo_tb.top = Inches(6.36)
    demo_tb.width = Inches(10.50)
    demo_tb.height = Inches(0.42)
    tf_demo = demo_tb.text_frame
    tf_demo.clear()
    tf_demo.word_wrap = True
    pd_ = tf_demo.paragraphs[0]
    r_d1 = pd_.add_run()
    r_d1.text = "Demo Link: "
    style_run(r_d1, size=13, color=RGBColor(0x00, 0x70, 0xC0), bold=True)
    r_d2 = pd_.add_run()
    r_d2.text = "[Add Hosted Demo / Notebook URL]   |   Script: train_model.py (80/20 Split)"
    style_run(r_d2, size=12, color=MUTED_TEXT, bold=False)


def build_slide_7(slide) -> None:
    # Remove stray '.' placeholders and empty team textboxes; keep Title 1 and Picture 14
    title_ph = slide.shapes[0]
    to_remove = [sh for sh in slide.shapes if sh != title_ph and not sh.shape_type == 13]
    for sh in to_remove:
        remove_shape(sh)

    title_ph.left = Inches(0.80)
    title_ph.top = Inches(2.35)
    title_ph.width = Inches(10.20)
    title_ph.height = Inches(1.10)
    tf = title_ph.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "Thank You"
    style_run(r, size=52, color=DARK_SLATE, bold=True)

    sub = slide.shapes.add_textbox(Inches(0.80), Inches(3.55), Inches(10.20), Inches(1.10))
    tf2 = sub.text_frame
    tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    p2.alignment = PP_ALIGN.CENTER
    p2.space_after = Pt(6)
    r2 = p2.add_run()
    r2.text = "Bike Sharing Demand Prediction"
    style_run(r2, size=22, color=ACCENT_GREEN, bold=True)

    p3 = tf2.add_paragraph()
    p3.alignment = PP_ALIGN.CENTER
    r3 = p3.add_run()
    r3.text = "Questions & Discussion"
    style_run(r3, size=16, color=MUTED_TEXT, bold=False)


def main() -> None:
    metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    prs = Presentation(str(TEMPLATE_PPTX))

    build_slide_1(prs.slides[0])
    build_slide_2(prs.slides[1])
    build_slide_3(prs.slides[2], metrics)
    build_slide_4(prs.slides[3])
    build_slide_5(prs.slides[4])
    build_slide_6(prs.slides[5], metrics)
    build_slide_7(prs.slides[6])

    prs.save(str(OUTPUT_PPTX))
    print("Saved updated presentation to:", OUTPUT_PPTX)


if __name__ == "__main__":
    main()
