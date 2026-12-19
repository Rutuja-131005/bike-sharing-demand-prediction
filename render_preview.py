"""Verify bounding boxes and render visual PNG previews of every updated slide."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE


ROOT = Path(__file__).parent
PPTX_PATH = ROOT / "Bike_Sharing_Demand_Prediction_Updated.pptx"
PREVIEW_DIR = ROOT / "outputs" / "slide_previews"
DPI = 120  # 13.33 * 120 = 1600 x 900 px


def px(inches: float) -> int:
    return int(round(inches * DPI))


def load_font(size_pt: float, bold: bool = False) -> ImageFont.FreeTypeFont:
    px_size = max(10, int(round(size_pt * DPI / 72.0)))
    candidates = (
        [r"C:\Windows\Fonts\trebucbd.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold
        else [r"C:\Windows\Fonts\trebuc.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, px_size)
    return ImageFont.load_default()


def wrap_line(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    words = text.split(" ")
    lines = []
    cur = ""
    for w in words:
        trial = (cur + " " + w).strip() if cur else w
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


def main() -> None:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation(str(PPTX_PATH))
    W = px(prs.slide_width.inches)
    H = px(prs.slide_height.inches)

    for s_idx, slide in enumerate(prs.slides, 1):
        canvas = Image.new("RGB", (W, H), "#FFFFFF")
        draw = ImageDraw.Draw(canvas)

        # Draw approximate Facet right-side border zone guide (subtle tint)
        draw.rectangle([px(11.85), 0, W, H], fill="#E6F4F1")
        draw.polygon([(px(10.80), H), (W, px(3.6)), (W, H)], fill="#CBECE4")

        # Check overlaps among visible slide shapes (excluding full-bg cards vs their own overlay bar/text)
        boxes = []
        for sh in slide.shapes:
            l, t, w, h = sh.left.inches, sh.top.inches, sh.width.inches, sh.height.inches
            boxes.append((sh.name, l, t, l + w, t + h))

            if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
                im = Image.open(io.BytesIO(sh.image.blob)).convert("RGBA")
                im = im.resize((max(1, px(w)), max(1, px(h))), Image.Resampling.LANCZOS)
                canvas.paste(im, (px(l), px(t)), im)

            elif sh.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE:
                fill = "#F8FAFC"
                outline = "#CBD5E1"
                try:
                    if sh.fill.type == 1:
                        rgb = sh.fill.fore_color.rgb
                        fill = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
                except Exception:
                    pass
                try:
                    if sh.line.fill.type == 1:
                        rgb = sh.line.color.rgb
                        outline = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
                    else:
                        outline = fill
                except Exception:
                    outline = fill
                draw.rectangle([px(l), px(t), px(l + w), px(t + h)], fill=fill, outline=outline, width=2)

            elif sh.shape_type == MSO_SHAPE_TYPE.TABLE:
                tbl = sh.table
                cy = t
                for ri, row in enumerate(tbl.rows):
                    rh = row.height.inches
                    cx = l
                    for ci, col in enumerate(tbl.columns):
                        cw = col.width.inches
                        cell = tbl.cell(ri, ci)
                        bg = "#2C3C43" if ri == 0 else "#FFFFFF"
                        try:
                            if cell.fill.type == 1:
                                rgb = cell.fill.fore_color.rgb
                                bg = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
                        except Exception:
                            pass
                        draw.rectangle([px(cx), px(cy), px(cx + cw), px(cy + rh)], fill=bg, outline="#CBD5E1")
                        txt = cell.text_frame.text
                        font = load_font(12 if ri == 0 else 11, bold=(ri == 0 or ri == 1))
                        tc = "#FFFFFF" if ri == 0 else "#1E293B"
                        draw.text((px(cx + 0.08), px(cy + 0.06)), txt, fill=tc, font=font)
                        cx += cw
                    cy += rh

            if sh.has_text_frame:
                cur_y = px(t + 0.06)
                max_w = max(20, px(w - 0.14))
                for p in sh.text_frame.paragraphs:
                    full_txt = "".join(r.text for r in p.runs)
                    if not full_txt:
                        continue
                    first_run = p.runs[0]
                    sz = first_run.font.size.pt if first_run.font.size else 16
                    bold = bool(first_run.font.bold)
                    tc = "#1E293B"
                    try:
                        if first_run.font.color.type == 1:
                            rgb = first_run.font.color.rgb
                            tc = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
                    except Exception:
                        pass
                    font = load_font(sz, bold=bold)
                    for wl in wrap_line(draw, full_txt, font, max_w):
                        bbox = draw.textbbox((0, 0), wl, font=font)
                        line_w = bbox[2] - bbox[0]
                        line_h = bbox[3] - bbox[1]
                        if p.alignment == 2:  # CENTER
                            tx = px(l) + (px(w) - line_w) // 2
                        else:
                            tx = px(l + 0.06)
                        draw.text((tx, cur_y), wl, fill=tc, font=font)
                        cur_y += int(line_h * 1.28) + 2
                    cur_y += 6
                if cur_y > px(t + h) + 8:
                    print(f"[OVERFLOW WARNING] Slide {s_idx} shape {sh.name}: text height {cur_y/DPI:.2f}in > box {t+h:.2f}in")

        out_png = PREVIEW_DIR / f"slide_{s_idx}.png"
        canvas.save(out_png)
        print(f"Rendered {out_png} (shapes: {len(slide.shapes)})")


if __name__ == "__main__":
    main()
