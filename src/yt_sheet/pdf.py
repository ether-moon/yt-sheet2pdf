from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Optional, Tuple

import cv2  # type: ignore
import img2pdf  # type: ignore
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _render_title_block(
    title: str,
    url: str,
    page_w: int,
    bg_color: Tuple[int, int, int] = (255, 255, 255),
) -> Optional[Image.Image]:
    lines: List[str] = []
    if title:
        lines.append(title)
    if url:
        lines.append(url)
    if not lines:
        return None

    margin_x = 40
    title_font = ImageFont.load_default()
    url_font = title_font
    _font_candidates = [
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/malgun.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    title_size = max(16, page_w // 60)
    url_size = max(12, page_w // 80)
    loaded = False
    for fp in _font_candidates:
        if Path(fp).exists():
            try:
                title_font = ImageFont.truetype(fp, title_size)
                url_font = ImageFont.truetype(fp, url_size)
                loaded = True
                break
            except Exception:
                continue
    if not loaded:
        title_font = ImageFont.load_default()
        url_font = title_font

    tmp = Image.new("RGB", (1, 1))
    draw = ImageDraw.Draw(tmp)
    y_cursor = 20
    for i, line in enumerate(lines):
        font = title_font if i == 0 and title else url_font
        bbox = draw.textbbox((0, 0), line, font=font)
        line_h = bbox[3] - bbox[1]
        y_cursor += line_h + 8

    y_cursor += 12
    block_h = y_cursor

    img = Image.new("RGB", (page_w, block_h), color=bg_color)
    draw = ImageDraw.Draw(img)
    bg_brightness = sum(bg_color) / 3
    title_fill = (255, 255, 255) if bg_brightness < 128 else (0, 0, 0)
    url_fill = (180, 180, 180) if bg_brightness < 128 else (80, 80, 80)

    y_cursor = 20
    for i, line in enumerate(lines):
        font = title_font if i == 0 and title else url_font
        fill = title_fill if i == 0 else url_fill
        draw.text((margin_x, y_cursor), line, font=font, fill=fill)
        bbox = draw.textbbox((0, 0), line, font=font)
        y_cursor += (bbox[3] - bbox[1]) + 8

    return img


def make_pdf(
    image_paths: List[Path],
    out_pdf: Path,
    page_size: str = "a4",
    page_orient: str = "auto",
    title: str = "",
    url: str = "",
) -> None:
    if not image_paths:
        raise RuntimeError("No images to create PDF.")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    if page_size == "none":
        _make_pdf_raw(image_paths, out_pdf)
        return

    DPI = 150
    if page_size == "a4":
        page_w = int(round(210 / 25.4 * DPI))
        page_h = int(round(297 / 25.4 * DPI))
    elif page_size == "letter":
        page_w = int(round(8.5 * DPI))
        page_h = int(round(11.0 * DPI))
    else:
        _make_pdf_raw(image_paths, out_pdf)
        return

    if page_orient == "landscape":
        page_w, page_h = page_h, page_w

    bg_color = (255, 255, 255)
    margin_x = 30
    margin_y = 30
    strip_gap = 14
    content_w = page_w - margin_x * 2

    title_block = _render_title_block(title, url, page_w, bg_color)
    title_block_h = title_block.size[1] if title_block is not None else 0

    strips: List[Image.Image] = []
    for p in image_paths:
        img_cv = cv2.imread(str(p))
        if img_cv is None:
            continue
        pil_img = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
        orig_w, orig_h = pil_img.size
        if orig_w != content_w:
            scale = content_w / orig_w
            pil_img = pil_img.resize((content_w, max(1, int(round(orig_h * scale)))), Image.LANCZOS)

        strip_arr = np.array(pil_img)
        gray = cv2.cvtColor(strip_arr, cv2.COLOR_RGB2GRAY)

        bg_med = float(np.median(gray))
        if bg_med < 128:
            gray = 255 - gray

        p5 = float(np.percentile(gray, 5))
        p95 = float(np.percentile(gray, 95))
        if p95 - p5 > 20:
            gray = np.clip(
                (gray.astype(np.float32) - p5) * 255.0 / (p95 - p5),
                0,
                255,
            ).astype(np.uint8)

        pil_img = Image.fromarray(gray).convert("RGB")
        strips.append(pil_img)

    if not strips:
        raise RuntimeError("No images to compose into PDF.")

    temp_dir = out_pdf.parent / f".pdf_compose_{out_pdf.stem}"
    temp_dir.mkdir(parents=True, exist_ok=True)
    composed: List[Path] = []

    def _save(canvas: Image.Image, num: int) -> Path:
        p = temp_dir / f"composed_{num:04d}.png"
        canvas.save(str(p), format="PNG")
        return p

    def _new_page() -> Image.Image:
        return Image.new("RGB", (page_w, page_h), color=bg_color)

    page_num = 0
    canvas = _new_page()
    y = margin_y

    if title_block is not None:
        canvas.paste(title_block, (0, y))
        y += title_block_h + strip_gap

    for strip in strips:
        sh = strip.size[1]
        if y + sh > page_h - margin_y and y > margin_y + (title_block_h + strip_gap if page_num == 0 and title_block is not None else 0):
            composed.append(_save(canvas, page_num))
            page_num += 1
            canvas = _new_page()
            y = margin_y
        canvas.paste(strip, (margin_x, y))
        y += sh + strip_gap

    composed.append(_save(canvas, page_num))

    with out_pdf.open("wb") as f:
        f.write(img2pdf.convert([str(p) for p in composed]))
    shutil.rmtree(temp_dir, ignore_errors=True)


def _make_pdf_raw(image_paths: List[Path], out_pdf: Path) -> None:
    with out_pdf.open("wb") as f:
        f.write(img2pdf.convert([str(p) for p in image_paths]))
