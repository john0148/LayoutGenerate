#!/usr/bin/env python3
"""
visualize_bboxes.py
-------------------
Draw predicted bounding boxes (+ labels) on a background image.
Each unique label gets a distinct, consistent color shared by both
the box border and the text badge.

Usage (standalone)
------------------
python visualize_bboxes.py \
    --background "background/Bien_Ba_Dong.png" \
    --predictions result.json \
    --output    "output_vis.png"

Usage (programmatic)
--------------------
from visualize_bboxes import visualize_predictions

result = {
    "persons": {"Person A": [45, 80, 310, 680], ...},
    "objects": {"book": [180, 310, 280, 440], ...},
}
visualize_predictions("background/Bien_Ba_Dong.png", result, "vis.png")
"""

from __future__ import annotations

import argparse
import colorsys
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


# ─────────────────────────────────────────────────────────────────────────────
# Color palette
# ─────────────────────────────────────────────────────────────────────────────

def _generate_palette(n: int) -> list[tuple[int, int, int]]:
    """
    Generate *n* visually distinct RGB colors using golden-ratio hue stepping.
    Colors are kept at high saturation and medium-high lightness for visibility
    on both light and dark backgrounds.
    """
    colors: list[tuple[int, int, int]] = []
    golden = 0.618033988749895
    hue = 0.0
    for _ in range(n):
        r, g, b = colorsys.hls_to_rgb(hue % 1.0, 0.55, 0.90)
        colors.append((round(r * 255), round(g * 255), round(b * 255)))
        hue += golden
    return colors


def build_color_map(labels: list[str]) -> dict[str, tuple[int, int, int]]:
    """Assign a stable color to every unique label (sorted for determinism)."""
    unique = sorted(set(labels))
    palette = _generate_palette(len(unique))
    return {label: palette[i] for i, label in enumerate(unique)}


# ─────────────────────────────────────────────────────────────────────────────
# Font loader
# ─────────────────────────────────────────────────────────────────────────────

def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Try to load a system TTF; fall back to Pillow's built-in bitmap font."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",           # macOS
        "C:/Windows/Fonts/arialbd.ttf",                  # Windows
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


# ─────────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ─────────────────────────────────────────────────────────────────────────────

def _contrasting_text_color(bg: tuple[int, int, int]) -> tuple[int, int, int]:
    """Return black or white depending on the luminance of *bg*."""
    r, g, b = bg
    luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255
    return (0, 0, 0) if luminance > 0.55 else (255, 255, 255)


def _draw_bbox(
    draw: ImageDraw.ImageDraw,
    bbox: list[int],
    label: str,
    color: tuple[int, int, int],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    border_width: int,
) -> None:
    """
    Draw a filled-border rectangle and a label badge above it.

    The badge background uses *color*; text is black or white for contrast.
    """
    x1, y1, x2, y2 = bbox

    # ── Bounding box border (multi-pixel via nested rectangles) ──────────────
    for offset in range(border_width):
        draw.rectangle(
            [x1 - offset, y1 - offset, x2 + offset, y2 + offset],
            outline=color,
        )

    # ── Label badge ──────────────────────────────────────────────────────────
    padding_x, padding_y = 6, 3

    # Measure text size (works for both FreeType and bitmap fonts)
    try:
        left, top, right, bottom = font.getbbox(label)
        text_w = right - left
        text_h = bottom - top
    except AttributeError:
        text_w, text_h = draw.textsize(label, font=font)  # Pillow < 10

    badge_w = text_w + 2 * padding_x
    badge_h = text_h + 2 * padding_y

    # Position badge above the box; clamp to image top if needed
    badge_y1 = max(0, y1 - badge_h - border_width)
    badge_y2 = badge_y1 + badge_h
    badge_x1 = x1
    badge_x2 = x1 + badge_w

    draw.rectangle([badge_x1, badge_y1, badge_x2, badge_y2], fill=color)
    text_color = _contrasting_text_color(color)
    draw.text(
        (badge_x1 + padding_x, badge_y1 + padding_y),
        label,
        fill=text_color,
        font=font,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def visualize_predictions(
    image_path: str,
    predictions: dict[str, dict[str, list[int]]],
    output_path: str = "output_vis.png",
    border_width: int = 3,
    font_size: int = 18,
) -> Image.Image:
    """
    Draw bounding boxes and labels on *image_path* and save to *output_path*.

    Parameters
    ----------
    image_path : str
        Path to the background image.
    predictions : dict
        Result dict from BBoxPredictorAgent, with structure::

            {
                "persons": {"Person A": [x1, y1, x2, y2], ...},
                "objects": {"book":     [x1, y1, x2, y2], ...},
            }

        A flat dict ``{"label": [x1, y1, x2, y2], ...}`` is also accepted.
    output_path : str, optional
        Where to save the visualisation (default: ``"output_vis.png"``).
    border_width : int, optional
        Thickness of the bounding box border in pixels (default: 3).
    font_size : int, optional
        Font size for labels (default: 18).

    Returns
    -------
    PIL.Image.Image
        The annotated image (also saved to *output_path*).
    """
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _load_font(font_size)

    # ── Flatten grouped or flat predictions ──────────────────────────────────
    flat: dict[str, list[int]] = {}
    if predictions and isinstance(next(iter(predictions.values())), dict):
        # Grouped format: {"persons": {...}, "objects": {...}}
        for group in predictions.values():
            flat.update(group)
    else:
        # Already flat: {"Person A": [...], "book": [...], ...}
        flat = predictions  # type: ignore[assignment]

    if not flat:
        print("Warning: no bounding boxes to draw.")
        img.save(output_path)
        return img

    # ── Assign colors ─────────────────────────────────────────────────────────
    color_map = build_color_map(list(flat.keys()))

    # ── Draw each bbox ────────────────────────────────────────────────────────
    for label, bbox in flat.items():
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            print(f"Warning: skipping '{label}' — invalid bbox {bbox!r}")
            continue
        _draw_bbox(draw, list(bbox), label, color_map[label], font, border_width)

    img.save(output_path)
    print(f"Visualisation saved to: {output_path}")
    return img


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualise predicted bounding boxes on a background image.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--background",
        required=True,
        help="Path to the background image.",
    )
    parser.add_argument(
        "--predictions",
        required=True,
        help=(
            "Path to a JSON file containing predictions.\n"
            "Accepted formats:\n"
            '  Grouped: {"persons": {"Person A": [x1,y1,x2,y2]}, "objects": {...}}\n'
            '  Flat:    {"Person A": [x1,y1,x2,y2], "book": [x1,y1,x2,y2]}'
        ),
    )
    parser.add_argument(
        "--output",
        default="output_vis.png",
        help="Output image path (default: output_vis.png).",
    )
    parser.add_argument(
        "--border-width",
        type=int,
        default=3,
        help="Bounding box border thickness in pixels (default: 3).",
    )
    parser.add_argument(
        "--font-size",
        type=int,
        default=18,
        help="Label font size (default: 18).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    with open(args.predictions, "r", encoding="utf-8") as f:
        predictions = json.load(f)

    visualize_predictions(
        image_path=args.background,
        predictions=predictions,
        output_path=args.output,
        border_width=args.border_width,
        font_size=args.font_size,
    )


if __name__ == "__main__":
    main()
