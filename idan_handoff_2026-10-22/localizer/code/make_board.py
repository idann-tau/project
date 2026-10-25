#!/usr/bin/env python3
"""
make_board.py - a printable calibration chessboard, with a way to check that
your printer did not resize it.

    python make_board.py                 -> chessboard_A4.pdf  (9x6 inner, 25 mm)
    python make_board.py --square 30     -> bigger squares

The board carries a 100 mm reference line.  Print at 100% / "actual size"
(NOT "fit to page"), then lay a ruler on that line.  If it is not 100 mm, every
distance in the calibration is wrong by the same factor and so is every metre
the tracker ever reports - so measure a square too and pass what you MEASURED
to calibrate_chain.py, not what you asked for.
"""
from __future__ import annotations
import argparse
from PIL import Image, ImageDraw

MM = 300.0 / 25.4          # pixels per mm at 300 dpi


def build(inner_cols, inner_rows, square_mm, dpi=300):
    cols, rows = inner_cols + 1, inner_rows + 1        # squares, not corners
    s = int(round(square_mm * dpi / 25.4))
    bw, bh = cols * s, rows * s
    margin = int(round(8 * dpi / 25.4))
    foot = int(round(30 * dpi / 25.4))
    W, H = bw + 2 * margin, bh + 2 * margin + foot

    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                x0, y0 = margin + c * s, margin + r * s
                d.rectangle([x0, y0, x0 + s - 1, y0 + s - 1], fill=0)
    d.rectangle([margin - 1, margin - 1, margin + bw, margin + bh], outline=0, width=2)

    # 100 mm reference line
    y = margin + bh + int(round(14 * dpi / 25.4))
    x0 = margin
    x1 = x0 + int(round(100 * dpi / 25.4))
    d.line([x0, y, x1, y], fill=0, width=4)
    for x in (x0, x1):
        d.line([x, y - 14, x, y + 14], fill=0, width=4)
    for t in range(10, 100, 10):
        x = x0 + int(round(t * dpi / 25.4))
        d.line([x, y - 7, x, y + 7], fill=0, width=2)
    d.text((x0, y + 24),
           f"this line is exactly 100 mm   |   each square {square_mm:g} mm   |   "
           f"{inner_cols} x {inner_rows} inner corners", fill=0)
    d.text((x0, y + 58),
           "print at 100% / actual size, then MEASURE a square and pass that "
           "number to calibrate_chain.py --square", fill=0)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cols", type=int, default=9, help="inner corners across")
    ap.add_argument("--rows", type=int, default=6, help="inner corners down")
    ap.add_argument("--square", type=float, default=20.0, help="square size, mm")
    ap.add_argument("-o", "--out", default="chessboard_A4.pdf")
    a = ap.parse_args()
    img = build(a.cols, a.rows, a.square)
    img.convert("RGB").save(a.out, "PDF", resolution=300.0)
    w_mm = (a.cols + 1) * a.square
    h_mm = (a.rows + 1) * a.square
    print(f"wrote {a.out}")
    print(f"  board {a.cols} x {a.rows} inner corners, "
          f"{a.square:g} mm squares  ->  {w_mm:.0f} x {h_mm:.0f} mm")
    # A4 printable area, allowing for typical printer margins
    PW, PH = 190.0, 277.0
    tot_w = w_mm + 2 * 8
    tot_h = h_mm + 2 * 8 + 30
    fits = ((tot_w <= PW and tot_h <= PH) or (tot_w <= PH and tot_h <= PW))
    print(f"  with margins and the reference line: {tot_w:.0f} x {tot_h:.0f} mm")
    if fits:
        orient = "portrait" if (tot_w <= PW and tot_h <= PH) else "landscape"
        print(f"  fits A4 in {orient}. Print at 100%, do NOT use 'fit to page'.")
    else:
        print("  WARNING: will not fit A4 at 100% - the printer will shrink it "
              "and the square size will be wrong. Use a smaller --square.")
    img.save(a.out.rsplit(".", 1)[0] + ".png")
    print(f"  also wrote {a.out.rsplit('.',1)[0]}.png")


if __name__ == "__main__":
    main()
