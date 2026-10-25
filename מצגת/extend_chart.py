#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extend_chart.py — put the three earlier phone positions into slide 7's chart.

The chart was three drone positions (check1-3), each broken into x, y, z plus
a total. The phone was measured earlier, on three OTHER positions, with the
same protocol and the same laser. Those three were only ever reported as a
mean (11.4 cm); the per-axis numbers are recovered from the session that
produced them and reconcile exactly with every published aggregate:

    phone mean      11.43 cm   -> reported 11.4
    drone mean      10.97 cm   -> reported 11.0
    common offset   (-5.4, 0.0, +4.7) cm  -> reported identically
    after removal    9.19 cm   -> reported 9.2

Run from the unpacked deck's directory.
"""
import re
import shutil
import sys
import zipfile
from io import BytesIO

CHART = "ppt/charts/chart2.xml"
BOOK = "ppt/embeddings/Microsoft_Excel_Worksheet1.xlsx"

CATS = ["check1", "check2", "check3", "טלפון 1", "טלפון 2", "טלפון 3"]
SERIES = {
    "x":           [-13.7, -7.7, 4.3, -5.7, -3.3, -6.3],
    "y":           [-5.1, 2.1, -2.4, 5.7, -6.1, 6.0],
    "z":           [6.4, 1.7, 7.3, 15.8, 0.8, -4.0],
    "שגיאה כוללת": [16.0, 8.2, 8.8, 17.7, 7.0, 9.6],
}
COL = {"x": "B", "y": "C", "z": "D", "שגיאה כוללת": "E"}
N = len(CATS)
LAST = N + 1  # spreadsheet row of the last data point


def str_cache(cats):
    pts = "".join(f'<c:pt idx="{i}"><c:v>{c}</c:v></c:pt>' for i, c in enumerate(cats))
    return (f'<c:cat><c:strRef><c:f>Sheet1!$A$2:$A${LAST}</c:f>'
            f'<c:strCache><c:ptCount val="{len(cats)}"/>{pts}</c:strCache>'
            f'</c:strRef></c:cat>')


def num_cache(col, vals):
    pts = "".join(f'<c:pt idx="{i}"><c:v>{v}</c:v></c:pt>' for i, v in enumerate(vals))
    return (f'<c:val><c:numRef><c:f>Sheet1!${col}$2:${col}${LAST}</c:f>'
            f'<c:numCache><c:formatCode>General</c:formatCode>'
            f'<c:ptCount val="{len(vals)}"/>{pts}</c:numCache>'
            f'</c:numRef></c:val>')


def patch_chart(path=CHART):
    x = open(path, encoding="utf-8").read()
    before = x

    # One <c:ser> per series. Replace each one's <c:cat> and <c:val> wholesale
    # rather than editing points in place: the point count, the sheet range and
    # the values all have to move together or PowerPoint silently shows stale
    # data from the cache.
    out, pos, n = [], 0, 0
    for m in re.finditer(r"<c:ser>.*?</c:ser>", x, re.S):
        ser = m.group(0)
        name = re.search(r"<c:tx>.*?<c:v>(.*?)</c:v>", ser, re.S).group(1)
        if name not in SERIES:
            sys.exit(f"unexpected series {name!r} — not editing blind")
        ser = re.sub(r"<c:cat>.*?</c:cat>", str_cache(CATS), ser, flags=re.S)
        ser = re.sub(r"<c:val>.*?</c:val>", num_cache(COL[name], SERIES[name]),
                     ser, flags=re.S)
        out.append(x[pos:m.start()])
        out.append(ser)
        pos = m.end()
        n += 1
    out.append(x[pos:])
    x = "".join(out)
    if n != 4:
        sys.exit(f"found {n} series, expected 4")

    # Smaller data labels: 24 bars instead of 12, so 10pt numbers collide.
    x = x.replace('<a:defRPr sz="1000" b="0" i="0" u="none" strike="noStrike">',
                  '<a:defRPr sz="700" b="0" i="0" u="none" strike="noStrike">')
    # And a little less space taken by each bar so the clusters stay separate.
    if "<c:gapWidth" in x:
        x = re.sub(r'<c:gapWidth val="\d+"/>', '<c:gapWidth val="60"/>', x)

    if x == before:
        sys.exit("chart unchanged — the patch matched nothing")
    open(path, "w", encoding="utf-8").write(x)
    print(f"  chart: {n} series now carry {N} categories")


def patch_workbook(path=BOOK):
    """Rewrite the sheet behind the chart so 'Edit Data' shows the real table."""
    zin = zipfile.ZipFile(path)
    names = zin.namelist()
    sheet = next((n for n in names if n.endswith("sheet1.xml")), None)
    if sheet is None:
        print("  workbook: no sheet1.xml, left alone")
        return

    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    hdr = ["", "x", "y", "z", "שגיאה כוללת"]
    rows = [f'<row r="1">' + "".join(
        f'<c r="{chr(65+i)}1" t="inlineStr"><is><t>{h}</t></is></c>'
        for i, h in enumerate(hdr) if h) + "</row>"]
    for r, cat in enumerate(CATS, start=2):
        cells = [f'<c r="A{r}" t="inlineStr"><is><t>{cat}</t></is></c>']
        for name, col in COL.items():
            cells.append(f'<c r="{col}{r}"><v>{SERIES[name][r-2]}</v></c>')
        rows.append(f'<row r="{r}">' + "".join(cells) + "</row>")
    new = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           f'<worksheet xmlns="{ns}"><dimension ref="A1:E{LAST}"/>'
           f'<sheetViews><sheetView workbookViewId="0"/></sheetViews>'
           f'<sheetFormatPr defaultRowHeight="15"/>'
           f'<sheetData>{"".join(rows)}</sheetData></worksheet>')

    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == sheet:
                data = new.encode("utf-8")
            zout.writestr(item, data)
    zin.close()
    open(path, "wb").write(buf.getvalue())
    print(f"  workbook: sheet rewritten, {N} rows")


def patch_slide(path="ppt/slides/slide7.xml"):
    """Two sentences stop being true once the phone is in the picture."""
    s = open(path, encoding="utf-8").read()
    edits = [
        ("שגיאה בכל עמדה של הרחפן, בס\"מ, לפי צירים",
         "שגיאה בכל עמדה, בס\"מ, לפי צירים. שלוש עמדות רחפן ושלוש עמדות טלפון"),
        ("השגיאה הכי גדולה, 16 ס\"מ, היא בעמדה check1, ורובה בציר x",
         "שש עמדות, טווח 7.0 עד 17.7 ס\"מ. אין עמדה אחת חריגה, "
         "והשגיאה הגדולה בכל מצלמה היא בציר אחר"),
    ]
    for old, new in edits:
        if old not in s:
            sys.exit(f"slide text not found, refusing to guess:\n  {old}")
        s = s.replace(old, new)
    open(path, "w", encoding="utf-8").write(s)
    print(f"  slide 7: {len(edits)} captions corrected")


if __name__ == "__main__":
    patch_chart()
    patch_workbook()
    patch_slide()
