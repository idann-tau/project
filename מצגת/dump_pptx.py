#!/usr/bin/env python3
"""
dump_pptx.py — write every slide's text to slides.txt.

    python3 dump_pptx.py

Standard library only: a .pptx is a zip of XML, so this needs no python-pptx
and no Office. Writes `slides.txt` beside the presentation.
"""

import glob
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"

HERE = os.path.dirname(os.path.abspath(__file__))


def slide_no(name):
    m = re.search(r"slide(\d+)\.xml$", name)
    return int(m.group(1)) if m else 0


def text_of(xml_bytes):
    """Paragraph-by-paragraph text, so bullets stay on separate lines."""
    root = ET.fromstring(xml_bytes)
    lines = []
    for para in root.iter(A + "p"):
        run = "".join(t.text or "" for t in para.iter(A + "t"))
        run = run.strip()
        if run:
            lines.append(run)
    return lines


def tables_of(xml_bytes):
    """Table cells, row by row — the timetable slide is a table."""
    root = ET.fromstring(xml_bytes)
    out = []
    for tbl in root.iter(A + "tbl"):
        for tr in tbl.iter(A + "tr"):
            cells = []
            for tc in tr.iter(A + "tc"):
                cells.append(" ".join(
                    t.text or "" for t in tc.iter(A + "t")).strip())
            if any(cells):
                out.append(" | ".join(cells))
    return out


def main():
    files = sorted(glob.glob(os.path.join(HERE, "*.pptx")))
    if not files:
        print("no .pptx found next to this script")
        return 1
    src = files[0]
    out = os.path.join(HERE, "slides.txt")
    with zipfile.ZipFile(src) as z, open(out, "w", encoding="utf-8") as f:
        names = sorted((n for n in z.namelist()
                        if re.match(r"ppt/slides/slide\d+\.xml$", n)),
                       key=slide_no)
        f.write(f"{os.path.basename(src)} — {len(names)} slides\n")
        for n in names:
            data = z.read(n)
            f.write(f"\n{'=' * 60}\nSLIDE {slide_no(n)}\n{'=' * 60}\n")
            for line in text_of(data):
                f.write(line + "\n")
            rows = tables_of(data)
            if rows:
                f.write("\n  -- table --\n")
                for r in rows:
                    f.write("  " + r + "\n")
            # speaker notes, if any
            notes = n.replace("ppt/slides/", "ppt/notesSlides/notesSlide")
            notes = re.sub(r"notesSlideslide", "notesSlide", notes)
            if notes in z.namelist():
                nl = text_of(z.read(notes))
                nl = [x for x in nl if not x.isdigit()]
                if nl:
                    f.write("\n  -- notes --\n")
                    for x in nl:
                        f.write("  " + x + "\n")
    print(f"wrote {out}")
    print(f"{len(names)} slides")
    return 0


if __name__ == "__main__":
    sys.exit(main())
