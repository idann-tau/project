# -*- coding: utf-8 -*-
"""
make_summary.py — the three-page Hebrew summary of the shape-fitting work.

    python3 make_summary.py && soffice --headless --convert-to pdf summary.docx

The RTL handling is lifted from make_report.py, which documents the two
OOXML traps in full. Repeated here only as far as needed:

  w:rtl goes on every RUN, not just the paragraph. LibreOffice papers over a
  missing one with the Unicode bidi algorithm, so a PDF built this way looks
  right while Word shows the words reversed.

  No w:jc anywhere. In a bidi paragraph OOXML reads "right" as the END side,
  which resolves to the LEFT margin. The bidi default is already correct.

One thing this file adds: runs that contain no Hebrew are left LTR. A cell
holding "17.8" or "room.json" inside an RTL paragraph renders correctly as
an LTR island, and forcing w:rtl on it reorders the characters.
"""

import re

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

FONT = 'DejaVu Sans'
MONO = 'DejaVu Sans Mono'
GREY = RGBColor(0x55, 0x55, 0x55)
HEB = re.compile(r'[֐-׿]')

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.2)
sec.top_margin = sec.bottom_margin = Cm(1.9)
sec._sectPr.append(OxmlElement('w:bidi'))

st = doc.styles['Normal']
st.font.name = FONT
st.font.size = Pt(10)
st.element.rPr.rFonts.set(qn('w:cs'), FONT)
for _t in ('w:rtl', 'w:cs'):
    _e = OxmlElement(_t)
    _e.set(qn('w:val'), '1')
    st.element.rPr.append(_e)
st.paragraph_format.space_after = Pt(5)
st.paragraph_format.line_spacing = 1.14


def style_run(r, size, font=FONT, rtl=True):
    rPr = r._element.get_or_add_rPr()
    if rtl:
        for tag in ('w:rtl', 'w:cs'):
            e = OxmlElement(tag)
            e.set(qn('w:val'), '1')
            rPr.append(e)
    szCs = OxmlElement('w:szCs')
    szCs.set(qn('w:val'), str(int(size * 2)))
    rPr.append(szCs)
    r.font.name = font
    rPr.rFonts.set(qn('w:cs'), font)
    rPr.rFonts.set(qn('w:hAnsi'), font)
    return r


def bidi(p, center=False):
    pPr = p._p.get_or_add_pPr()
    b = OxmlElement('w:bidi')
    b.set(qn('w:val'), '1')
    pPr.append(b)
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return p


def para(text, bold=False, size=10, after=5, before=0, center=False,
         colour=None, font=FONT):
    p = doc.add_paragraph()
    bidi(p, center)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.space_before = Pt(before)
    r = p.add_run(text)
    r.bold = bold
    r.font.size = Pt(size)
    style_run(r, size, font, rtl=bool(HEB.search(text)))
    if colour:
        r.font.color.rgb = colour
    return p


def rule(p):
    pPr = p._p.get_or_add_pPr()
    bdr = OxmlElement('w:pBdr')
    bot = OxmlElement('w:bottom')
    bot.set(qn('w:val'), 'single')
    bot.set(qn('w:sz'), '6')
    bot.set(qn('w:space'), '3')
    bot.set(qn('w:color'), 'AAAAAA')
    bdr.append(bot)
    pPr.append(bdr)
    return p


def h1(text, before=11):
    return rule(para(text, bold=True, size=12, after=5, before=before))


def bullet(text, size=10):
    p = doc.add_paragraph()
    bidi(p)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.right_indent = Cm(0.5)
    p.paragraph_format.first_line_indent = Cm(-0.5)
    # U+200F RIGHT-TO-LEFT MARK before the bullet.
    #
    # "•" is a direction-neutral character. At the start of an RTL
    # paragraph the bidi algorithm resolves it from surrounding context and
    # puts it at the LEFT end of the line, where it reads as a dangling dot
    # rather than a bullet. The mark pins it to the right.
    r = p.add_run('\u200f•  ' + text)
    r.font.size = Pt(size)
    style_run(r, size, FONT, rtl=True)
    return p


def shade(cell, fill):
    sh = OxmlElement('w:shd')
    sh.set(qn('w:val'), 'clear')
    sh.set(qn('w:color'), 'auto')
    sh.set(qn('w:fill'), fill)
    cell._tc.get_or_add_tcPr().append(sh)


def table(rows, widths, bold_col=None, size=9.5):
    t = doc.add_table(rows=0, cols=len(rows[0]))
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.RIGHT
    t._tbl.tblPr.append(OxmlElement('w:bidiVisual'))
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for ci, val in enumerate(row):
            cells[ci].width = Cm(widths[ci])
            if ri == 0:
                shade(cells[ci], 'EEEEEE')
            p = cells[ci].paragraphs[0]
            s = str(val)
            heb = bool(HEB.search(s))
            if heb:
                bidi(p)
            else:
                # Numbers and identifiers stay LTR, paragraph and all, or
                # the digit groups and the +/- signs get reordered.
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.space_before = Pt(1.5)
            r = p.add_run(s)
            r.bold = (ri == 0) or (bold_col == ci and ri > 0)
            r.font.size = Pt(size)
            style_run(r, size, FONT, rtl=heb)
    return t


def note(text):
    return para(text, size=8.5, after=6, colour=GREY)


def code(text):
    # No bidi on a pure-ASCII block.
    #
    # An LTR RUN inside an RTL PARAGRAPH is still laid out right to left as
    # a unit, so "2.49, 1.40, 1.65" comes out "1.65, 1.40, 2.49" and an
    # arrow "->" is mirrored to "<-". Direction has to be set on the
    # paragraph, which is why every non-Hebrew cell below skips bidi()
    # rather than merely skipping w:rtl.
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.right_indent = Cm(0.4)
    r = p.add_run(text)
    r.font.size = Pt(8.5)
    style_run(r, 8.5, MONO, rtl=False)
    r.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
    return p


# ══════════════════════════════════════════════════════ page 1

para('איכון מצלמה מול מודל צורות של חדר', bold=True, size=15, after=1,
     center=True)
para('שיטה גיאומטרית ללא פיצ׳רים', size=11, after=5, center=True,
     colour=GREY)
para('פרויקט 3446  |  עידן ניב, אלהר ברנד  |  מנחה: פרופ׳ דן פלדמן  |  '
     'ספטמבר 2026', size=9, after=3, center=True, colour=GREY)

h1('1. תקציר', before=8)
para('בעקבות הפגישה עם המנחה הוסט הפרויקט משיטה מבוססת נקודות עניין לשיטה '
     'מבוססת צורות — shape fitting ושיטות low feature. במקום לחפש נקודות '
     'ולתאר אותן, בונים מודל מופשט של החדר מקופסאות ומלבנים עם מידות '
     'אמיתיות, ופותרים ממנו את תנוחת המצלמה.')
para('השיטה אינה משתמשת ב‑SIFT, בנקודות עניין, ב‑Gaussian Splatting, '
     'ברינדור או בכל רשת מאומנת. הקלט היחיד הוא מדידות במד לייזר ותצלומים.')
para('המערכת אומתה מול מד לייזר משלוש עמדות עצמאיות בחדר. שגיאת המיקום '
     'הממוצעת היא 11.4 ס״מ, והטובה ביותר 7.0 ס״מ.', bold=True)

h1('2. השיטה')
table([
    ['שלב', 'כלי', 'תוצר'],
    ['מדידות לייזר', 'room.json', 'מודל החדר: קופסאות ומלבנים במטרים'],
    ['תצלום', 'LSD', 'קטעי קו תת־פיקסליים'],
    ['סימון ידני', 'קליק לכל צלע', 'התאמה בין צלע במודל לקטע בתמונה'],
    ['אתחול', 'חיתוך צלעות', 'פינות וירטואליות, ואז PnP'],
    ['עידון', 'PnL', 'תנוחה סופית, שש דרגות חופש'],
], [3.0, 3.4, 9.9])
para('בשום שלב לא מסומנות פינות. מזרון מכסה את פינות מסגרת המיטה אך לא את '
     'הצלעות, ופינה משוערת גרועה מפינה חסרה: היא מושכת את הפתרון ונראית '
     'לפותר כמו תצפית תקינה. פינה חבויה מתקבלת בכל זאת, מחיתוך שתי הצלעות '
     'הנפגשות בה.')
para('הקליק אינו נדרש להיות מדויק. הוא בוחר איזה קטע שהגלאי מצא שייך לאיזו '
     'צלע במודל, והדיוק מגיע מההתאמה התת‑פיקסלית של הגלאי ולא ממיקום העכבר. '
     'נוסחת ה‑PnL אינה משתמשת בקצות הקטע הנצפה אלא רק בכיוונו ובהיסטו, ולכן '
     'צלע שמוסתרת בחלקה או יוצאת מהפריים עדיין מגבילה את התנוחה במלואה.')

h1('3. התוצאה')
table([
    ['פריים', 'נמדד (מ׳)', 'נפתר (מ׳)', 'שגיאה לפי ציר (ס״מ)', 'סה״כ'],
    ['06', '2.49, 1.40, 1.65', '2.43, 1.46, 1.80', '-5.7, +5.7, +15.8',
     '17.8'],
    ['07', '1.69, 1.64, 1.23', '1.66, 1.58, 1.24', '-3.3, -6.1, +0.8',
     '7.0'],
    ['08', '1.78, 2.14, 0.82', '1.72, 2.20, 0.78', '-6.3, +6.0, -4.0',
     '9.6'],
], [1.5, 4.2, 4.2, 4.4, 2.0], bold_col=4)
note('שגיאה ממוצעת 11.4 ס״מ. הטיה שיטתית (5.1- , 1.9+ , 4.2+) ס״מ, '
     'רעש (1.3, 5.6, 8.4) ס״מ.')
para('ההטיה בציר X עקבית בשלושת הפריימים עם פיזור של 1.3 ס״מ בלבד. זהו היסט '
     'הניתן לתיקון — ככל הנראה מיקום העדשה מול נקודת הייחוס של מד הלייזר — '
     'ולא רעש של השיטה.')

# ══════════════════════════════════════════════════════ page 2
doc.add_page_break()

h1('4. שני מדדים נוספים', before=0)
para('חזרתיות. שני סימונים ידניים עצמאיים של אותו פריים נתנו תנוחות '
     'במרחק 7 מילימטרים ו‑0.1 מעלות זו מזו.', bold=True)
para('זיהוי כשל. סימון תקין נותן שארית של כ‑8 פיקסלים; סימון שבו הוחלפו '
     'בטעות שני אובייקטים נתן 160 פיקסלים. הפרדה של פי 19 — המערכת מזהה את '
     'כישלונה בעצמה ואינה מחזירה תשובה שגויה בשקט.', bold=True)

h1('5. מדידות תומכות בסימולציה')
para('לפני העבודה על תצלומים אמיתיים נמדדו תכונות השיטה על נתונים '
     'סינתטיים, שבהם התנוחה האמיתית ידועה:')
table([
    ['מה נמדד', 'תוצאה'],
    ['קופסה מול מלבן שטוח, אותו טווח ורעש', 'קופסה טובה פי 2.3'],
    ['צלעות מול פינות בקליק', 'צלעות טובות פי 4.3'],
    ['PnL מול חיתוך צלעות לפינות', 'פי 1.5 בלבד'],
    ['עמידות להסתרה: 45% מכל צלע גלוי', '0.42 ס״מ'],
    ['מספר צלעות מינימלי', '3 לא שמיש, 4 → 0.55 ס״מ, 6 → 0.21 ס״מ'],
], [8.0, 8.3])
note('השורה השלישית חשובה: רוב הרווח מגיע מכך שמשתמשים בכל אורך הצלע במקום '
     'בקליק יחיד, ולא מהפותר עצמו. הפותר תורם בעיקר את העמידות להסתרה.')

h1('6. הממצא המרכזי: מודל העיוות')
para('התיקון המשמעותי ביותר לא היה אלגוריתמי. השגיאה מול מד הלייזר ירדה '
     'מ‑34.9 ס״מ ל‑11.4 ס״מ לאחר שאופסו מקדמי עיוות העדשה של המצלמה.',
     bold=True)
para('הסיבה: מצלמת טלפון מתקנת עיוות עדשה בתוכנה לפני שהתמונה נשמרת, ולכן '
     'העיוות הנותר אפסי וכל מודל שמותאם אליו מתאים את עצמו לרעש. הכיול '
     'הראשון הפיק \u200ek2 = -1.75\u200e ו‑\u200ek3 = +4.12\u200e, ערכים לא פיזיקליים שהזיזו נקודה '
     'בשולי הפריים ב‑144 פיקסלים.')
para('שלושה חשודים נבדקו ונשללו במדידה לפני שנמצא האשם:')
table([
    ['חשוד', 'כיצד נבדק', 'תוצאה'],
    ['המודל', 'מדידת לייזר נקודה־נקודה', 'תקין ל‑3 ס״מ'],
    ['סקאלת fx', 'סריקה 0.85 עד 1.20', 'תקין, 1.00 מיטבי'],
    ['מודל העיוות', 'איפוס המקדמים', '34.9 → 12.8 ס״מ'],
], [3.4, 6.2, 6.7], bold_col=2)
para('שגיאת ה‑RMS שהכיול מדווח על עצמו הייתה מטעה כאן, וחשוב לציין זאת: '
     'הכיול הגרוע דיווח RMS של 1.03 פיקסלים והטוב 1.66 — לפי מדד זה הישן '
     'עדיף. לפי הנתונים הנמדדים, הישן נתן 33.6 ס״מ והחדש 11.4. ראיה בלתי '
     'תלויה: הנקודה הראשית של הכיול החדש יושבת 2.8 פיקסלים ממרכז התמונה, '
     'מול 16.3 פיקסלים בישן.')

# ══════════════════════════════════════════════════════ page 3
doc.add_page_break()

h1('7. מגבלות ידועות', before=0)
para('המערכת מעדנת תנוחה, אינה מחפשת אותה. שלב ההתאמה האוטומטית דורש '
     'תנוחה התחלתית טובה לכ‑3 ס״מ. מעבר לכך צלע נועלת על קרש פרקט סמוך '
     'והתשובה זזה במרווח קרש אחד, 12 ס״מ.')
para('גבול זה נקבע על ידי המחזור של הטקסטורה ולא על ידי הגלאי: לצלע '
     'המקבילה לפרקט תמיד קיים קרש בתוך חצי מרווח, ולכן שער רחב מכניס את '
     'הקרש ושער צר מאבד את הצלע. אין כאן מה לכוונן.')
para('התאמה טובה לתמונה אינה ערובה לדיוק מטרי. פריים אחד נתן התאמה של '
     '3.3 פיקסלים ובכל זאת שגיאה של 62 ס״מ, לפני תיקון העיוות.')
para('בפריים טיפוסי נתמכות 4 עד 10 מתוך 24 צלעות המודל. זהו הגורם המגביל '
     'כרגע, ולא האלגוריתם.')
para('המודל מכסה פינה אחת של החדר. די בכך להוכחת היתכנות ולא לניווט: '
     'לוקליזציה מפינה אחת עובדת רק כשהפינה בשדה הראייה.')

h1('8. תוכן ההגשה')
table([
    ['תיקייה', 'תוכן'],
    ['code', 'room_model.py, rect_pnp.py, pnl.py, edge_fit.py, '
             'mark_edges.py, calibrate_camera.py'],
    ['model', 'room.json — מודל החדר;  camera_calibration.npz'],
    ['results', 'תצלומים, הטלות המודל עליהם, תנוחות וסימונים שמורים, '
                'validation.json'],
    ['figures', 'תצוגת המודל בתלת־ממד ובמבט־על, חישוב עמדת הצילום המיטבית'],
    ['video', 'הקלטות מסך של הריצות'],
], [2.6, 13.7])
para('כל מודול מריץ בדיקה עצמית (selftest) ללא מצלמה וללא חדר, '
     'ומדפיס את המדידות שעליהן נשען הדוח הזה.')
code('python3 room_model.py --view\n'
     'python3 mark_edges.py --camera 0\n'
     'python3 edge_fit.py --image FRAME --pose POSE --min-len 15 '
     '--truth X Y Z')

h1('9. המשך')
para('הצעד הבא הישיר הוא ההטיה של 5 ס״מ בציר X. היא עקבית בין הפריימים, '
     'כלומר ניתנת לזיהוי ולתיקון, ותוריד את השגיאה הממוצעת מיידית.')
para('מעבר לכך, הגורם המגביל הוא מספר הצלעות הנתמכות בפריים. פריים שתופס '
     'את המיטה, החלון ושני הפוסטרים יחד מעלה את המספר מ‑4 ל‑15; חישוב '
     'עמדות הצילום המיטביות מצורף בתיקיית figures.')
para('שלב הניווט דורש מודל של החדר כולו ולא של פינה אחת, ומעקב מפריים '
     'לפריים — שהוא גם מה שמספק באופן טבעי את התנוחה ההתחלתית שההתאמה '
     'האוטומטית זקוקה לה.')

doc.save('summary.docx')
print('wrote summary.docx')
