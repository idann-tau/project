# -*- coding: utf-8 -*-
"""
make_report.py — builds the Hebrew progress report.

    python3 make_report.py && soffice --headless --convert-to pdf report.docx

Kept in the repository on purpose. The first version of this lived in /tmp,
which meant every correction to the report was a full retype.

Two things about Hebrew in OOXML that took several attempts to get right:

  Runs, not just paragraphs. Setting w:bidi and right alignment on the
  PARAGRAPH positions the block but leaves Word laying out the text inside
  each run left to right, so the words come out reversed. Every run needs
  w:rtl in its run properties. LibreOffice falls back on the Unicode bidi
  algorithm and renders it correctly either way, so a PDF built through
  LibreOffice hides the bug.

  No w:jc at all. In a bidi paragraph OOXML reads "left" and "right" as start
  and end rather than as physical sides, so w:jc="right" resolves to the LEFT
  margin -- setting it is what left-aligned the whole document. The bidi
  default is already the right margin. Verified by rendering all four
  variants side by side.
"""

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

FONT = 'DejaVu Sans'
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.3)
sec.top_margin = sec.bottom_margin = Cm(2.2)
sec._sectPr.append(OxmlElement('w:bidi'))

st = doc.styles['Normal']
st.font.name = FONT
st.font.size = Pt(10.5)
st.element.rPr.rFonts.set(qn('w:cs'), FONT)
for _t in ('w:rtl', 'w:cs'):
    _e = OxmlElement(_t)
    _e.set(qn('w:val'), '1')
    st.element.rPr.append(_e)
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.18


def rtl_run(r, size, font=FONT):
    rPr = r._element.get_or_add_rPr()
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


def rtl(p, center=False):
    pPr = p._p.get_or_add_pPr()
    b = OxmlElement('w:bidi')
    b.set(qn('w:val'), '1')
    pPr.append(b)
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return p


def para(text, bold=False, size=10.5, after=6, before=0, center=False,
         colour=None):
    p = doc.add_paragraph()
    rtl(p, center)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.space_before = Pt(before)
    r = p.add_run(text)
    r.bold = bold
    r.font.size = Pt(size)
    rtl_run(r, size)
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
    bot.set(qn('w:color'), '999999')
    bdr.append(bot)
    pPr.append(bdr)
    return p


def h1(text, before=15):
    return rule(para(text, bold=True, size=12.5, after=6, before=before))


def bullet(text, size=10.5):
    p = doc.add_paragraph()
    rtl(p)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.right_indent = Cm(0.55)
    p.paragraph_format.first_line_indent = Cm(-0.55)
    r = p.add_run('•  ' + text)
    r.font.size = Pt(size)
    rtl_run(r, size)
    return p


def shade(cell, fill):
    sh = OxmlElement('w:shd')
    sh.set(qn('w:val'), 'clear')
    sh.set(qn('w:color'), 'auto')
    sh.set(qn('w:fill'), fill)
    cell._tc.get_or_add_tcPr().append(sh)


def table(rows, widths, mono_col=None):
    t = doc.add_table(rows=0, cols=len(rows[0]))
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.RIGHT
    t._tbl.tblPr.append(OxmlElement('w:bidiVisual'))
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for ci, val in enumerate(row):
            cells[ci].width = Cm(widths[ci])
            if ri == 0:
                shade(cells[ci], 'EDEDED')
            p = cells[ci].paragraphs[0]
            rtl(p)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.space_before = Pt(2)
            fn = 'DejaVu Sans Mono' if (mono_col == ci and ri > 0) else FONT
            r = p.add_run(str(val))
            r.bold = (ri == 0)
            r.font.size = Pt(9.5 if fn != FONT else 10)
            rtl_run(r, 10, fn)
    return t


def note(text):
    return para(text, size=9, after=8, colour=RGBColor(0x66, 0x66, 0x66))


GREY = RGBColor(0x55, 0x55, 0x55)

para('להקת רחפנים — איכון מצלמה בזמן אמת מול מודל', bold=True, size=15.5,
     after=1, center=True)
para('Gaussian Splatting', bold=True, size=15.5, after=6, center=True)
para('מנחה: פרופ’ דן פלדמן  |  עידן ניב, אלהר ברנד  |  אוגוסט 2026',
     size=9.5, after=4, colour=GREY)

h1('1. תקציר', before=8)
para('הדוח מסכם את המשך מימוש ההנחיה: קירוב תמונת המצלמה בגאוסיאנים '
     'דו‑מימדיים, לקיחת השפיצים והשוואתם לגאוסיאנים התלת‑מימדיים של המודל '
     'בעזרת PnP. מאז הדוח הקודם אותרו ותוקנו שני ליקויים בתשתית שהשפיעו על '
     'כלל המדידות שקדמו להם, נבנתה מערכת הפועלת מול מצלמה חיה, ונמדדו חמישה '
     'מימושים שונים של שלב ההשוואה.')
para('המערכת עוקבת אחר תנועת המצלמה ומתקנת את עצמה מול המודל, בדיוק מעשי של '
     'כ‑12 ס"מ בממוצע (8 עד 22 ס"מ, תלוי בפיזור נקודות ההתחלה), הנובע מרוחב '
     'אגן ההתאמה הפוטומטרית על סריקה זו. שלב האיכון הגס — קביעת התנוחה '
     'הראשונה ללא ידע מוקדם — נמדד ואינו פתור; ראו סעיף 7.')

h1('2. התאמה להנחיה')
table([
    ['ההנחיה', 'המימוש', 'קובץ'],
    ['מודל Gaussian Splatting, ללא mesh', 'מלא — 1,066,157 גאוסיאנים',
     'gaussian_locator.py'],
    ['קירוב התמונה בגאוסיאנים דו‑מימדיים', 'מלא — ראו הערת השארית להלן',
     'image_gaussians.py'],
    ['לקיחת השפיצים', 'מלא — חזרתיות פי 7.1 מהמקרי',
     'peak_repeatability.py'],
    ['השוואה לגאוסיאנים התלת‑מימדיים', 'חמישה מימושים, נמדדו',
     'danny_method.py'],
    ['PnP דרך ||Ax+By+Cz||', 'מלא — שארית 1.36e-15', 'pnp_reduction.py'],
    ['ללא סמנים, ללא SIFT', 'מלא', '—'],
], [5.3, 5.6, 4.5], mono_col=2)
note('הערת השארית: שארית הקירוב תלויה במספר הרכיבים ואינה מספר יחיד. '
     'ב‑250 רכיבים, שהוא המספר שבו המערכת החיה עושה שימוש, השארית היא 49.9%; '
     'ב‑600 רכיבים 8.2%; וב‑1,200 רכיבים 0.5%. הדוח הקודם ציטט 0.5% ללא ציון '
     'מספר הרכיבים, וזו הצגה מטעה — הערך הרלוונטי לצינור העיבוד הוא הראשון.')
note('גלאי ה‑SIFT הוסר מן המאגר כולו; קריאה אליו מייצרת שגיאה מפורשת כדי '
     'למנוע חזרה בשוגג.')

h1('3. שני ליקויים בתשתית שאותרו ותוקנו')
para('שני הליקויים הבאים השפיעו על כלל המדידות שדווחו קודם לכן, ותוקנו:')
bullet('מנוע הרינדור לא מימש את אלגוריתם ה‑Gaussian Splatting במלואו: הוא '
       'דגם כל גאוסיאן בתשע נקודות במקום להעריכו על פני כל טביעת הרגל שלו, '
       'והרכיב את התמונה בממוצע משוקלל במקום בהרכבה מקדימה לאחור עם שקיפות '
       'מצטברת. הכיסוי היה 90% ברזולוציה נמוכה ו‑9% בלבד ברזולוציה גבוהה. '
       'מנוע חדש המממש EWA עם הרכבה מדויקת מגיע ל‑100% כיסוי בכל רזולוציה.')
bullet('אובייקט הסצנה ביצע כברירת מחדל מיזוג לתאים של 4 ס"מ, שהקטין את המודל '
       'מ‑1,066,157 גאוסיאנים ל‑93,826 בלבד, שהם 8.8% מן המודל, לפני כל '
       'שימוש בו.')
para('לאחר התיקון נבדק ישירות האם פונקציית ההתאמה הפוטומטרית ממוקסמת בתנוחה '
     'האמיתית. התשובה חיובית: השיא מתקבל בדיוק בתנוחה הנכונה בשלושת צירי '
     'ההזזה, בעוד שלפני התיקון הוא סטה בכ‑6 ס"מ. עם זאת, רוחב אגן המשיכה הוא '
     '30 עד 48 ס"מ בהזזה ו‑3 עד 13 מעלות בסיבוב — תנוחות רבות בסביבה זו '
     'מרונדרות כמעט זהות, וזהו חסם הדיוק המעשי על סריקה זו.')
note('הערת סקאלה: המודל משחזר את הקיר שלא שימש לקביעת הסקאלה כ‑2.545 מטר מול '
     '2.696 שנמדדו, ואת גובה החדר כ‑2.22 מטר מול 2.65 — הסריקה נקטעת בגובה. '
     'לפיכך כל מרחק המדווח כאן נושא שגיאה שיטתית של כ‑5 עד 6 אחוזים.')

h1('4. שלב ההשוואה — חמישה מימושים ומדידותיהם')
para('ההנחיה אינה מגדירה כיצד להשוות שפיץ דו‑מימדי לגאוסיאן תלת‑מימדי, '
     'ולפיכך מומשו ונמדדו חמש פרשנויות:')
table([
    ['הפרשנות', 'המימוש', 'התוצאה'],
    ['לפי מראה', 'מתאר צבע 7×7 סביב כל שפיץ', '1.2% התאמות נכונות'],
    ['לפי מראה', 'מתאר קונסטלציה לוג‑פולארי', '0.6% התאמות נכונות'],
    ['לפי גאומטריה', 'הצבעה במרחב (x, y, yaw)', 'התא הנכון במקום 17 מתוך 695'],
    ['PnP כהשוואה', 'היפותזת תנוחה וספירת התאמות',
     'התנוחה הנכונה במקום 21 עד 136'],
    ['לפי מיקום', 'זרימה אופטית בין רינדור לצילום',
     '13 עד 21 מסלולים מתוך 250'],
], [3.4, 6.0, 6.0])
para('מדידה ישירה של ההנחה שבבסיס השלב, על המודל המלא ועם משקולות הרכבה '
     'מדויקות מקדימה לאחור:', before=6)
bullet('הגאוסיאן הדומיננטי תורם 24.3% מן האור בשפיץ (חציון).')
bullet('נדרשים 13 גאוסיאנים כדי להסביר 90% מן האור בשפיץ.')
bullet('רק ב‑12% מן השפיצים קיים גאוסיאן יחיד התורם למעלה ממחצית האור.')
para('מיזוג המודל לגאוסיאנים גדולים יותר אינו משפר נתונים אלה, ואותה תופעה '
     'נמדדה בארבע סריקות של שני חדרים שונים. מכאן שמדובר במאפיין מבני של '
     'הייצוג — Gaussian Splatting מתאר משטח חלק באמצעות גאוסיאנים רבים '
     'החופפים זה לזה מעצם הגדרתו — ולא בפגם בסריקה מסוימת.')
note('יש לציין כי השפיצים עצמם יציבים: בהשוואה בין צילום אמיתי לרינדור מאותה '
     'תנוחה, 25% מהם חוזרים לעומת 3.5% המצופים באקראי — פי 7.1. הנחת המוצא '
     'שלפיה שפיצי הקירוב הגאוסיאני שורדים את ההחלקה, בניגוד לגלאי פינות, '
     'אוששה במדידה.')

h1('5. המערכת שנבנתה')
para('המערכת פועלת בשלושה שלבים משלימים:')
bullet('איכון גס (FIND): רשת של 1,548 נקודות מבט — 43 מיקומים, 12 זוויות '
       'סיבוב ושלוש זוויות הטיה — מרונדרת מראש פעם אחת ונשמרת לדיסק. חיפוש '
       'אורך 1.3 שניות במקום 40 עד 50 שניות קודם לכן. השלב מספק השערה בלבד; '
       'ראו סעיף 7.')
bullet('עידון (FIX): חיפוש דפוס נגזרת‑חופשי בשש דרגות חופש על ציון ההתאמה '
       'הפוטומטרית, על מודל מוקטן ומהיר, כאשר ההכרעה מתקבלת ברינדור המדויק.')
bullet('מעקב (TRACK): זרימה אופטית בין פריימים עוקבים, עם פתרון חוזר של אותה '
       'רדוקציית PnP על נקודות תלת‑ממד הנקראות ממפת העומק של המודל.')

h1('6. תוצאות ההרצה החיה')
table([
    ['מדד', 'ערך'],
    ['אחוז זמן ההרצה שבו הוחזקה תנוחה', '17%'],
    ['מספר קטעי מעקב רציפים', '7'],
    ['תנועה מרבית תוך כדי מעקב רציף', '38.2 ס"מ'],
    ['צעד חציוני בין פריימים', '2.6 עד 6.0 מ"מ'],
    ['פיזור העידון (תלוי בנקודות ההתחלה)', '8 עד 22 ס"מ'],
], [8.6, 6.8])
para('בחינה ויזואלית של המקרים שנדחו העלתה כי ציון ההתאמה מדרג נכונה בשלב '
     'העידון: התנוחות שדורגו גבוה תואמות את הקיר שהמצלמה רואה, והנמוכות '
     'שגויות. הסף שנקבע תחילה היה גבוה מדי משום שכויל מול צילום סטטי ומיושר '
     'ידנית, וכיולו מחדש על בסיס ההרצות החיות שיפר את אחוז ההחזקה.', before=6)

h1('7. האיכון הגס אינו פתור')
para('שלב האיכון הגס נבדק לראשונה כראוי מול עשר תנוחות מוחזקות, כאשר תמונת '
     'השאילתה עצמה מרונדרת מן המודל — כלומר ללא כל פער בין רינדור לצילום, '
     'המקרה הקל ביותר האפשרי:')
table([
    ['מדד', 'תוצאה'],
    ['כיוון מבט בשגיאה של עד 30 מעלות', '5 מתוך 10'],
    ['כיוון מבט בשגיאה של מעל 90 מעלות', '3 מתוך 10'],
    ['שגיאת מיקום', '13 עד 138 ס"מ'],
], [8.6, 6.8])
para('ציון ההתאמה אינו מבחין בין השניים: תשובה שגויה ב‑157 מעלות קיבלה +0.312 '
     'מול +0.339 של תשובה נכונה. השגיאות מרוכזות סביב 180 מעלות — חדר כמעט '
     'ריבועי עם קירות דומים הוא רב‑משמעי מתמונה אחת.', before=6)
para('נבדק גם הפתרון המתבקש, צבירת עדות על פני מספר פריימים תוך כדי תנועת '
     'המצלמה: ללא שיפור כלל — 3 מתוך 10 בשני המקרים. התשובות השגויות נתמכו '
     'על ידי 5 עד 6 פריימים מתוך 6, משום שהחדר אכן נראה זהה מן התנוחה ההפוכה '
     'פריים אחר פריים. הרב‑משמעות יציבה ולא רועשת, ותזוזה של סנטימטרים אינה '
     'שוברת אותה; לשם כך דרושה תנועה של מטרים או מקור אודומטריה.')
note('קבוצה אחרת, שעבדה על חדר אחר ובמימוש נפרד, הגיעה לאותה מסקנה: מנגנון '
     'האיכון הגס שלהם פותר תנוחה אחת מתוך 13, והכשלים מרוכזים אף הם סביב 180 '
     'מעלות. הם פותרים זאת באמצעות SIFT ואלבום תמונות מפתח המספק את התנוחה '
     'הראשונה. שני מימושים עצמאיים, שני חדרים, אותו כשל ואותה סיבה.')

h1('8. השוואה לספרות')
para('רוב השיטות המובילות בתחום — ובכללן GS-CPR, GSLoc ו‑GSplatLoc — הן '
     'שיטות עידון בלבד, המניחות תנוחה התחלתית גסה המתקבלת ממערכת חיצונית; '
     'שלב האיכון הגס אינו נפתר בהן. שתי השיטות הפועלות ללא תנוחה התחלתית, '
     '6DGS ו‑iGaussian, מבוססות על רשתות מאומנות.')
para('העבודה הקרובה ביותר למבנה שהותווה כאן היא GSVisLoc (מכון ויצמן '
     'ו‑NVIDIA, ICCV 2025): היא מקודדת סביבות מקומיות של גאוסיאנים '
     'תלת‑מימדיים, מתאימה אותן למאפייני התמונה, ופותרת PnP+RANSAC ולאחריו '
     'עידון מול המודל — כלומר בדיוק רצף השלבים שהוגדר במשימה זו. ההבדל '
     'היחיד: את שלב ההשוואה היא מבצעת באמצעות מקודד נלמד ולא באמצעות מתאר '
     'מתוכנן ידנית, ממצא העולה בקנה אחד עם חמשת המימושים שנבחנו כאן.')
note('הדיוק המדווח בעבודות אלו נמדד על תמונות בדיקה מתוך אותו מפגש צילום '
     'שממנו נבנה המודל — אותה מצלמה ואותה תאורה. התרחיש שנבחן כאן, שבו המודל '
     'נסרק מראש והמצלמה החיה שונה ופועלת בתנאי תאורה אחרים, קשה יותר מן '
     'המקובל במדדי ההשוואה בתחום.')

h1('9. סיכום והמשך')
para('שלושה מארבעת שלבי השיטה מומשו, נמדדו ופועלים: הקירוב הגאוסיאני, חילוץ '
     'השפיצים והרדוקציה לפתרון PnP. שלב ההשוואה נבחן בחמישה מימושים; אף אחד '
     'מהם לא הניב התאמות מספיקות על סריקה מסוג זה, ממצא המוסבר על ידי מדידת '
     'הדומיננטיות ומקבל חיזוק מכך שהעבודות המובילות מבצעות שלב זה באמצעות '
     'מקודד נלמד.')
para('בפועל, המערכת עוקבת אחר תנועת המצלמה ומתקנת את עצמה מול המודל בדיוק של '
     '8 עד 22 ס"מ לפי פיזור נקודות ההתחלה. האיכון הגס נמדד ונמצא בלתי מספק, וכך גם הפתרון המקובל עבורו; '
     'זהו כיום החסם המרכזי, והוא זהה לחסם שדווח על ידי קבוצה אחרת בחדר אחר.')
para('להמשך מוצעים שלושה כיוונים: סריקה איכותית יותר של החדר, אשר תצמצם '
     'ישירות את רוחב אגן ההתאמה; החלפת שלב ההשוואה במתאם צפוף מודרני מסוג '
     'MASt3R או RoMa, כפי שנעשה ב‑GS-CPR; ולעניין האיכון הגס — שימוש בתנועה '
     'ידועה של המצלמה על פני מטרים, שהיא המידע היחיד שנמדד כמסוגל לשבור את '
     'הרב‑משמעות של 180 מעלות.')

doc.save('report.docx')
print("saved report.docx")
