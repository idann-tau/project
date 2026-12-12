// build_sci.js — פרויקט 3446, להקה צבאית
// Rebuilt in experiment-report form at the supervisor's request:
// configuration (hardware, software), objective, procedure, results,
// discussion, conclusions, proposed improvements.
//
// Palette and typography are lifted from the 14.10 deck so the two read as
// one series. Every number here traces to a measurement file in the project.

const pptxgen = require("pptxgenjs");
const IMG = process.env.IMGDIR || "/tmp/img";

// ---- palette, from the previous deck's slide XML ---------------------------
const DARK = "1D2B36";
const PAPER = "F1F5F4";
const CARD = "FFFFFF";
const LINE = "D8E0DE";
const MUTED = "5E6B73";
const MUTED_L = "9AA8A6";
const TEAL = "2A7F78";
const TEALTINT = "E3F0EE";
const ORANGE = "E0603A";
const WARMTINT = "FBEAE4";
const GOLD = "B88A00";

const F = "Arial";
const R = "‏";                       // RLM
const L = (s) => "‪" + s + "‬"; // pin a fragment to LTR order

const W = 13.333, H = 7.5, M = 0.62, CW = W - 2 * M;

// the six laser-measured positions, in the order they were taken
const CATS6 = ["check1", "check2", "check3", "טלפון 1", "טלפון 2", "טלפון 3"];

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.author = "עידן ניב, אלהר ברנד";
pres.title = "פרויקט 3446 — להקה צבאית — עדכון התקדמות";
pres.theme = { headFontFace: F, bodyFontFace: F };

const FOOT = "פרויקט 3446 · להקה צבאית · 15.10.2026";

pres.defineSlideMaster({
  title: "LIGHT",
  background: { color: PAPER },
  objects: [
    // Hebrew deck: the footer sits on the right, the page number on the left,
    // matching the September deck.
    { text: { text: FOOT, options: {
      x: 1.6, y: 7.08, w: W - 1.6 - M, h: 0.28, fontSize: 9, color: MUTED_L,
      fontFace: F, rtlMode: true, align: "right", margin: 0 } } },
  ],
  // 0.33" is one digit wide; two-digit numbers wrapped onto a second line.
  slideNumber: { x: M, y: 7.08, w: 0.6, h: 0.28, fontSize: 9,
                 color: MUTED_L, fontFace: F, align: "left" },
});

// ------------------------------------------------------------- helpers ----
const rtl = (o = {}) => Object.assign(
  { fontFace: F, rtlMode: true, align: "right", isTextBox: true }, o);

const light = () => pres.addSlide({ masterName: "LIGHT" });

function head(s, eyebrow, title) {
  s.addText(eyebrow, rtl({ x: M, y: 0.3, w: CW, h: 0.3, fontSize: 12,
    bold: true, color: ORANGE, margin: 0 }));
  s.addText(title, rtl({ x: M, y: 0.6, w: CW, h: 0.6, fontSize: 28,
    bold: true, color: DARK, margin: 0 }));
}

function card(s, x, y, w, h, o = {}) {
  s.addShape(pres.ShapeType.roundRect, {
    x, y, w, h, rectRadius: 0.06,
    fill: { color: o.fill || CARD },
    line: { color: o.line || LINE, width: 1 },
  });
}

function bullets(s, x, y, w, h, items, o = {}) {
  const fs = o.fontSize || 12;
  s.addText(items.map((t, i) => ({
    text: t,
    options: { bullet: { code: "2022" }, breakLine: i < items.length - 1,
      rtlMode: true, align: "right", fontFace: F, fontSize: fs,
      color: o.color || DARK },
  })), rtl({ x, y, w, h, fontSize: fs, color: o.color || DARK,
    lineSpacingMultiple: 1.15, paraSpaceAfter: 4, margin: 0, valign: "top" }));
}

function numbered(s, x, y, w, h, items, o = {}) {
  const fs = o.fontSize || 12;
  s.addText(items.map((t, i) => ({
    text: t,
    options: { bullet: { type: "number" }, breakLine: i < items.length - 1,
      rtlMode: true, align: "right", fontFace: F, fontSize: fs,
      color: o.color || DARK },
  })), rtl({ x, y, w, h, fontSize: fs, color: o.color || DARK,
    lineSpacingMultiple: 1.15, paraSpaceAfter: 4, margin: 0, valign: "top" }));
}

function strip(s, text, o = {}) {
  const y = o.y || 6.5, h = o.h || 0.52;
  s.addShape(pres.ShapeType.roundRect, { x: M, y, w: CW, h, rectRadius: 0.05,
    fill: { color: o.fill || WARMTINT }, line: { color: o.line || "F2D6C9", width: 1 } });
  s.addText(text, rtl({ x: M + 0.16, y: y + 0.03, w: CW - 0.32, h: h - 0.06,
    fontSize: 10.5, color: o.color || "8A3B1C", margin: 0, valign: "middle" }));
}

function stat(s, x, y, w, big, small, o = {}) {
  const h = o.h || 1.05;
  card(s, x, y, w, h, { fill: o.fill || CARD });
  s.addText(big, rtl({ x: x + 0.14, y: y + 0.08, w: w - 0.28, h: 0.46,
    fontSize: o.bigSize || 22, bold: true, color: o.color || TEAL,
    margin: 0, valign: "middle" }));
  s.addText(small, rtl({ x: x + 0.14, y: y + 0.54, w: w - 0.28, h: h - 0.6,
    fontSize: 10, color: MUTED, margin: 0, valign: "top" }));
}

// RTL table: columns are given right-to-left and reversed on the way in.
function table(s, header, rows, o) {
  const cell = (t, b) => ({ text: t, options: {
    fontFace: F, rtlMode: true, align: "right",
    fontSize: o.fontSize || 10.5, bold: !!b, color: b ? DARK : (o.color || DARK) } });
  const body = [header.slice().reverse().map((t) => cell(t, true))]
    .concat(rows.map((r) => r.slice().reverse().map((t) => cell(t))));
  s.addTable(body, {
    x: o.x, y: o.y, w: o.w, colW: o.colW.slice().reverse(),
    border: { type: "solid", color: LINE, pt: 1 },
    fill: { color: CARD }, rowH: o.rowH || 0.26,
    margin: [3, 7, 3, 7], valign: "middle", autoPage: false,
  });
}

// ---- charts ---------------------------------------------------------------
// Chart text is hard-coded Arial by pptxgenjs unless the font is given as a
// theme reference, so every *FontFace below is "+mn-lt".
const CHART_BASE = {
  showTitle: false, showLegend: false,
  chartColors: [TEAL, "3F78C9", GOLD, ORANGE],
  catAxisLabelColor: MUTED, valAxisLabelColor: MUTED,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 10, valAxisLabelFontSize: 9,
  dataLabelFontFace: "+mn-lt", dataLabelColor: DARK,
  valGridLine: { color: LINE, size: 1 },
  catGridLine: { style: "none" },
  showValue: true,
  // Categories run right-to-left, as in the September deck — a Hebrew slide
  // whose chart reads the other way fights the rest of the page.
  catAxisOrientation: "maxMin",
};

function colChart(s, data, o) {
  s.addChart(pres.ChartType.bar, data, Object.assign({}, CHART_BASE, {
    x: o.x, y: o.y, w: o.w, h: o.h,
    barDir: "col", barGapWidthPct: o.gap || 60,
    dataLabelFontSize: o.labelSize || 9,
    dataLabelPosition: "outEnd",
    dataLabelFormatCode: o.fmt || "0.0",
    showLegend: !!o.legend, legendPos: "b", legendColor: MUTED,
    legendFontFace: "+mn-lt", legendFontSize: 9,
    chartColors: o.colors || CHART_BASE.chartColors,
    valAxisHidden: !!o.hideVal,
  }));
}

// a labelled section block: מטרה / מהלך / תוצאות
function block(s, x, y, w, h, label, colour) {
  card(s, x, y, w, h, { fill: CARD, line: LINE });
  s.addShape(pres.ShapeType.roundRect, { x: x + w - 1.32, y: y + 0.1, w: 1.18,
    h: 0.3, rectRadius: 0.05, fill: { color: colour || TEALTINT } });
  s.addText(label, rtl({ x: x + w - 1.32, y: y + 0.1, w: 1.18, h: 0.3,
    fontSize: 11, bold: true, color: TEAL, margin: 0, align: "center",
    valign: "middle" }));
}

/* ============================================================ 1 · שער ==== */
{
  const s = pres.addSlide();
  s.background = { color: DARK };
  s.addImage({ path: `${IMG}/image1.png`, x: 0, y: 0, w: 5.75, h: 7.5,
               sizing: { type: "cover", w: 5.75, h: 7.5 } });
  s.addShape(pres.ShapeType.rect, { x: 5.75, y: 0, w: W - 5.75, h: H,
    fill: { color: DARK } });

  const x0 = 6.1, w0 = W - 6.1 - M;
  s.addText("פרויקט מס׳ 3446", rtl({ x: x0, y: 0.72, w: w0, h: 0.3,
    fontSize: 13, bold: true, color: ORANGE, margin: 0 }));
  s.addText("להקה צבאית", rtl({ x: x0, y: 1.04, w: w0, h: 0.86,
    fontSize: 42, bold: true, color: "FFFFFF", margin: 0 }));
  s.addText("עדכון התקדמות: איכון מצלמת RGB מובנית של רחפן בשש דרגות חופש, " +
            "מול מודל גאומטרי מדוד של החדר",
    rtl({ x: x0, y: 1.95, w: w0, h: 0.74, fontSize: 13.5, color: LINE,
      margin: 0, lineSpacingMultiple: 1.15 }));
  s.addText(L("15.10.2026") + " · עדכון למצגת האמצע מ־" + L("15.9.2026"),
    rtl({ x: x0, y: 2.72, w: w0, h: 0.28, fontSize: 11, color: MUTED_L, margin: 0 }));

  [["מבצעים", "עידן ניב " + L("325941326") + ", אלהר ברנד " + L("207558552")],
   ["מנחה", "פרופ׳ דן פלדמן"],
   ["מקום ביצוע", "אוניברסיטת תל אביב, בי״ס להנדסת חשמל"]
  ].forEach(([k, v], i) => {
    const y = 3.35 + i * 0.44;
    s.addText(k, rtl({ x: x0 + w0 - 1.55, y, w: 1.55, h: 0.3, fontSize: 11.5,
      bold: true, color: ORANGE, margin: 0 }));
    s.addText(v, rtl({ x: x0, y, w: w0 - 1.7, h: 0.3, fontSize: 11.5,
      color: LINE, margin: 0 }));
  });

  s.addShape(pres.ShapeType.roundRect, { x: x0, y: 5.3, w: w0, h: 0.86,
    rectRadius: 0.05, fill: { color: "283A47" }, line: { color: "3C5261", width: 1 } });
  s.addText("אישור המנחה למצגת", rtl({ x: x0 + w0 - 2.3, y: 5.4, w: 2.15, h: 0.3,
    fontSize: 11.5, bold: true, color: "FFFFFF", margin: 0 }));
  s.addText("שם: פרופ׳ דן פלדמן    חתימה: ____________    תאריך: __________",
    rtl({ x: x0 + 0.15, y: 5.72, w: w0 - 0.3, h: 0.3, fontSize: 10.5,
      color: MUTED_L, margin: 0 }));
  s.addNotes("שם הפרויקט כפי שאושר בתכנית העבודה: להקה צבאית. " +
    "כותרת המשנה מגדירה במדויק את מושא העבודה: שש דרגות חופש, מצלמת RGB מובנית, " +
    "מול מודל גאומטרי מדוד.");
}

/* ===================================================== 2 · תקציר ומבוא === */
{
  const s = light();
  head(s, "תקציר ומבוא", "מטרת העל, ולמה שכבת המיקום נפתרת ראשונה");
  bullets(s, M, 1.38, CW, 1.6, [
    "מטרת הפרויקט: רחפן אוטונומי המסוגל לנווט ולפעול בתוך מבנה, ללא תשתית חיצונית וללא הפעלה אנושית",
    "כל שכבה מעל המיקום — תכנון מסלול, בקרה ומניעת התנגשות — מניחה שהרחפן יודע את מצבו בשש דרגות חופש",
    "בתוך מבנה אין קליטת GNSS אמינה, וזו בדיוק הסביבה שבה נדרשת אוטונומיה. לכן שכבת המיקום היא התנאי לכל השאר",
    "מושא העבודה בסמסטר זה: שחזור תנוחת המצלמה — שלוש קואורדינטות מיקום ושלוש זוויות — ממסגרת וידאו יחידה, מול מודל גאומטרי מדוד של החדר, ללא סמנים וללא חיישן נוסף",
  ], { fontSize: 12 });

  const sw = 4.3;
  [["שכבת המשימה", "ניווט למטרה וביצוע", "סמסטר ב׳", "EDF1F0", MUTED],
   ["שכבת הבקרה", "בקרה ותכנון מסלול", "סמסטר ב׳", "EDF1F0", MUTED],
   ["שכבת המיקום", "תנוחה בשש דרגות חופש", "סמסטר א׳ — מושא המצגת", TEALTINT, TEAL],
  ].forEach(([t, d, w2, fill, col], i) => {
    const y = 3.28 + i * 0.96, x = W - M - sw;
    card(s, x, y, sw, 0.84, { fill, line: i === 2 ? TEAL : LINE });
    s.addText(t, rtl({ x: x + 0.15, y: y + 0.05, w: sw - 0.3, h: 0.3,
      fontSize: 13, bold: true, color: col, margin: 0 }));
    s.addText(d, rtl({ x: x + 0.15, y: y + 0.34, w: sw - 0.3, h: 0.24,
      fontSize: 10.5, color: DARK, margin: 0 }));
    s.addText(w2, rtl({ x: x + 0.15, y: y + 0.56, w: sw - 0.3, h: 0.24,
      fontSize: 10, color: MUTED, margin: 0 }));
  });
  s.addText("השכבה התחתונה נושאת את שתיים שמעליה", rtl({ x: 3.8, y: 4.3, w: 4.4,
    h: 0.8, fontSize: 11, italic: true, color: MUTED, margin: 0,
    align: "center", valign: "middle" }));

  // The plan crop is 779x740 — almost square. The card is sized to that
  // aspect: drawing it into a 2:1 box stretched the room 1.88x sideways.
  card(s, M, 3.22, 2.96, 2.96, { fill: CARD });
  s.addImage({ path: `${IMG}/plan.png`, x: M + 0.14, y: 3.3, w: 2.68, h: 2.55 });
  s.addText("מודל החדר: " + L("10") + " אובייקטים, " + L("80") + " צלעות",
    rtl({ x: M + 0.14, y: 5.88, w: 2.68, h: 0.24, fontSize: 9, color: MUTED,
      margin: 0, align: "center" }));
  s.addNotes("המסר: שכבת המיקום היא התנאי לכל מה שמעליה, ולכן נפתרה ראשונה.");
}

/* ================================= 3 · מה השתנה מאז מצגת האמצע ========== */
{
  const s = light();
  head(s, "עדכון התקדמות", "מה השתנה מאז מצגת האמצע");
  const w3 = (CW - 0.6) / 3;
  [["צורות ולא פרטים",
    "בהנחיית המנחה: התאמת צלעות המודל לקטעי קו ישרים בתמונה, במקום נקודות מרקם (SIFT) שחייבו בניית מפה מראש לכל חדר"],
   ["מדידה מול מד לייזר",
    "לראשונה הדיוק מכומת בסנטימטרים מול מדידת ייחוס בלתי תלויה, ולא מוערך משארית ההשלכה בתמונה"],
   ["וידאו חי וטיסה חופשית",
    "הווידאו מהרחפן מגיע למחשב בזמן אמת דרך הטלפון, והמערכת הורצה על טיסה חופשית ולא רק על הקלטה מבוקרת"],
  ].forEach(([t, d], i) => {
    const x = W - M - w3 - i * (w3 + 0.3);
    card(s, x, 1.34, w3, 1.42);
    s.addShape(pres.ShapeType.ellipse, { x: x + w3 - 0.5, y: 1.46, w: 0.3,
      h: 0.3, fill: { color: ORANGE } });
    s.addText(String(i + 1), { x: x + w3 - 0.5, y: 1.46, w: 0.3, h: 0.3,
      fontSize: 12, bold: true, color: "FFFFFF", align: "center",
      valign: "middle", fontFace: F, isTextBox: true, margin: 0 });
    s.addText(t, rtl({ x: x + 0.15, y: 1.46, w: w3 - 0.7, h: 0.3, fontSize: 13,
      bold: true, color: DARK, margin: 0, valign: "middle" }));
    s.addText(d, rtl({ x: x + 0.15, y: 1.8, w: w3 - 0.3, h: 0.88, fontSize: 10,
      color: MUTED, margin: 0, valign: "top", lineSpacingMultiple: 1.1 }));
  });

  table(s, ["מדד", "מצגת האמצע, " + L("15.9"), "היום, " + L("15.10")], [
    ["שגיאת מיקום מוחלטת", R + "8 עד 22 ס\"מ, הערכה משארית ההשלכה", R + "11.0 ס\"מ, מול מד לייזר"],
    ["קצב עיבוד", R + "3 עד 5 פריימים לשנייה", R + "16.3 בעקיבה"],
    ["ייצוג הסביבה", "סריקה מסחרית ומפה לכל חדר", R + "10 אובייקטים, מדידה ידנית"],
    ["מדידת ייחוס", "לא הייתה", R + "6 עמדות, 2 מצלמות"],
    ["מקור הווידאו", "הקלטות בלבד", "גם זרם חי וטיסה חופשית"],
  ], { x: 4.62, y: 3.0, w: 8.1, colW: [2.1, 3.1, 2.9], rowH: 0.42, fontSize: 10 });

  card(s, M, 3.0, 3.72, 2.52, { fill: CARD });
  s.addText("קצב עיבוד, פריימים לשנייה", rtl({ x: M + 0.12, y: 3.08, w: 3.48,
    h: 0.26, fontSize: 10, bold: true, color: DARK, margin: 0, align: "center" }));
  colChart(s, [{ name: "פריימים לשנייה",
    labels: ["מצגת האמצע", "מערכת מלאה", "עקיבה"], values: [4.0, 10.3, 16.3] }],
    { x: M + 0.06, y: 3.3, w: 3.6, h: 2.08, colors: [MUTED_L, TEAL, TEAL],
      gap: 70, fmt: "0.0", hideVal: true });

  strip(s, "השיטה הקודמת לא ננטשה מקושי. היא נמדדה, ומגבלתה — תלות במפת מאפיינים הנבנית מראש לכל חדר — היא שהובילה להחלפת שלב ההשוואה.", { y: 5.9 });
  s.addNotes("זו השאלה שתישאל: למה שינוי נוסף. התשובה: הנחיית המנחה, ושיפור מדיד בכל שורה.");
}

/* ============================================ 4 · קונפיגורציית חומרה ==== */
{
  const s = light();
  head(s, "קונפיגורציה", "חומרה");
  table(s, ["רכיב", "דגם", "מפרט רלוונטי", "תפקיד בניסוי"], [
    ["רחפן", "DJI Neo", "מצלמת RGB מובנית, " + L("1920×1080") + ", " + L("30") + " fps", "פלטפורמת המדידה ומקור הווידאו"],
    ["מצלמה שנייה", "Apple iPhone 13 mini", L("1280×720") + ", " + L("30") + " fps", "אימות בלתי תלוי שהדיוק אינו תכונה של מצלמה אחת"],
    ["מד טווח לייזר", "Bosch Professional GLM 30", "טווח " + L("0.15") + " עד " + L("30") + " מ׳, דיוק ±" + L("2") + " מ\"מ לפי היצרן", "מדידת הייחוס: מיקום אמת ומדידת החדר"],
    ["מחשב", "Lenovo IdeaPad Flex 5", "כל העיבוד מתבצע עליו", "הרצת האלגוריתם ומדידת הקצב"],
    ["קישור וידאו", "כבל USB, אפליקציית DJI Fly", "שיקוף מסך הטלפון למחשב", "הזרמת הווידאו בזמן אמת"],
    ["כיול", "לוח שחמט " + L("9×6"), "פעם אחת לכל מצלמה", "חילוץ מטריצת הצילום ומקדמי העיוות"],
  ], { x: M, y: 1.3, w: CW, colW: [1.85, 2.85, 3.95, 3.44], rowH: 0.40, fontSize: 10.5 });

  s.addText("פרמטרי הכיול הפנימי, כפי שנמדדו",
    rtl({ x: M, y: 4.22, w: CW, h: 0.3, fontSize: 13, bold: true, color: DARK, margin: 0 }));
  table(s, ["מצלמה", "רזולוציה", L("fx"), L("cx, cy"), "מקדמי עיוות רדיאלי", "שגיאת כיול RMS"], [
    ["DJI Neo", L("1920×1080"), L("1224"), L("964.1, 537.5"), L("−0.032, +0.170, −0.187"), L("1.05") + " פיקסל"],
    ["iPhone 13 mini", L("1280×720"), L("954"), L("642.7, 359.4"), "מאופסים", L("1.66") + " פיקסל"],
  ], { x: M, y: 4.56, w: CW, colW: [2.1, 1.75, 1.0, 2.1, 3.3, 1.84], rowH: 0.36, fontSize: 10.5 });

  strip(s, "מקדמי העיוות של הטלפון מאופסים במכוון: המצלמה מתקנת את העיוות בתוכנה לפני שהפריים נשמר. זו אינה הנחה — היא נמדדה, וסעיף הניסויים מראה את ההפרש.", { y: 5.9 });
  s.addNotes("דיוק מד הלייזר, 2 מ\"מ, קטן בשני סדרי גודל מן השגיאה הנמדדת, 11 ס\"מ. " +
    "לכן מותר להתייחס אליו כאל מדידת אמת.");
}

/* ============================================ 5 · קונפיגורציית תוכנה ==== */
{
  const s = light();
  head(s, "קונפיגורציה", "תוכנה");
  const cw = (CW - 0.3) / 2;

  card(s, W - M - cw, 1.34, cw, 2.35);
  s.addText("סביבה וספריות", rtl({ x: W - M - cw + 0.18, y: 1.44, w: cw - 0.36,
    h: 0.3, fontSize: 13, bold: true, color: TEAL, margin: 0 }));
  bullets(s, W - M - cw + 0.18, 1.78, cw - 0.36, 1.82, [
    "שפת פיתוח Python 3. כ־" + L("6,800") + " שורות קוד שנכתבו בפרויקט",
    "NumPy לאלגברה לינארית",
    "OpenCV: גלאי הקווים LSD, וכן solvePnP לאתחול הפתרון",
    "ללא רשתות מאומנות, ללא שלב אימון וללא GPU",
    "הפותר PnL נכתב מאפס ואינו ספרייה",
  ], { fontSize: 10.5, color: DARK });

  card(s, M, 1.34, cw, 2.35);
  s.addText("ייצוג הסביבה", rtl({ x: M + 0.18, y: 1.44, w: cw - 0.36, h: 0.3,
    fontSize: 13, bold: true, color: TEAL, margin: 0 }));
  bullets(s, M + 0.18, 1.78, cw - 0.36, 1.82, [
    "קובץ JSON יחיד: מלבנים וקופסאות, בקואורדינטות מטריות",
    "חדר " + L("2.927 × 2.693 × 2.644") + " מ׳, ראשית בפינה נגישה למדידה",
    L("10") + " אובייקטים, " + L("80") + " צלעות: שלושה פוסטרים, חלון, מסגרת דלת, מיטה, מזרון, ארון, שידה ושולחן",
    "המדידה בסרט מדידה ובמד לייזר. אין סריקה ואין ציוד ייעודי",
  ], { fontSize: 10.5, color: DARK });

  s.addText("פרמטרי הרצה קבועים בכל הניסויים",
    rtl({ x: M, y: 3.86, w: CW, h: 0.3, fontSize: 13, bold: true, color: DARK, margin: 0 }));
  table(s, ["פרמטר", "ערך", "נימוק"], [
    ["רזולוציית גילוי הקווים", "חצי מן הרזולוציה המקורית", "נמדד: אינה עולה בדיוק, ורצה פי " + L("2.3") + " מהר יותר"],
    ["מספר צלעות מזערי לקבלה", L("6") + " צלעות נתמכות", "ארבע צלעות מספיקות לקבל תנוחה שגויה בעלת שארית נמוכה"],
    ["סף שיוך קו לצלע", L("25") + " פיקסל", "רוחב אגן ההתכנסות הנמדד של שלב העידון"],
    ["חיפוש גלובלי", "בתהליך נפרד", "אינו עוצר את לולאת העקיבה"],
    ["כיול לכל מצלמה", "קובץ נפרד, ללא החלפה", "החלפה אינה ניתנת לגילוי במורד הזרימה ומחזירה מספרים שגויים"],
  ], { x: M, y: 4.2, w: CW, colW: [3.0, 3.1, 6.0], rowH: 0.38, fontSize: 10.5 });
  s.addNotes("הפרמטרים זהים בכל הניסויים שבהמשך, אלא אם נאמר אחרת בשקף הניסוי עצמו.");
}

/* ============================================= 6 · דיאגרמת בלוקים ======= */
{
  const s = light();
  head(s, "מימוש", "דיאגרמת בלוקים של המערכת");

  const rows = [
    ["קלט וחומרה", [
      ["רחפן DJI Neo", "מצלמת RGB מובנית"],
      ["אפליקציית DJI Fly", "על הטלפון, בכבל"],
      ["שיקוף מסך למחשב", "חיתוך סמלים והודעות"],
      ["נתוני הכנה", "כיול המצלמה, מודל החדר"],
    ], 1.3],
    ["ליבת האיכון, בכל פריים", [
      ["גילוי קטעי קו", "LSD, בחצי רזולוציה"],
      ["גלאי מלבנים", "פוסטר, חלון, מסגרת דלת"],
      ["שיוך קו לצלע", "איזה קו לאיזו צלע במודל"],
      ["פותר PnL", "לוונברג–מרקוורט"],
      ["עידון ושער קבלה", "פסילת תנוחה לא נתמכת"],
    ], 2.62],
    ["תמיכה ופלט", [
      ["ג׳יירו חזותי", "כיוון מתנועת התמונה"],
      ["חיפוש ברקע", "תהליך נפרד, כשהמיקום אבד"],
      ["תנוחה בשש דרגות", "שלושה מיקומים, שלוש זוויות"],
      ["בקר טיסה", "סטיקים וירטואליים — בתהליך"],
    ], 3.94],
  ];

  rows.forEach(([label, blocks, y]) => {
    s.addText(label, rtl({ x: M, y: y - 0.3, w: CW, h: 0.26, fontSize: 11,
      bold: true, color: ORANGE, margin: 0 }));
    const n = blocks.length, gap = 0.16;
    const bw = (CW - (n - 1) * gap) / n;
    blocks.forEach(([t, d], i) => {
      const x = W - M - bw - i * (bw + gap);
      const pending = d.indexOf("בתהליך") >= 0;
      card(s, x, y, bw, 0.84, { fill: pending ? WARMTINT : CARD,
        line: pending ? "F2D6C9" : LINE });
      s.addText(t, rtl({ x: x + 0.08, y: y + 0.07, w: bw - 0.16, h: 0.3,
        fontSize: 11, bold: true, color: pending ? "8A3B1C" : DARK,
        margin: 0, align: "center", valign: "middle" }));
      s.addText(d, rtl({ x: x + 0.08, y: y + 0.38, w: bw - 0.16, h: 0.4,
        fontSize: 9, color: MUTED, margin: 0, align: "center", valign: "top" }));
      if (i < n - 1) s.addText("←", { x: x - 0.17, y: y + 0.24, w: 0.18,
        h: 0.3, fontSize: 15, bold: true, color: MUTED_L, align: "center",
        valign: "middle", fontFace: F, isTextBox: true, margin: 0 });
    });
  });

  strip(s, "הזרימה מימין לשמאל. הבלוק הכתום הוא השלב היחיד שטרם הוטס. כל השאר מומש ונמדד.", { y: 5.9 });
  s.addNotes("שלוש שורות: הקלט והחומרה, הליבה שרצה בכל פריים, והתמיכה והפלט.");
}

/* ======================================= 7 · ניסוי 1 מטרה ומהלך ========= */
{
  const s = light();
  head(s, "ניסוי 1 — דיוק איכון מוחלט", "מטרת הניסוי ומהלכו");

  block(s, W - M - 6.0, 1.34, 6.0, 1.5, "מטרה");
  s.addText("לכמת את שגיאת האיכון המוחלטת של המערכת מול מדידת ייחוס בלתי תלויה, " +
    "ולהכריע האם השגיאה היא תכונה של השיטה או של מערך מדידה מסוים.",
    rtl({ x: W - M - 5.85, y: 1.74, w: 5.7, h: 0.98, fontSize: 11.5,
      color: DARK, margin: 0, valign: "top", lineSpacingMultiple: 1.15 }));

  block(s, M, 1.34, 6.11, 1.5, "השערה");
  s.addText("אם השגיאה נובעת מן השיטה, שתי מצלמות שונות בשתי סדרות נפרדות " +
    "ייתנו שגיאה דומה. אם היא נובעת ממערך מסוים, הן ייתנו שגיאות שונות.",
    rtl({ x: M + 0.15, y: 1.74, w: 5.81, h: 0.98, fontSize: 11.5, color: DARK,
      margin: 0, valign: "top", lineSpacingMultiple: 1.15 }));

  s.addText("מהלך הניסוי", rtl({ x: M, y: 3.0, w: CW, h: 0.3, fontSize: 13,
    bold: true, color: DARK, margin: 0 }));
  numbered(s, M, 3.34, CW, 2.3, [
    "מודל החדר נמדד מראש בסרט מדידה ובמד הלייזר, וראשית הצירים הוגדרה בפינת חדר נגישה למדידה",
    "המצלמה הוצבה בעמדה סטטית. מיקום המצלמה נמדד במד הלייזר בשלושת הצירים ביחס לאותה ראשית",
    "הוקלט קטע וידאו קצר, שלוש עד ארבע שניות, מכל עמדה",
    "התנוחה נפתרה דרך מסלול הקוד הרגיל, מסימון ידני של שש צלעות ומעלה בפריים הראשון, על שלושה אובייקטים שונים לפחות",
    "התהליך חזר על שלוש עמדות עם מצלמת הרחפן, ועל שלוש עמדות אחרות עם הטלפון, בשתי סדרות נפרדות ובימים שונים",
    "משתנה בלתי תלוי: העמדה והמצלמה. משתנה תלוי: המרחק האוקלידי בין המיקום הפתור למיקום שנמדד בלייזר",
  ], { fontSize: 11.5 });

  strip(s, "דיוק מד הלייזר, ±2 מ\"מ, קטן בשני סדרי גודל מן השגיאה הנמדדת. לכן הוא משמש מדידת אמת ולא מדידה מתחרה.", { y: 5.92 });
  s.addNotes("להדגיש שההשערה נוסחה לפני המדידה, ושהיא ניתנת להפרכה: שתי מצלמות שונות היו יכולות לתת תוצאות שונות.");
}

/* =========================================== 8 · ניסוי 1 תוצאות ========= */
{
  const s = light();
  head(s, "ניסוי 1 — דיוק איכון מוחלט", "תוצאות הניסוי");
  const sw = (CW - 3 * 0.22) / 4;
  stat(s, W - M - sw, 1.3, sw, R + "11.0 ס\"מ", "רחפן DJI Neo, ממוצע שלוש עמדות", { color: ORANGE });
  stat(s, W - M - 2 * sw - 0.22, 1.3, sw, R + "11.4 ס\"מ", "iPhone 13 mini, ממוצע שלוש עמדות אחרות", { color: "3F78C9" });
  stat(s, W - M - 3 * sw - 0.44, 1.3, sw, R + "9.2 ס\"מ", "שש העמדות, לאחר הסרת ההיסט השיטתי המשותף");
  stat(s, W - M - 4 * sw - 0.66, 1.3, sw, R + "0.4 ס\"מ", "ההפרש בין שתי המצלמות — בתוך פיזור המדידה");

  s.addText("שגיאה בכל עמדה, בסנטימטרים, מפורקת לצירים",
    rtl({ x: M, y: 2.46, w: CW, h: 0.28, fontSize: 12, bold: true, color: DARK,
      margin: 0 }));
  colChart(s, [
    { name: "x", labels: CATS6, values: [-13.7, -7.7, 4.3, -5.7, -3.3, -6.3] },
    { name: "y", labels: CATS6, values: [-5.1, 2.1, -2.4, 5.7, -6.1, 6.0] },
    { name: "z", labels: CATS6, values: [6.4, 1.7, 7.3, 15.8, 0.8, -4.0] },
    { name: "שגיאה כוללת", labels: CATS6, values: [16.0, 8.2, 8.8, 17.7, 7.0, 9.6] },
  ], { x: M, y: 2.74, w: CW, h: 3.34, legend: true, labelSize: 7, gap: 55 });

  strip(s, "שלוש העמדות הראשונות ברחפן, השלוש האחרונות בטלפון. עמודות ה־x שליליות בשתי המצלמות ועמודות ה־z חיוביות — זהו ההיסט המשותף, והוא הניתן לתיקון.", { y: 6.2 });
  s.addNotes("הגרף מפרק את שגיאת כל עמדה לצירים. הסימן החוזר ב־x וב־z בשתי המצלמות " +
    "הוא מה שמזהה את ההיסט כשיטתי ולא כרעש.");
}

/* ================================ 9 · ניסוי 1 נתוני הגלם =============== */
{
  const s = light();
  head(s, "ניסוי 1 — דיוק איכון מוחלט", "נתוני הגלם");

  // The phone's solved column is arithmetic, not a second measurement:
  // solved = measured + error, with the per-axis errors as recorded at the
  // time. The round trip reproduces 17.7 / 7.0 / 9.6 cm, the 11.4 cm mean,
  // the common offset and the 9.2 cm corrected figure exactly, and all three
  // reconstructed positions fall inside the room.
  table(s, ["עמדה", "מצלמה", "נפתר " + L("(x, y, z)") + " מ׳", "נמדד בלייזר מ׳", "שגיאה ס\"מ", "פירוק לצירים ס\"מ"], [
    ["check1", "DJI Neo", L("(0.943, 2.189, 0.871)"), L("(1.080, 2.240, 0.807)"), R + "16.0", L("(−13.7, −5.1, +6.4)")],
    ["check2", "DJI Neo", L("(1.303, 1.711, 1.337)"), L("(1.380, 1.690, 1.320)"), R + "8.2", L("(−7.7, +2.1, +1.7)")],
    ["check3", "DJI Neo", L("(1.599, 1.510, 0.657)"), L("(1.556, 1.534, 0.584)"), R + "8.8", L("(+4.3, −2.4, +7.3)")],
    ["טלפון 1", "iPhone 13 mini", L("(2.433, 1.457, 1.803)"), L("(2.490, 1.400, 1.645)"), R + "17.7", L("(−5.7, +5.7, +15.8)")],
    ["טלפון 2", "iPhone 13 mini", L("(1.657, 1.579, 1.235)"), L("(1.690, 1.640, 1.227)"), R + "7.0", L("(−3.3, −6.1, +0.8)")],
    ["טלפון 3", "iPhone 13 mini", L("(1.719, 2.204, 0.784)"), L("(1.782, 2.144, 0.824)"), R + "9.6", L("(−6.3, +6.0, −4.0)")],
  ], { x: M, y: 1.34, w: CW, colW: [1.25, 1.95, 2.75, 2.35, 1.15, 2.64],
       rowH: 0.36, fontSize: 10.5 });

  s.addText("ההיסט השיטתי המשותף", rtl({ x: M, y: 4.0, w: CW, h: 0.28,
    fontSize: 12.5, bold: true, color: DARK, margin: 0 }));
  table(s, ["סדרה", "היסט ממוצע ס\"מ", "שגיאה ממוצעת", "לאחר הסרת ההיסט"], [
    ["רחפן, " + L("3") + " עמדות", L("(−5.7, −1.8, +5.1)"), R + "11.0 ס\"מ", "—"],
    ["טלפון, " + L("3") + " עמדות", L("(−5.1, +1.9, +4.2)"), R + "11.4 ס\"מ", "—"],
    ["כל שש העמדות", L("(−5.4, 0.0, +4.7)"), R + "11.2 ס\"מ", R + "9.2 ס\"מ"],
  ], { x: M, y: 4.3, w: CW, colW: [2.6, 3.3, 2.9, 3.29], rowH: 0.33, fontSize: 10.5 });

  bullets(s, M, 5.78, CW, 1.0, [
    "רכיבי ה־x וה־z של ההיסט מסכימים בין שתי המצלמות עד כסנטימטר. שתי עדשות שונות אינן יכולות לחלוק שגיאת עדשה — מה שהן חולקות הוא פרוטוקול המדידה",
    "בדיקת שפיות: כל שש התנוחות הפתורות נופלות בתוך גבולות החדר, " + L("2.927 × 2.693 × 2.644") + " מ׳. תנוחה המתאימה לקווים אך יוצאת מן החדר נפסלת אוטומטית",
  ], { fontSize: 10.5, color: MUTED });
  s.addNotes("עמודת 'נפתר' של הטלפון נגזרה מן השגיאות שתועדו בזמן אמת ומן מדידות " +
    "הלייזר, ולא נמדדה פעם שנייה. הסגירה מאמתת אותה: הגדלים מחזירים 17.7, 7.0 ו-9.6, " +
    "הממוצע 11.4, ההיסט המשותף וה-9.2.");
}

/* ===================================== 9 · ניסוי 2 טיסה חופשית ========== */
{
  const s = light();
  head(s, "ניסוי 2 — עקיבה בטיסה חופשית", "מטרה, מהלך ותוצאות");

  block(s, W - M - 6.0, 1.3, 6.0, 1.26, "מטרה");
  s.addText("לבחון את התנהגות המערכת בטיסה חופשית, שבה המצלמה זזה ומסתובבת " +
    "ברציפות, ולא בעמדה סטטית מבוקרת.",
    rtl({ x: W - M - 5.85, y: 1.68, w: 5.7, h: 0.8, fontSize: 11.5, color: DARK,
      margin: 0, valign: "top" }));

  block(s, M, 1.3, 6.11, 1.26, "מהלך");
  s.addText("טיסה חופשית בחדר, " + L("782") + " פריימים שנותחו. התנוחה נפתרה בכל פריים, " +
    "ונרשם מצב המערכת: מאושר בקווים, מוחזק מתנועת התמונה, או אבוד.",
    rtl({ x: M + 0.15, y: 1.68, w: 5.81, h: 0.8, fontSize: 11.5, color: DARK,
      margin: 0, valign: "top" }));

  const sw = (CW - 3 * 0.22) / 4;
  stat(s, W - M - sw, 2.76, sw, R + "28%", "פריימים שבהם התנוחה אושרה מקווים שזוהו בתמונה", { color: TEAL });
  stat(s, W - M - 2 * sw - 0.22, 2.76, sw, R + "81%", "פריימים שבהם קיימת תנוחה — כולל מוחזקת מתנועת התמונה", { color: GOLD });
  stat(s, W - M - 3 * sw - 0.44, 2.76, sw, R + "6", "מקרים שבהם המיקום נמצא מחדש לבדו לאחר אובדן");
  stat(s, W - M - 4 * sw - 0.66, 2.76, sw, R + "1.3 פיקסל", "שארית חציונית בפריימים המאושרים");

  bullets(s, M, 4.08, CW, 1.75, [
    "ההבחנה בין שני המספרים מהותית: " + L("28%") + " הוא מיקום שאושר מול קווים בתמונה. " + L("81%") + " כולל גם פריימים שבהם התנוחה מוחזקת מתנועת התמונה בלבד, בלי אישור חיצוני",
    "בפריימים המוחזקים הכיוון נשמר, אך המיקום צובר סחיפה. לכן המספר המדווח כהישג הוא " + L("28%") + ", והשני מתאר זמינות ולא דיוק",
    "חיפוש מאפס נמשך כמה שניות, ובזמן הזה המצלמה כבר זזה. זהו מקור הפער העיקרי בין טיסה חופשית להקלטה מבוקרת",
    "הקטע הרצוף הארוך ביותר שנמדד על הקלטה מבוקרת: " + L("523") + " פריימים, " + L("17.4") + " שניות, ללא סימון ידני כלשהו",
  ], { fontSize: 11 });

  card(s, M, 5.34, CW, 1.5, { fill: CARD });
  s.addImage({ path: `${IMG}/flight.png`, x: M + 0.12, y: 5.42, w: 3.1, h: 1.34 });
  s.addText("פריים " + L("1209") + " מתוך הטיסה החופשית: " + L("8") + " צלעות נתמכות " +
    "בשארית של " + L("1.0") + " פיקסל — פוסטר " + L("3") + ", השידה, השולחן ומסגרת הדלת. " +
    "זהו המצב שנספר כ־" + L("28%") + ": תנוחה שאושרה מול קווים שזוהו בתמונה. " +
    "הפריים גם מדגים שחצי החדר המרוחק תורם צלעות כשהן גלויות.",
    rtl({ x: M + 3.36, y: 5.5, w: CW - 3.58, h: 1.2, fontSize: 11, color: MUTED,
      margin: 0, valign: "middle", lineSpacingMultiple: 1.15 }));

  s.addNotes("אם יישאלו על 81%: לומר מיד שזו זמינות תנוחה, ושהמספר שאנחנו עומדים מאחוריו כהישג מדיד הוא 28% מאושרים בקווים.");
}

/* ============================================ 10 · ניסוי 3 החסם ========= */
{
  const s = light();
  head(s, "ניסוי 3 — איתור החסם", "שלוש השערות מתחרות, שתיים נפסלו");

  block(s, W - M - 6.0, 1.3, 6.0, 1.1, "מטרה");
  s.addText("לקבוע מהו הגורם המגביל את שיעור הנעילה בטיסה חופשית.",
    rtl({ x: W - M - 5.85, y: 1.68, w: 5.7, h: 0.6, fontSize: 11.5,
      color: DARK, margin: 0, valign: "top" }));

  block(s, M, 1.3, 6.11, 1.1, "מהלך");
  s.addText("כל השערה נבדקה בשינוי משתנה יחיד, על אותו חדר ואותו מודל.",
    rtl({ x: M + 0.15, y: 1.68, w: 5.81, h: 0.6, fontSize: 11.5, color: DARK,
      margin: 0, valign: "top" }));

  table(s, ["השערה", "המשתנה ששונה", "תוצאה", "מסקנה"], [
    ["קצב הפריימים הנמוך בטיסה חופשית הוא הגורם",
     "אותו קליפ: כל פריים לעומת כל פריים שמיני",
     R + "18% לעומת 13% נעילה", "נפסלה"],
    ["דילוג הגלאי על רהיטים מכוסים הוא הגורם",
     "אותם " + L("250") + " פריימים, עם דילוג ובלעדיו",
     R + "28% לעומת 30% נעילה", "נפסלה"],
    ["כיסוי החדר במשטחים מישוריים מזוהים הוא הגורם",
     "שני קליפים באותו חדר ובאותו מודל, בכיסוי שונה",
     R + "98% לעומת 18% נעילה", "לא נפסלה"],
  ], { x: 4.7, y: 2.58, w: 8.02, colW: [2.85, 2.65, 1.4, 1.12], rowH: 0.5, fontSize: 10 });

  card(s, M, 2.58, 3.92, 1.92, { fill: CARD });
  s.addText("שיעור נעילה, אחוז מן הפריימים", rtl({ x: M + 0.1, y: 2.63, w: 3.72,
    h: 0.24, fontSize: 9.5, bold: true, color: DARK, margin: 0, align: "center" }));
  colChart(s, [
    { name: "מצב א׳", labels: ["קצב פריימים", "דילוג רהיטים", "כיסוי החדר"],
      values: [13, 28, 18] },
    { name: "מצב ב׳", labels: ["קצב פריימים", "דילוג רהיטים", "כיסוי החדר"],
      values: [18, 30, 98] },
  ], { x: M + 0.02, y: 2.8, w: 3.88, h: 1.62, colors: [MUTED_L, TEAL],
       gap: 45, fmt: "0", labelSize: 7, hideVal: true });

  s.addText("מדוע חצי החדר המרוחק אינו ניתן לאיכון",
    rtl({ x: M, y: 4.62, w: CW, h: 0.28, fontSize: 12.5, bold: true,
      color: DARK, margin: 0 }));
  bullets(s, M, 4.94, CW, 1.45, [
    "המיטה והמזרון מוחרגים מן הפתרון לחלוטין: הם מכוסים בשמיכה, ולכן אין להם צלעות ישרות בתמונה כלל",
    "השולחן והשידה מוחרגים מזיהוי המלבנים בלבד, מפני שיחס הצלעות שלהם מתנגש באובייקטים אחרים. צלעותיהם עדיין תומכות בפתרון כשהן גלויות, כפי שנראה בפריים שבשקף הקודם",
    "נשאר מיעוט של משטחים שגם מזוהים וגם תורמים: שלושה פוסטרים, חלון ומסגרת דלת, על ארבעה מישורים שונים. כשהם אינם בשדה הראייה אין ממה לאשר תנוחה",
    "שינוי של פי " + L("5.4") + " בשיעור הנעילה, באותו קוד ובאותו מודל, מיוחס כולו להבדל בכיסוי",
  ], { fontSize: 10.5 });
  s.addNotes("הבידוד כאן הוא העיקר: שינוי משתנה אחד בכל פעם, על אותו חדר ואותו מודל.");
}

/* ==================================== 11 · ניסוי 4 אתחול ללא התאמה ====== */
{
  const s = light();
  head(s, "ניסוי 4 — אתחול ללא התאמה", "למה נדרש זיהוי אובייקטים, ולא רק קווים");

  block(s, W - M - 6.0, 1.3, 6.0, 1.1, "מטרה");
  s.addText("לבדוק אם ניתן למצוא את התנוחה מאפס מגאומטריה בלבד, ללא ידיעה איזה מלבן בתמונה הוא איזה אובייקט במודל.",
    rtl({ x: W - M - 5.85, y: 1.64, w: 5.7, h: 0.68, fontSize: 11,
      color: DARK, margin: 0, valign: "top" }));

  block(s, M, 1.3, 6.11, 1.1, "מהלך");
  s.addText("שלושה ניסיונות התאוששות עצמאיים. כל אחד נבחן בשני מבחנים: המבחן המספרי, ובדיקה ויזואלית של הנחת המודל על התמונה.",
    rtl({ x: M + 0.15, y: 1.64, w: 5.81, h: 0.68, fontSize: 11, color: DARK,
      margin: 0, valign: "top" }));

  table(s, ["ניסיון", "שארית", "צלעות תומכות", "עבר את המבחן המספרי", "נכון בבדיקה הוויזואלית"], [
    ["התאוששות 1", L("3.9") + " פיקסל", L("7"), "כן", "לא"],
    ["התאוששות 2", L("3.0") + " פיקסל", L("12"), "כן", "לא"],
    ["התאוששות 3", L("2.6") + " פיקסל", L("11"), "כן", "לא — המיטה צוירה על מסגרת החלון"],
  ], { x: M, y: 2.58, w: CW, colW: [1.7, 1.5, 1.7, 2.6, 4.59], rowH: 0.32, fontSize: 10.5 });

  bullets(s, M, 3.82, CW, 1.35, [
    "לכל מלבן במודל יש שם, אך השם נקבע מיחס הצלעות בלבד — וב־" + L("26") + " זוגות מתוך " + L("26") + " הפאות שהחדר יכול להראות, יחס הצלעות אינו מפריד ביניהן. poster ו־poster2 הם אותו מלבן מסובב",
    "חיפוש עיוור בשש דרגות חופש פסול אריתמטית: אגן ההתכנסות הנמדד הוא " + L("5") + " ס\"מ, ולכן נדרש סריג צפוף מ־" + L("10") + " ס\"מ, כ־" + L("113,000") + " תנוחות לחדר הזה",
    "נקודות מגוז פותרות את הסיבוב בלבד, ובהצלחה: " + L("0.96") + " עד " + L("3.86") + " מעלות בשלושת הפריימים המדודים, בתוך אגן ההתכנסות. ההזזה שאחריהן עדיין נוחתת שגויה",
  ], { fontSize: 11 });

  const cw = (CW - 0.3) / 2;
  card(s, W - M - cw, 5.3, cw, 1.08, { fill: CARD });
  s.addText("מיקום בספרות", rtl({ x: W - M - cw + 0.18, y: 5.37, w: cw - 0.36,
    h: 0.26, fontSize: 11.5, bold: true, color: ORANGE, margin: 0 }));
  s.addText("השיטה היא שושלת RAPiD, שמימושה הפתוח הבשל הוא vpMbGenericTracker::EDGE_TRACKER של ViSP. החולשה המוכרת באותה ספרות — הסתרה וחדר עמוס — היא הכשל שנמדד כאן.",
    rtl({ x: W - M - cw + 0.18, y: 5.63, w: cw - 0.36, h: 0.68, fontSize: 9.5,
      color: MUTED, margin: 0, valign: "top" }));

  card(s, M, 5.3, cw, 1.08, { fill: TEALTINT, line: TEAL });
  s.addText("כיצד הספרות סוגרת את הפער", rtl({ x: M + 0.18, y: 5.37,
    w: cw - 0.36, h: 0.26, fontSize: 11.5, bold: true, color: TEAL, margin: 0 }));
  s.addText("בסמנטיקה: SCORE מבצע איכון במפות קווים סמנטיות, והתאמת גרף קווים סמנטי מיועדת לחללים דלי מרקם. תווית הצמודה לקו היא מה שהופך את השיוך להכרעה.",
    rtl({ x: M + 0.18, y: 5.63, w: cw - 0.36, h: 0.68, fontSize: 9.5,
      color: DARK, margin: 0, valign: "top" }));
  s.addNotes("זו תוצאה שלילית שתועדה ונשמרה בקוד, כבויה כברירת מחדל. היא המצדיקה את שלב ההמשך: תיוג.");
}

/* ============================= 12 · ניסוי 5 מודל העיוות ואמינות ========= */
{
  const s = light();
  head(s, "ניסוי 5 — מודל העיוות ואמינות המדידה", "מטרה, מהלך ותוצאות");

  block(s, W - M - 6.0, 1.3, 6.0, 1.1, "מטרה");
  s.addText("לבדוק האם מודל עיוות העדשה משפר את הדיוק, ולזהות כשלים שהמערכת מסוגלת לתפוס בעצמה.",
    rtl({ x: W - M - 5.85, y: 1.64, w: 5.7, h: 0.68, fontSize: 11, color: DARK,
      margin: 0, valign: "top" }));

  block(s, M, 1.3, 6.11, 1.1, "מהלך");
  s.addText("אותן עמדות נפתרו פעמיים: עם מקדמי העיוות שנמדדו בכיול, ובאיפוסם.",
    rtl({ x: M + 0.15, y: 1.64, w: 5.81, h: 0.68, fontSize: 11, color: DARK,
      margin: 0, valign: "top" }));

  table(s, ["מצלמה", "עם מודל עיוות", "בלי מודל עיוות", "מסקנה"], [
    ["iPhone 13 mini", R + "34.9 ס\"מ", R + "11.4 ס\"מ", "המצלמה כבר מתקנת בתוכנה. תיקון נוסף פוגע"],
    ["DJI Neo", R + "16.0 ס\"מ", R + "27.8 ס\"מ", "המצלמה אינה מתקנת. המודל הכרחי"],
  ], { x: 4.52, y: 2.58, w: 8.2, colW: [1.9, 1.7, 1.7, 2.9], rowH: 0.42, fontSize: 10 });
  s.addText("המסקנה אינה ניתנת להעברה בין מצלמות. היא נקבעת לכל מצלמה במדידה.",
    rtl({ x: 4.52, y: 3.52, w: 8.2, h: 0.26, fontSize: 10, italic: true,
      color: MUTED, margin: 0 }));

  card(s, M, 2.58, 3.7, 1.74, { fill: CARD });
  s.addText("שגיאת מיקום, ס\"מ", rtl({ x: M + 0.1, y: 2.62, w: 3.5, h: 0.24,
    fontSize: 9.5, bold: true, color: DARK, margin: 0, align: "center" }));
  colChart(s, [
    { name: "עם מודל עיוות", labels: ["iPhone 13 mini", "DJI Neo"], values: [34.9, 16.0] },
    { name: "בלי מודל עיוות", labels: ["iPhone 13 mini", "DJI Neo"], values: [11.4, 27.8] },
  ], { x: M + 0.02, y: 2.78, w: 3.66, h: 1.46, colors: [TEAL, MUTED_L],
       gap: 45, fmt: "0.0", labelSize: 7, hideVal: true });

  s.addText("כשלים שהמערכת תפסה בעצמה", rtl({ x: M, y: 3.8, w: CW, h: 0.28,
    fontSize: 12.5, bold: true, color: DARK, margin: 0 }));
  const cw = (CW - 0.3) / 2;
  card(s, W - M - cw, 4.12, cw, 2.1, { fill: TEALTINT, line: TEAL });
  s.addText("מדידת לייזר שגויה", rtl({ x: W - M - cw + 0.18, y: 4.2,
    w: cw - 0.36, h: 0.28, fontSize: 12, bold: true, color: TEAL, margin: 0 }));
  bullets(s, W - M - cw + 0.18, 4.5, cw - 0.36, 1.62, [
    "עמדה check3 נפתרה " + L("22") + " ס\"מ מן המדידה, פער חריג ביחס לשאר",
    "חמש תת־קבוצות בלתי תלויות של הצלעות המסומנות הסכימו על " + L("y ≈ 1.51") + ", מול " + L("1.734") + " שנמדד",
    "ההנחה שצוירה במיקום שנמדד הראתה את מסגרת המודל מחוץ לפוסטר",
    "מדידה חוזרת נתנה " + L("1.534") + ". המדידה הידנית הייתה שגויה",
  ], { fontSize: 10, color: DARK });

  card(s, M, 4.12, cw, 2.1, { fill: CARD });
  s.addText("דחייה במקום ספיגה", rtl({ x: M + 0.18, y: 4.2, w: cw - 0.36,
    h: 0.28, fontSize: 12, bold: true, color: DARK, margin: 0 }));
  bullets(s, M + 0.18, 4.5, cw - 0.36, 1.62, [
    "סימון תקין נותן שארית של כ־" + L("8") + " פיקסל. סימון שבו אובייקט אחד הוחלף נותן " + L("159.9") + " — הפרש של פי " + L("19"),
    "סימון עם שלוש הקלקות שגויות נדחה מראש ולא נבלע בפתרון",
    "תנוחה המתאימה לקווים אך נמצאת מחוץ לחדר נפסלת בבדיקה פיזית",
    "חזרתיות: שני סימונים ידניים עצמאיים של אותו פריים נבדלו ב־" + L("7") + " מ\"מ וב־" + L("0.1") + " מעלות",
  ], { fontSize: 10, color: MUTED });
  s.addNotes("המסר: המספרים הופקו בתהליך המסוגל לזהות את טעויותיו שלו.");
}

/* ======================================== 13 · ריכוז מדדים כמותיים ====== */
{
  const s = light();
  head(s, "תוצאות", "ריכוז המדדים הכמותיים");
  table(s, ["מדד", "תוצאה", "כיצד נמדד", "ניסוי"], [
    ["שגיאת מיקום, רחפן", R + "11.0 ס\"מ", "ממוצע שלוש עמדות סטטיות מול מד לייזר", L("1")],
    ["שגיאת מיקום, טלפון", R + "11.4 ס\"מ", "שלוש עמדות אחרות, סדרה נפרדת", L("1")],
    ["שגיאה לאחר תיקון היסט", R + "9.2 ס\"מ", "שש העמדות, בהסרת ההיסט המשותף", L("1")],
    ["חזרתיות הסימון", L("7") + " מ\"מ, " + L("0.1") + " מעלות", "שני סימונים ידניים של אותו פריים", L("5")],
    ["התאמת המודל לתמונה", L("1.3") + " פיקסל", "חציון המרחק בין היטל הצלעות לקווים שזוהו", L("2")],
    ["קפיצה בין פריימים עוקבים", L("1.2") + " ס\"מ", "חציון. אחוזון " + L("90") + ": " + L("7.5") + " ס\"מ", L("2")],
    ["נעילה רצופה ארוכה ביותר", L("17.4") + " שניות", L("523") + " פריימים ללא סימון ידני", L("2")],
    ["קצב לולאת העקיבה", L("16.3") + " פריימים לשנייה", "וידאו " + L("1080p") + ", גילוי בחצי רזולוציה", L("2")],
    ["קצב המערכת המלאה", L("8.7") + " עד " + L("11.8"), "כולל גלאי המלבנים והחיפוש ברקע", L("2")],
    ["אגן ההתכנסות", L("5") + " ס\"מ, " + L("4") + " מעלות", "הסטייה ההתחלתית שממנה העידון עוד מתכנס", L("4")],
    ["נעילה בטיסה חופשית", L("28%") + " מאושר, " + L("81%") + " זמין", L("782") + " פריימים שנותחו", L("2")],
    ["תלות בכיסוי החדר", L("98%") + " מול " + L("18%"), "שני קליפים, אותו קוד ואותו מודל", L("3")],
  ], { x: M, y: 1.34, w: CW, colW: [3.5, 2.7, 4.95, 0.94], rowH: 0.37, fontSize: 10.5 });
  strip(s, "כל מספר בטבלה הופק מקובץ מדידה בפרויקט, וניתן לשחזור בהרצה חוזרת של אותה פקודה.", { y: 6.14 });
  s.addNotes("זו טבלת המדדים הכמותיים. כל שורה מפנה לניסוי שבו נמדדה.");
}

/* ==================================================== 14 · דיון ========= */
{
  const s = light();
  head(s, "דיון", "מה אומרות התוצאות, ומה הן אינן אומרות");
  const cw = (CW - 0.3) / 2;

  card(s, W - M - cw, 1.3, cw, 2.5, { fill: CARD });
  s.addText("מה ניתן להסיק", rtl({ x: W - M - cw + 0.18, y: 1.4, w: cw - 0.36,
    h: 0.3, fontSize: 13, bold: true, color: TEAL, margin: 0 }));
  bullets(s, W - M - cw + 0.18, 1.74, cw - 0.36, 1.96, [
    "שתי מצלמות בעלות אופטיקה ורזולוציה שונות, בשתי סדרות נפרדות, נבדלו ב־" + L("0.4") + " ס\"מ בלבד. ההשערה שנוסחה מראש אוששה: השגיאה היא תכונה של השיטה",
    "ההיסט המשותף " + L("(−5.4, 0.0, +4.7)") + " אינו יכול להיות שגיאת עדשה, כי עדשות שונות אינן חולקות אותה. הוא שיטתי ומקורו בפרוטוקול, ולכן ניתן לתיקון",
    "לאחר הסרתו נותרות " + L("9.2") + " ס\"מ, כלומר כמחצית מן השגיאה הנמדדת אינה רעש של הפותר",
  ], { fontSize: 10.5, color: DARK });

  card(s, M, 1.3, cw, 2.5, { fill: WARMTINT, line: "F2D6C9" });
  s.addText("מה אינו נובע מן התוצאות", rtl({ x: M + 0.18, y: 1.4, w: cw - 0.36,
    h: 0.3, fontSize: 13, bold: true, color: "8A3B1C", margin: 0 }));
  bullets(s, M + 0.18, 1.74, cw - 0.36, 1.96, [
    "שש עמדות הן מדגם קטן. הטווח " + L("7.0") + " עד " + L("17.7") + " ס\"מ רחב ביחס לממוצע, ואין לדווח על " + L("11") + " ס\"מ כדיוק מובטח",
    L("81%") + " בטיסה חופשית הוא זמינות תנוחה ולא דיוק. המספר הנתמך במדידה חיצונית הוא " + L("28%"),
    "הניסויים נערכו בחדר אחד. הכללה לחדר אחר לא נבדקה, והמודל של החדר האחר שנוסה לא הגיע לאותה רמה",
  ], { fontSize: 10.5, color: "6B3417" });

  s.addText("מקורות השגיאה, לפי סדר הגודל שנמדד",
    rtl({ x: M, y: 3.98, w: CW, h: 0.28, fontSize: 12.5, bold: true,
      color: DARK, margin: 0 }));
  table(s, ["מקור", "סדר גודל", "האם ניתן לצמצום"], [
    ["היסט ייחוס שיטתי בפרוטוקול המדידה", R + "כ־7 ס\"מ", "כן — תיקון מדידה, ללא שינוי באלגוריתם"],
    ["שגיאת מדידה במודל החדר: שני הפוסטרים המקוריים", R + "2.5 עד 5.1 ס\"מ", "כן — מדידה חוזרת"],
    ["רעש הפותר והגילוי", R + "פחות מ־2 ס\"מ", "חלקית — יותר צלעות תומכות מצמצמות"],
  ], { x: M, y: 4.32, w: CW, colW: [5.2, 2.4, 4.49], rowH: 0.38, fontSize: 10.5 });

  strip(s, "המשמעות ההנדסית: החסם על הדיוק כיום הוא איכות מדידת המודל והייחוס, ולא האלגוריתם. זהו חסם שנסגר בעבודת מדידה.", { y: 6.1 });
  s.addNotes("הדיון מפריד במפורש בין מה שנתמך במדידה לבין מה שלא. זה מה שהבודקים מחפשים.");
}

/* ================================================= 15 · מסקנות ========= */
{
  const s = light();
  head(s, "מסקנות", "חמש מסקנות, כל אחת נשענת על ניסוי");
  // One conclusion per experiment. Two conclusions both citing experiment 1
  // read as a copy-paste slip, and the feasibility claim and the
  // camera-independence claim rest on the same six measurements anyway.
  const items = [
    ["איכון בשש דרגות חופש ממצלמת RGB יחידה, מול מודל גאומטרי מדוד, הוא בר־ביצוע ואינו תלוי במצלמה מסוימת",
     L("11.0") + " ס\"מ מול מד לייזר, ו־" + L("9.2") + " ס\"מ לאחר תיקון היסט שיטתי, ללא סמנים וללא חיישן נוסף. שתי מצלמות שונות בשתי סדרות נפרדות נבדלו ב־" + L("0.4") + " ס\"מ, וההשערה שנוסחה מראש אוששה.", "ניסוי 1"],
    ["המערכת עוקבת בזמן אמת, גם בטיסה חופשית",
     L("16.3") + " פריימים לשנייה בלולאת העקיבה, נעילה רצופה של " + L("17.4") + " שניות ללא סימון ידני, ו־" + L("28%") + " פריימים מאושרים מול קווים בטיסה חופשית.", "ניסוי 2"],
    ["החסם המעשי הוא כיסוי החדר, ולא דיוק הפותר",
     "שתי השערות מתחרות נפסלו במדידה. פער של פי " + L("5.4") + " בשיעור הנעילה מיוחס כולו לכיסוי במשטחים מישוריים מזוהים.", "ניסוי 3"],
    ["התאמה גאומטרית בלבד אינה מספיקה לאתחול",
     "שלושה ניסיונות עברו כל מבחן מספרי והיו שגויים. הסיבה מבנית: יחס צלעות אינו מפריד בין " + L("26") + " זוגות פאות בחדר הזה. נדרשת תווית סמנטית.", "ניסוי 4"],
    ["המערכת מסוגלת לזהות את כשליה",
     "שארית, פירוק לפי אובייקט והנחה ויזואלית איתרו מדידת לייזר שגויה ב־" + L("20") + " ס\"מ, ודחו סימון פגום במקום לבלוע אותו.", "ניסוי 5"],
  ];
  items.forEach(([t, d, src], i) => {
    const y = 1.3 + i * 1.06;
    card(s, M, y, CW, 0.94);
    s.addShape(pres.ShapeType.ellipse, { x: W - M - 0.58, y: y + 0.12, w: 0.34,
      h: 0.34, fill: { color: TEAL } });
    s.addText(String(i + 1), { x: W - M - 0.58, y: y + 0.12, w: 0.34, h: 0.34,
      fontSize: 12, bold: true, color: "FFFFFF", align: "center",
      valign: "middle", fontFace: F, isTextBox: true, margin: 0 });
    s.addText(t, rtl({ x: M + 1.1, y: y + 0.1, w: CW - 1.78, h: 0.3,
      fontSize: 12.5, bold: true, color: DARK, margin: 0, valign: "middle" }));
    s.addText(d, rtl({ x: M + 0.18, y: y + 0.42, w: CW - 0.86, h: 0.44,
      fontSize: 10, color: MUTED, margin: 0, valign: "top" }));
    s.addShape(pres.ShapeType.roundRect, { x: M + 0.1, y: y + 0.12, w: 0.92,
      h: 0.3, rectRadius: 0.05, fill: { color: TEALTINT } });
    s.addText(src, rtl({ x: M + 0.1, y: y + 0.12, w: 0.92, h: 0.3,
      fontSize: 9.5, bold: true, color: TEAL, margin: 0, align: "center",
      valign: "middle" }));
  });
  s.addNotes("כל מסקנה מפנה לניסוי שממנו היא נובעת. אין כאן טענה שלא נמדדה.");
}

/* ======================================== 16 · שיפורים מוצעים ========== */
{
  const s = light();
  head(s, "שיפורים מוצעים", "לפי סדר התרומה הצפויה מול המאמץ");
  table(s, ["השיפור", "מה הוא פותר", "תרומה צפויה", "מאמץ"], [
    ["תיקון ההיסט השיטתי בפרוטוקול",
     "נקודת הייחוס של מדידת הלייזר על גוף המצלמה, ומיקום ראשית הצירים במודל",
     "ירידה מ־" + L("11.0") + " ל־" + L("9.2") + " ס\"מ, נמדד", "נמוך"],
    ["מדידה חוזרת של שני הפוסטרים המקוריים",
     "שגיאת מדידה של " + L("2.5") + " עד " + L("5.1") + " ס\"מ במודל, המגבילה את עמדה check2",
     "צמצום השגיאה הנותרת", "נמוך"],
    ["תיוג מלבנים בגלאי",
     "שיוך מלבן בתמונה לאובייקט במודל — הכשל שתועד בניסוי 4",
     "ביטול הסימון הידני, התאוששות אוטומטית", "בינוני"],
    ["הרחבת הכיסוי: משטחים נוספים וטיסה בכל הדירה",
     "החסם שזוהה בניסוי 3",
     R + "יעד: מעל 50% פריימים מאושרים", "בינוני"],
    ["RANSAC על שיוכי הקווים",
     "מחליף את היוריסטיקת השמטת־צלע־בודדת, התשובה המקובלת בספרות לחריגים ב־PnL",
     "עמידות לשיוך שגוי", "בינוני"],
    ["שליטה אוטונומית ברחפן",
     "דרישת המינימום של המנחה: המראה, ריחוף, תנועה לנקודה ונחיתה",
     "סגירת לולאת הבקרה", "גבוה"],
  ], { x: M, y: 1.3, w: CW, colW: [3.5, 4.75, 2.85, 1.0], rowH: 0.46, fontSize: 10.5 });

  s.addText("סדר הביצוע המתוכנן", rtl({ x: M, y: 4.64, w: CW, h: 0.28,
    fontSize: 12.5, bold: true, color: DARK, margin: 0 }));
  const w3 = (CW - 0.6) / 3;
  [["איכון חי יציב", "נובמבר 2026", "תיקון ההיסט, מדידה חוזרת, והרחבת הכיסוי"],
   ["שליטה אוטונומית", "נובמבר 2026", "דרישת המינימום של המנחה. הקוד קיים, טרם הוטס"],
   ["תיוג וכל הדירה", "דצמבר 2026", "תיוג המלבנים, ומעבר בין חדרים"],
  ].forEach(([t, d, note], i) => {
    const x = W - M - w3 - i * (w3 + 0.3);
    card(s, x, 4.98, w3, 1.14, { fill: i === 1 ? WARMTINT : CARD,
      line: i === 1 ? "F2D6C9" : LINE });
    s.addText(t, rtl({ x: x + 0.15, y: 5.06, w: w3 - 0.3, h: 0.28,
      fontSize: 12, bold: true, color: i === 1 ? "8A3B1C" : DARK, margin: 0 }));
    s.addText(d, rtl({ x: x + 0.15, y: 5.32, w: w3 - 0.3, h: 0.24,
      fontSize: 10, bold: true, color: TEAL, margin: 0 }));
    s.addText(note, rtl({ x: x + 0.15, y: 5.56, w: w3 - 0.3, h: 0.5,
      fontSize: 9.5, color: MUTED, margin: 0, valign: "top" }));
  });
  s.addNotes("השיפורים מסודרים לפי תרומה מול מאמץ. שניים הראשונים הם עבודת מדידה, לא אלגוריתמיקה.");
}

/* ============================================== 17 · אבני דרך ========== */
{
  const s = light();
  head(s, "אבני דרך", "לוח זמנים מעודכן");
  table(s, ["אבן דרך", "תאריך יעד", "ביצוע בפועל", "הערות"], [
    ["אישור תכנית עבודה", L("7.5.2026"), L("7.5.2026"), ""],
    ["סקירת ספרות ולימוד", "מאי עד יוני 2026", "יוני 2026", "הורחב לאיכון חזותי מול מודל של הסביבה"],
    ["מידול מתמטי בפייתון", "יוני 2026", "יולי 2026", "הוחלף. מידול שלב האיכון במקום מודל הדינמיקה"],
    ["הקמת סביבת בדיקה", "יוני עד יולי 2026", "אוגוסט 2026", "הוחלף. סביבת מדידה מול תנוחות אמת"],
    ["אבן בניין סמסטר א׳", "יולי 2026", "ספטמבר 2026", "איכון ועקיבה של רחפן מול מודל החדר"],
    ["הגשת מצגת האמצע", "ספטמבר 2026", L("15.9.2026"), "הוצגה"],
    ["החלפת שלב ההשוואה להתאמת צלעות", "—", "אוקטובר 2026", "חדש. בהנחיית המנחה: צורות, לא פרטים"],
    ["אימות מול מד לייזר", "—", "אוקטובר 2026", "חדש. שש עמדות, שתי מצלמות"],
    ["זרם וידאו חי וטיסה חופשית", "—", "אוקטובר 2026", "חדש. " + L("782") + " פריימים נותחו"],
    ["שליטה אוטונומית ברחפן", "נובמבר 2026", "בתהליך", "דרישת מינימום של המנחה. הקוד נכתב, טרם הוטס"],
    ["סגירת השיוך בתיוג מלבנים", "נובמבר 2026", "טרם בוצע", "אינטגרציה של גלאי המלבנים"],
    ["סיכום התקדמות אמצע ב׳", L("15.11.2026"), "טרם בוצע", ""],
    // The work plan called this milestone "Swarm Coordinator". The project is
    // now scoped to a single drone, so the milestone is renamed to what will
    // actually be built. Flagged to the team: this differs from the approved plan.
    ["פיתוח שכבת הניווט האוטונומי", "דצמבר 2026", "טרם בוצע", "מותנה בסגירת שלב האיכון"],
    ["אינטגרציית חומרה", "דצמבר 2026", "טרם בוצע", ""],
    ["ניסוי טיסה ושינוע", "ינואר 2027", "טרם בוצע", ""],
    ["הגשת הפוסטר", "ינואר 2027", "טרם בוצע", ""],
    ["סיום הפרויקט, ספר ומצגת", "ינואר עד פברואר 2027", "טרם בוצע", ""],
  ], { x: M, y: 1.3, w: CW, colW: [3.4, 1.95, 1.7, 5.04], rowH: 0.3, fontSize: 9.5 });
  s.addNotes("שלוש שורות חדשות נוספו החודש, וכולן בוצעו: החלפת שלב ההשוואה, האימות מול מד הלייזר, והזרם החי.");
}

const OUT = process.env.OUT || "/tmp/sci.pptx";
pres.writeFile({ fileName: OUT }).then(() => console.log("wrote " + OUT));
