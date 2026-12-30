const d = require('docx');
const {Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow,
       TableCell, WidthType, ShadingType, BorderStyle, PageBreak, LevelFormat} = d;
const fs = require('fs');

const FONT = "Arial";
// every Hebrew run needs rightToLeft, and every paragraph bidirectional,
// or Word lays the line out left-to-right and the punctuation jumps ends.
const R = (t, o={}) => new TextRun({text:t, rightToLeft:true, font:FONT, ...o});
const P = (t, o={}) => new Paragraph({bidirectional:true, alignment:AlignmentType.RIGHT,
                                      children: Array.isArray(t)?t:[R(t)], ...o});
const LRE = "\u202A", PDF = "\u202C";
// "1." in a Hebrew line renders as ".1" unless the numeral is pinned LTR
const num = (t) => t.replace(/^(\d+(?:\.\d+)*\.)\s*/, (m,g)=>LRE+g+PDF+" ");
const H = (t, lvl) => new Paragraph({heading:lvl, bidirectional:true,
                                     alignment:AlignmentType.RIGHT, children:[R(num(t))]});
// A docx numbering list puts its bullet at the LEFT end of a Hebrew line in
// both LibreOffice and, reportedly, some Word versions - the glyph is placed
// by the list, not by the text direction. A bullet character inside the RTL
// run itself is laid out by the paragraph's own direction, so it lands on the
// right in anything that renders RTL at all. A template has to look right
// when the user opens it, so this is the literal-bullet case.
const BULLET = (t) => new Paragraph({bidirectional:true, alignment:AlignmentType.RIGHT,
                                     indent:{start:360, hanging:260},
                                     spacing:{after:80},
                                     children:[R("\u2022\u00A0\u00A0" + t)]});
const CODE = (t) => new Paragraph({alignment:AlignmentType.LEFT, spacing:{before:80,after:80},
  shading:{type:ShadingType.CLEAR, fill:"F3F4F6"},
  children:[new TextRun({text:t, font:"Consolas", size:19})]});

// an obvious, clickable box: delete the text, Insert > Picture.
function PHOTO(caption, hint) {
  const W = 9360; // DXA, fits A4 with 1" margins
  return new Table({
    columnWidths:[W],
    rows:[ new TableRow({children:[ new TableCell({
      width:{size:W, type:WidthType.DXA},
      shading:{type:ShadingType.CLEAR, fill:"FAFAFA"},
      margins:{top:220,bottom:220,left:160,right:160},
      borders:{top:{style:BorderStyle.DASHED,size:8,color:"9CA3AF"},
               bottom:{style:BorderStyle.DASHED,size:8,color:"9CA3AF"},
               left:{style:BorderStyle.DASHED,size:8,color:"9CA3AF"},
               right:{style:BorderStyle.DASHED,size:8,color:"9CA3AF"}},
      children:[
        new Paragraph({bidirectional:true, alignment:AlignmentType.CENTER, spacing:{after:60},
          children:[R("◻  מקום לתמונה", {bold:true, color:"6B7280", size:22})]}),
        new Paragraph({bidirectional:true, alignment:AlignmentType.CENTER, spacing:{after:40},
          children:[R(caption, {bold:true, size:21})]}),
        new Paragraph({bidirectional:true, alignment:AlignmentType.CENTER,
          children:[R(hint, {italics:true, color:"6B7280", size:19})]}),
        new Paragraph({bidirectional:true, alignment:AlignmentType.CENTER, spacing:{before:140},
          children:[R("(למחוק את הטקסט הזה, ואז: הוספה ← תמונות)", {color:"9CA3AF", size:17})]}),
      ]})]})]});
}
const GAP = () => new Paragraph({spacing:{after:200}, children:[]});

const doc = new Document({
  styles:{ default:{
    document:{ run:{font:FONT, size:22}, paragraph:{spacing:{line:300, after:120}} },
    title:    {run:{font:FONT, size:48, bold:true, color:"111827"},
               paragraph:{spacing:{before:0, after:120}, alignment:AlignmentType.RIGHT}},
    heading1: {run:{font:FONT, size:32, bold:true, color:"0A58CA"},
               paragraph:{spacing:{before:320, after:140}, keepNext:true}},
    heading2: {run:{font:FONT, size:26, bold:true, color:"111827"},
               paragraph:{spacing:{before:240, after:100}, keepNext:true}},
  }},
  numbering:{config:[{reference:"bul", levels:[{level:0, format:LevelFormat.BULLET, text:"•",
      alignment:AlignmentType.RIGHT, style:{paragraph:{bidirectional:true, indent:{start:460, hanging:260}}}}]}]},
  sections:[{
    properties:{page:{margin:{top:1134, bottom:1134, left:1134, right:1134}}},
    children:[
      new Paragraph({heading:HeadingLevel.TITLE, bidirectional:true, alignment:AlignmentType.RIGHT,
                     children:[R("מדריך למשתמש")]}),
      P([R("איכון רחפן בחדר ללא סמנים — פרויקט 3446", {size:26, color:"4B5563"})]),
      P([R("עידן ניב ואלהר ברנד · מנחה: פרופ׳ דן פלדמן · אוניברסיטת תל אביב", {size:20, color:"6B7280"})]),
      P([R("טיוטה — התמונות טרם צולמו", {size:20, color:"B91C1C", bold:true})]),
      GAP(),

      H("1. מה המערכת עושה", HeadingLevel.HEADING_1),
      P("הרחפן משדר וידאו לטלפון. הטלפון מחובר בכבל לרספברי פיי זירו, וכל החישוב רץ על הפיי בלי מחשב: רשת זיהוי זעירה מוצאת את ארבע הפינות של החלון, חישוב גאומטרי מיישר כל צלע לקצה האמיתי בתמונה, ומודל מדוד של החדר נותן את מיקום הרחפן וכיוונו."),
      P("הדיוק שנמדד מול מד לייזר הוא 6.2 ס״מ. המודל הכללי שהתחלנו ממנו לקח 59 שניות לפריים על הפיי; הרשת שלנו לוקחת פחות משנייה."),
      PHOTO("הרחפן בחדר בזמן טיסה אוטונומית",
            "צילום רחב שמראה את הרחפן באוויר, את החלון ואת המיטה"),
      GAP(),

      H("2. מה צריך", HeadingLevel.HEADING_1),
      BULLET("רחפן DJI Neo."),
      BULLET("טלפון אנדרואיד עם DJI Fly, אפשרויות מפתח וניפוי באגים ב-USB. אייפון לא יעבוד."),
      BULLET("רספברי פיי זירו W עם Raspberry Pi OS Lite, מתאם OTG וכבל לטלפון."),
      BULLET("סרט מדידה, ועדיף גם מד לייזר לקירות הארוכים."),
      BULLET("מחשב עם Python 3.9 ומעלה."),
      PHOTO("הציוד מסודר על השולחן",
            "הרחפן, הטלפון, הפיי עם ספק הכוח, המתאם והכבל — כולם בפריים אחד"),
      GAP(),

      H("3. התקנה", HeadingLevel.HEADING_1),
      P("מתיקיית השורש של הפרויקט, לחיצה כפולה על:"),
      CODE("install.cmd"),
      P("בלינוקס וברספברי פיי:"),
      CODE("bash install.sh"),
      P("הסקריפט בונה סביבת פייתון בתוך תיקיית הפרויקט ומתקין לתוכה את מה שצריך. הוא לא נוגע בפייתון של המערכת ולא דורש הרשאות מנהל. להטסה מותקנים numpy ו-OpenCV בלבד; אם תאמנו מודלים, הוסיפו את המילה train לפקודה."),
      PHOTO("מסך סיום של ההתקנה",
            "צילום מסך של חלון הפקודה בסוף, עם השורה Done ומספרי הגרסאות"),
      GAP(),

      new Paragraph({children:[new PageBreak()]}),
      H("4. מידול החדר", HeadingLevel.HEADING_1),
      P("המערכת מחשבת את המיקום מול מודל בלוקים של החדר, ולכן חדר חדש מחייב מדידה. אין סריקה ואין ניחוש קנה מידה."),

      H("4.1 בחירת ראשית הצירים", HeadingLevel.HEADING_2),
      P("בוחרים פינה אחת של החדר ברצפה. היא הנקודה (0,0,0). שני הקירות שנפגשים בה הם y0 ו-x0, והנגדיים להם yW ו-xL."),
      P([R("רוב הטעויות במדידה הן מדידה מהפינה הלא נכונה. כדאי לצלם את החדר ולסמן על התמונה איזה קיר הוא איזה.", {bold:true})]),
      PHOTO("החדר מלמעלה או מהפינה, עם הקירות מסומנים",
            "צלמו את החדר וסמנו על התמונה y0, x0, yW, xL ואת פינת הראשית"),

      H("4.2 הרצת הסקריפט", HeadingLevel.HEADING_2),
      CODE("python code\\new_room.py --name my_room --open"),
      P("הסקריפט שואל קיר אחרי קיר. בכל קיר מוסיפים דבר שטוח (חלון, דלת, תמונה, טלוויזיה) או רהיט צמוד, ובסוף רהיטים שעומדים חופשי באמצע החדר."),
      PHOTO("צילום מסך של הסקריפט באמצע שאלה",
            "למשל השאלה על מידות החדר, או התפריט של הוספת אובייקט לקיר"),

      H("4.3 מדידת אובייקט", HeadingLevel.HEADING_2),
      P("לדבר שטוח מודדים: מרחק מהפינה לקצה הקרוב, רוחב, גובה הקצה התחתון מהרצפה, וגובה. בחלון ובדלת מודדים את המסגרת החיצונית ולא את הזכוכית — זה הקו שהמצלמה רואה."),
      P("לרהיט צמוד לקיר מודדים: מרחק מהפינה, רוחב לאורך הקיר, עומק מהקיר החוצה, וגובה התחתית והעליון."),
      PHOTO("סרט המדידה על החלון",
            "תמונה שמראה מאיפה עד איפה מודדים את רוחב מסגרת החלון"),

      H("4.4 הבדיקה אחרי כל אובייקט", HeadingLevel.HEADING_2),
      P("אחרי כל אובייקט הסקריפט מצייר את החדר, בודק חפיפות וגבהים, ומדפיס מרחקים לשכנים כדי שתשוו לסרט המדידה. אם מרחק שמודפס לא מתאים למה שמודדים בחדר — יש טעות, ואפשר למדוד מחדש במקום. אם נמצאה בעיה, אי אפשר לשמור עד שמתקנים."),
      PHOTO("ציור של קיר אחרי הוספת אובייקט",
            "אחת התמונות מתיקיית models/<שם החדר>/steps"),

      H("4.5 התמונה הכוללת", HeadingLevel.HEADING_2),
      P("בסוף מריצים בדיקה על כל החדר, ומשווים בעין שהציור נראה כמו החדר האמיתי:"),
      CODE("python code\\new_room.py --name my_room --check"),
      PHOTO("room_overview.png של החדר שלכם",
            "התמונה הכוללת: תוכנית מלמעלה וארבעת הקירות"),
      GAP(),

      new Paragraph({children:[new PageBreak()]}),
      H("5. הכנת הטלפון וכיול הסטיקים", HeadingLevel.HEADING_1),
      P("לרחפן אין SDK. השליטה נעשית על ידי שיקוף אפליקציית DJI Fly והזרקת נגיעות מגע, ולכן האפליקציה חייבת להיות על מסך הסטיקים הידני."),
      BULLET("אפשרויות מפתח, ואז ניפוי באגים ב-USB. לאשר על הטלפון ולסמן ״תמיד״."),
      BULLET("מצב ״נא לא להפריע״ דלוק. התראה שקופצת באמצע טיסה נוגעת במסך במקומכם."),
      BULLET("המסך לא ננעל ולא עובר לחיסכון."),
      P("כיול הסטיקים נעשה פעם אחת לכל טלפון, מהמחשב — גם אם תטיסו מהפיי:"),
      CODE("python code\\neo_live.py --repo ..\\DJI-Neo-to-PC-main --config configs\\idan_live_mirror.json --stick-setup"),
      P("ארבע לחיצות: כפתור ההמראה, מרכז הסטיק השמאלי, מרכז הסטיק הימני, ואז הקצה של הסטיק הימני."),
      PHOTO("מסך הסטיקים בזמן הכיול",
            "צילום מסך של הטלפון, עם ארבע נקודות הלחיצה מסומנות"),
      GAP(),

      H("6. הרצה יבשה", HeadingLevel.HEADING_1),
      CODE("bash 2_fly_dry.sh"),
      P("מחזיקים את הרחפן ביד מול החלון ובודקים שהמיקומים שמודפסים הגיוניים. שום פקודה לא נשלחת לרחפן. זה השלב שבו תופסים מודל חדר שגוי או כיול שגוי, והוא עולה שתי דקות."),
      PHOTO("הרחפן מוחזק ביד מול החלון, והמסך מראה מיקום",
            "רצוי שהרחפן והמספרים על המסך יהיו באותה תמונה"),
      GAP(),

      H("7. טיסה", HeadingLevel.HEADING_1),
      CODE("bash 3_fly.sh"),
      P("t להמראה, g למשימה. h עוצר מיד, l מנחית, q יוצא."),
      P([R("אצבע על h לאורך כל הטיסה, ומישהו מוכן לתפוס.", {bold:true, color:"B91C1C"})]),
      PHOTO("הטיסה האוטונומית",
            "אפשר גם רצף של שלוש תמונות: המראה, התקדמות מעל המיטה, נחיתה"),
      GAP(),

      H("8. מגבלות ידועות", HeadingLevel.HEADING_1),
      BULLET("הרשת מזהה בצורה אמינה חלונות. היא אומנה על הקלטות מחדר אחד, ובחדר אחר כדאי לבדוק קודם בהרצה יבשה מה מזוהה."),
      BULLET("כשהרחפן קרוב לקיר החלון חתוך בתמונה, ואז אין מיקום. בשלב הסיבוב הזיהוי נשען על הג׳יירו החזותי יחד עם זיהוי חלון."),
      BULLET("קוד המשימה עדיין מכיר את שמות החלונות של החדר שטסנו בו, את הקירות שעליהם הם נמצאים ואת המיטה שעליה נוחתים. הצעד הבא הוא שיקרא אותם מקובץ מודל החדר."),
      BULLET("באור חלש DJI מודיע שאינו יכול לרחף במדויק, וההודעה מכסה חלק מהתמונה. צריך אור בחדר."),
      GAP(),
      P([R("הערה: כל התמונות במסמך הן מקומות שמורים. למחוק את הטקסט בתוך המסגרת המקווקוות ולהכניס תמונה במקומו.", {italics:true, color:"6B7280", size:19})]),
    ]
  }]
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync("guide.docx", b); console.log("guide.docx written, " + b.length + " bytes"); });
