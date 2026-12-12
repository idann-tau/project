#!/usr/bin/env python3
import sys, os, subprocess, tempfile
import time
import sys
import numpy as np

# טעינת המודולים מהפרויקט
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'wedge-solver'))
from wedge_pnp_solver import build_wedge_system, _sympy_poly_to_msolve, MSOLVE_BIN, generate_k_digit_matrices
from multimodular_benchmark import parse_Fp_parametrization


def get_msolve_result(prime, poly_strs, trace_in_path=None, trace_out_path=None):
    """
    Runs msolve, handles trace caching, and returns results along with execution times.
    """
    var_names = "q2,q3,q4"
    input_text = f"{var_names}\n{prime}\n" + ",\n".join(poly_strs) + "\n"

    with tempfile.NamedTemporaryFile(mode='w', suffix='.ms', delete=False) as f:
        f.write(input_text)
        tmp_path = f.name

    # -v 1 forces msolve to print internal timings to stderr
    cmd = [MSOLVE_BIN, "-f", tmp_path, "-v", "1"]

    if trace_out_path:
        cmd += ["-t", trace_out_path]
    elif trace_in_path:
        cmd += ["-u", trace_in_path]

    # --- Start Benchmark ---
    start_time = time.perf_counter()
    result = subprocess.run(cmd, capture_output=True, text=True)
    end_time = time.perf_counter()
    # -----------------------

    os.unlink(tmp_path)

    # Process Wall Time (Python's perspective)
    total_wall_time = end_time - start_time

    if result.returncode != 0:
        print(f"Error running msolve for prime {prime}: {result.stderr}", file=sys.stderr)
        return None, None

    # Parse msolve's internal mathematical engine timings from stderr
    internal_msolve_time = 0.0
    for line in result.stderr.splitlines():
        # Look for the summary time printed at the end of msolve execution
        if "msolve elapsed time" in line or "Total time" in line:
            try:
                # Extracts the float number representing seconds
                internal_msolve_time = float(line.split()[-2].replace('s', ''))
            except (ValueError, IndexError):
                pass

    parsed_data = parse_Fp_parametrization(result.stdout)

    timings = {
        "total_wall_time": total_wall_time,
        "internal_engine_time": internal_msolve_time
    }

    return parsed_data, timings


def format_polynomial(parsed_data, prime):
    """מסדר את הפולינום להדפסה יפה בדו"ח"""
    if 'error' in parsed_data:
        return f"Error: {parsed_data['error']}"

    coeffs = parsed_data['w_coeffs']
    deg = parsed_data['w_degree']

    out = f"w(t) = t^{deg}\n"
    for i in range(1, 4):
        out += f"       + {coeffs[deg - i]}*t^{deg - i}\n"
    out += "       ... (terms omitted for brevity) ...\n"
    for i in range(deg - 2, deg + 1):
        if deg - i == 0:
            out += f"       + {coeffs[deg - i]}\n"
        else:
            out += f"       + {coeffs[deg - i]}*t^{deg - i}\n"
    out += f"       = 0 mod {prime}"
    return out


def generate_report():
    # 1. הכנת המערכת
    A, B, C = generate_k_digit_matrices(2, seed=42)
    eqs_dehom, P_obj_sym, eqs_homog, pairs = build_wedge_system(A, B, C, verbose=False)
    eqs_3 = eqs_dehom[:3]
    poly_strs = [_sympy_poly_to_msolve(eq) for eq in eqs_3]

    p1 = 1073741789
    p2 = 1073741827

    # 2. הרצות אמת ב-msolve

    with tempfile.NamedTemporaryFile(suffix='.btr', delete=False) as tf:
        trace_file = tf.name

    try:
        # 1. Run the first prime and SAVE the trace
        res_p1, time1 = get_msolve_result(p1, poly_strs, trace_out_path=trace_file)
        res_p2, time2 = get_msolve_result(p2, poly_strs, trace_in_path=trace_file)

    finally:
        # Clean up the trace file when done
        if os.path.exists(trace_file):
            os.unlink(trace_file)

    # 3. הדפסת הדו"ח המלא
    print("=========================================================================================")
    print("  דו\"ח הפעלת אלגוריתם F4 ומנגנון TRACE על בעיית ה-Wedge PnP")
    print("=========================================================================================\n")

    print("1. הבעיה הספציפית: 3 פולינומים עם 3 נעלמים")
    print("-----------------------------------------------------------------------------------------")
    print("המערכת נגזרת משיטת ה-Wedge לאחר דה-הומוגניזציה (q1=1).")
    print("מתקבלים 3 פולינומים ממעלה 4, עם 3 נעלמים (q2, q3, q4).")
    print("אלו משוואות הקלט האמיתיות שלנו שנוצרו מהקוד:\n")

    for i, eq in enumerate(eqs_3):
        clean_eq = str(eq).replace("**", "^")
        print(f"M0{i + 1}:\n{clean_eq} = 0\n")

    print("\n2. חישוב אלגוריתם F4 על הראשוני הראשון (ללא TRACE)")
    print("-----------------------------------------------------------------------------------------")
    print(f"מספר ראשוני: p1 = {p1}")
    print("בשלב זה (Cold Start), האלגוריתם לא מכיר את הגיאומטריה של הבעיה וחייב לבצע את החישוב הסימבולי המלא.\n")

    print(" * צעד 1: יצירת מונומים והרחבה (Critical Pairs)")
    print("   האלגוריתם מכפיל את המשוואות במונומים שונים כדי לייצר שורות חדשות במטריצת מקולי,")
    print("   ומסדר את כל המונומים בסדר יורד בעמודות (החל מ-q2^4 ועד לקבועים).\n")

    print(" * צעד 2: דירוג המטריצה (חיפוש Pivots) - הפעולה הכבדה")
    print("   האלגוריתם מבצע סריקה אלגברית:")
    print("   -> סורק עמודה 1 (q2^4), מאתר Pivot בשורה 1.")
    print(f"   -> מכפיל את שורה 1 בהופכי המודולרי מודולו {p1}.")
    print("   -> מחסר את שורה 1 מהשורות תחתיה כדי לאפס את העמודה.")
    print("   -> סורק עמודה 2 (q2^3*q3), מאתר Pivot בשורה 5, ומאפס תחתיה.")
    print("   (תהליך חיפוש זה חוזר על עצמו עבור אלפי שורות).\n")

    print(" * צעד 3: שמירת ה-TRACE")
    print("   האלגוריתם שומר את 'מפת הדרכים' של הדירוג בזיכרון: באילו שורות השתמשנו כאיברי ציר (Pivots)")
    print("   ואילו פעולות חיסור ביצענו.\n")

    print(" * צעד 4: חילוץ התוצאה (RUR)")
    print("   מתוך המטריצה המדורגת מחולץ פולינום חד-ממדי. להלן פולינום האמת שהתקבל מ-msolve:")
    print(format_polynomial(res_p1, p1))

    print("\n\n3. חישוב אלגוריתם F4 על הראשוני השני (עם TRACE)")
    print("-----------------------------------------------------------------------------------------")
    print(f"מספר ראשוני: p2 = {p2}")
    print("כעת, המנוע משתמש בקובץ ה-Trace שנשמר מהראשוני הראשון כדי לחסוך את זמן החישוב.\n")

    print(" * צעד 1: דילוג על חיפוש סימבולי")
    print("   האלגוריתם פותח בזיכרון שלד מטריצה זהה לחלוטין. הוא אינו מייצר מונומים מחדש.\n")

    print(" * צעד 2: הצבה נומרית (Evaluation)")
    print(f"   מקדמי 3 המשוואות מחושבים מחדש מודולו {p2} ומוצבים לשלד הקיים.\n")

    print(" * צעד 3: ביצוע פעולות לפי ה-TRACE (ללא חיפוש Pivots)")
    print("   אין סריקת עמודות! האלגוריתם מפעיל את מפת הדרכים 'על עיוור':")
    print(f"   -> פקודת Trace: הכפל שורה 1 בהופכי המודולרי (מבוצע חישוב מהיר מודולו {p2}).")
    print("   -> פקודת Trace: חסר שורה 1 משורות היעד.")
    print("   -> פקודת Trace: הכפל שורה 5...")
    print("   (מכיוון שמדובר באריתמטיקה בלבד ללא סריקה, הפעולה מסתיימת במילישניות בודדות).\n")

    print(" * צעד 4: חילוץ התוצאה (RUR)")
    print("   מתקבל פולינום חדש ממעלה 40. להלן פולינום האמת שהתקבל מ-msolve:")
    print(format_polynomial(res_p2, p2))

    print("\n\nסיכום:")
    print("-----------------------------------------------------------------------------------------")
    print("כפי שניתן לראות מתוצאות הריצה, אלגוריתם F4 משתמש ב-Trace כדי להפריד בין למידת המבנה")
    print("האלגברי של הבעיה ב-p1, לבין פתרון אריתמטי מהיר ב-p2 ובראשוניים הבאים.")
    print("בסוף התהליך משולבים כל הפולינומים ממעלה 40 (שהוצגו מעלה) בעזרת CRT לפולינום יחיד")
    print("מעל השדה הרציונלי.")
    print("=========================================================================================")
    print(f"Prime {p1} (Trace Generation):")
    print(f"  └─ Internal Math Time: {time1['internal_engine_time']:.4f}s")
    print(f"  └─ Full Process Time:  {time1['total_wall_time']:.4f}s\n")
    print(f"Prime {p2} (Trace Applied):")
    print(f"  └─ Internal Math Time: {time2['internal_engine_time']:.4f}s")
    print(f"  └─ Full Process Time:  {time2['total_wall_time']:.4f}s")

if __name__ == '__main__':
    generate_report()