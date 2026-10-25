#include "msolve/msolve.h"

// פונקציית גשר שמקבלת את שם הקובץ ומצביע ל-Trace
int solve_with_trace_bridge(char* filename, void** trace_ptr) {
    // כאן אנחנו קוראים לפונקציות הליבה של msolve
    // בשימוש ב-trace_ptr כדי לשמור את המצב בין ריצה לריצה
    return msolve_solve_file(filename, trace_ptr);
}