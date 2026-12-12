import cv2
import numpy as np


def estimate_camera_position(object_points_3d, image_points_2d, camera_matrix):
    """
    מחשב את מיקום וסיבוב המצלמה בזמן אמת על סמך התאמה בין נקודות מודל לתמונה.
    """

    # וקטור עיוות העדשה (מניחים 0 אם התמונה עברה Undistortion דרך COLMAP)
    dist_coeffs = np.zeros((4, 1))

    # הפעלת אלגוריתם PnP עם מנגנון RANSAC כדי להתעלם משגיאות זיהוי/רעשים (Outliers)
    success, rotation_vector, translation_vector, inliers = cv2.solvePnPRansac(
        object_points_3d,
        image_points_2d,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None, None

    # המרת וקטור הסיבוב למטריצת סיבוב (R)
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

    # חילוץ מיקום המצלמה האמיתי במרחב (C)
    # הנוסחה: C = -R^T * t
    camera_position = -np.matrix(rotation_matrix).T * np.matrix(translation_vector)

    return camera_position, rotation_matrix


# ==========================================
# דוגמה לשימוש בזמן אמת (בתוך לולאת הוידאו שלך)
# ==========================================

# 1. מטריצת המצלמה (K) - יש לחלץ מ-COLMAP או לבצע כיול למצלמה שבה אתה משתמש
K = np.array([[800.0, 0.0, 320.0],
              [0.0, 800.0, 240.0],
              [0.0, 0.0, 1.0]], dtype=np.float64)

# 2. הנתונים שאתה מזין בכל פריים:
# מערך של נקודות תלת-ממדיות מה-PLY שזוהו כרגע (N, 3)
points_3d = np.array([[1.5, 2.0, 5.0], [2.1, 1.5, 4.8], [0.5, 3.2, 5.5], [1.0, 1.0, 4.0]], dtype=np.float64)

# מערך של הפיקסלים בתמונה החיה שמתאימים לאותן נקודות (N, 2)
points_2d = np.array([[320, 240], [400, 200], [250, 300], [350, 280]], dtype=np.float64)

# 3. הפעלת הפונקציה
position, rotation = estimate_camera_position(points_3d, points_2d, K)

if position is not None:
    print("Camera Position (X, Y, Z):\n", position)
    # כאן אתה מעביר את משתנה ה-position ישירות למשוואות שלך
else:
    print("לא ניתן היה לחשב מיקום בפריים הנוכחי.")