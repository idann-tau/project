import cv2


def generate_markers():
    # בחירת מילון סמנים סטנדרטי (4x4 פיקסלים פנימיים, מספיק ל-50 סמנים שונים)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    # ניצור 4 סמנים (ID 0, 1, 2, 3)
    for i in range(4):
        # יצירת תמונה בגודל 400x400 פיקסלים לכל סמן
        marker_img = cv2.aruco.generateImageMarker(aruco_dict, i, 400)

        filename = f"aruco_marker_{i}.png"
        cv2.imwrite(filename, marker_img)
        print(f"Generated {filename}")


if __name__ == "__main__":
    generate_markers()