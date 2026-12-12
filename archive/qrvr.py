import cv2
import cv2.aruco as aruco


def main():
    # הגדרת סוג הסמנים שהדפסנו (4x4)
    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    parameters = aruco.DetectorParameters()

    # טיפול בתאימות גרסאות: OpenCV 4.7 ומעלה שינו את צורת הקריאה לפונקציה
    try:
        detector = aruco.ArucoDetector(aruco_dict, parameters)
        is_new_api = True
    except AttributeError:
        is_new_api = False

    print("[INIT] Opening Camera...")
    cap = cv2.VideoCapture(1)  # שנה ל-0 אם המצלמה לא נפתחת

    print("=" * 50)
    print(" ArUco Tracker is LIVE")
    print(" Point camera at markers to see detection.")
    print(" Press 'q' to quit.")
    print("=" * 50)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read from camera.")
            break

        # המרה לגווני אפור משפרת את מהירות ודיוק הזיהוי
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # חיפוש הסמנים בתמונה
        if is_new_api:
            corners, ids, rejectedImgPoints = detector.detectMarkers(gray)
        else:
            corners, ids, rejectedImgPoints = aruco.detectMarkers(gray, aruco_dict, parameters=parameters)

        # אם נמצאו סמנים, ציור ריבוע סביבם והדפסת ה-ID
        if ids is not None:
            aruco.drawDetectedMarkers(frame, corners, ids)

            # כיתוב ירוק בולט בפינת המסך לאישור זיהוי
            cv2.putText(frame, f"Markers Detected: {len(ids)}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        else:
            cv2.putText(frame, "No Markers", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("ArUco Detection Test", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()