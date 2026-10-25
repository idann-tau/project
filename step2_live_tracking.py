import cv2
import numpy as np
import open3d as o3d
from plyfile import PlyData

# 3D coordinates of the points in the room
points_3d = np.array([
    [2.3, -1.2, 3.9],
    [4.6, 0.11, 2.0],
    [4.4, 2.2, 0.033],
    [5.6, -0.8, -1.2]
], dtype=np.float32)

points_2d = []
reference_captured = False
frozen_frame = None


def mouse_callback(event, x, y, flags, param):
    global points_2d, reference_captured
    if event == cv2.EVENT_LBUTTONDOWN and reference_captured and len(points_2d) < 4:
        points_2d.append([x, y])
        print(f"Point {len(points_2d)} selected: ({x}, {y})")


def main():
    global reference_captured, points_2d, frozen_frame

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="3D Camera View", width=800, height=600)

    plydata = PlyData.read("room_model.ply")
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.stack([plydata['vertex'][c] for c in ['x', 'y', 'z']], axis=-1))
    vis.add_geometry(pcd)

    cap = cv2.VideoCapture(1)
    K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1))

    cv2.namedWindow("Tracking")
    cv2.setMouseCallback("Tracking", mouse_callback)

    print("System ready. Press [SPACE] to capture and freeze the frame.")

    while True:
        ret, frame = cap.read()
        if not ret: break

        # If not captured, show live feed. If captured, show the frozen frame.
        display_frame = frozen_frame if reference_captured else frame.copy()

        key = cv2.waitKey(1) & 0xFF
        if key == 32 and not reference_captured:  # SPACE pressed
            reference_captured = True
            frozen_frame = frame.copy()
            print("Frame frozen! Click 4 points on the frozen image.")

        # Draw selected points
        for pt in points_2d:
            cv2.circle(display_frame, (pt[0], pt[1]), 5, (0, 255, 0), -1)

        # State control: once 4 points are picked, we are no longer "frozen"
        tracking_active = (len(points_2d) == 4)
        display_frame = frame.copy() if tracking_active else (frozen_frame if reference_captured else frame.copy())
        # Once 4 points are picked, proceed to tracking
        if len(points_2d) == 4:
            good_new = np.array(points_2d, dtype=np.float32)
            success, rvec, tvec = cv2.solvePnP(points_3d, good_new, K, dist_coeffs, flags=cv2.SOLVEPNP_EPNP)

            if success:
                # TO-DO: Add ORB feature matching logic here to update 'good_new'
                # for the live feed, then use the updated coordinates in solvePnP.
                print("Pose calculated successfully!")

        if tracking_active:
            success, rvec, tvec = cv2.solvePnP(points_3d, good_new, K, dist_coeffs, flags=cv2.SOLVEPNP_EPNP)
            if success:
                # Convert Rotation Vector to Rotation Matrix
                R, _ = cv2.Rodrigues(rvec)

                # Build a 4x4 transformation matrix
                # Note: Open3D expects the inverse (Camera-to-World)
                T = np.eye(4)
                T[:3, :3] = R
                T[:3, 3] = tvec.flatten()

                # Apply transformation to Visualizer camera
                cam_params = vis.get_view_control().convert_to_pinhole_camera_parameters()
                cam_params.extrinsic = np.linalg.inv(T)
                vis.get_view_control().convert_from_pinhole_camera_parameters(cam_params, allow_arbitrary=True)

        cv2.imshow("Tracking", display_frame)
        vis.poll_events()
        vis.update_renderer()

        if key == ord('q'): break

    vis.destroy_window()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()