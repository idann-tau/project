import open3d as o3d
import numpy as np
from plyfile import PlyData

MODEL_PATH = "room_model.ply"


def main():
    print("Loading 3D model using plyfile (bypassing Open3D's strict reader)...")

    # Read the custom Gaussian Splatting PLY
    plydata = PlyData.read(MODEL_PATH)

    # Extract just the pure X, Y, Z coordinates
    x = np.array(plydata['vertex']['x'])
    y = np.array(plydata['vertex']['y'])
    z = np.array(plydata['vertex']['z'])
    points = np.stack((x, y, z), axis=-1)

    # Create a clean Open3D Point Cloud object
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    print("\n--- Instructions ---")
    print("1. Navigate the 3D room to find clear corners.")
    print("2. Hold [Shift] and [Left Click] to pick exactly 4 distinct points.")
    print("3. Close the window (X) when done, and the coordinates will be printed.")

    # Open the visualizer with editing mode
    o3d.visualization.draw_geometries_with_editing([pcd])


if __name__ == "__main__":
    main()