import open3d as o3d
import numpy as np

p=o3d.io.read_point_cloud('splat.ply')

num_points = np.asarray(p.points).shape[0]
print("Number of points:", num_points)

xyz = np.asarray(p.points)
print("XYZ shape:", xyz.shape)
print('mean of xyz:', np.mean(xyz, axis=0))
print('std of xyz:', np.std(xyz, axis=0))
print('min of xyz:', np.min(xyz, axis=0))
print('max of xyz:', np.max(xyz, axis=0))
print("XYZ example:", xyz[:5])   # first 5 points

colors = np.asarray(p.colors)
print(colors.shape)

# o3d.visualization.draw_geometries([p])