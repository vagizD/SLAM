import os
import numpy as np
from utils import get_data
from tools.linear_transformations import get_projection_matrix, get_intrinsics_matrix
from tools.keypoints import get_descriptors_and_keypoints
from tools.inliers import get_inliers, get_inliers2
from tools.tracks import get_tracks
from tools.triangulation import get_triangulation
from tools.poses import get_poses

from common.trajectory import Trajectory
from common.dataset import Dataset


def estimate_trajectory(data_dir, out_dir):
    if not os.environ.get('CHECKER'):
        save_path = os.path.join(out_dir, 'save_results')
    else:
        save_path = None

    images, poses, intrinsics = get_data(data_dir)

    support_images = {k: v for k, v in images.items() if 'with_poses' in v}  # sorted
    unknown_images = {k: v for k, v in images.items() if k not in support_images}
    assert sorted(list(support_images.keys())) == list(support_images.keys())

    K = get_intrinsics_matrix(intrinsics)
    projection_matrices = {
        img: get_projection_matrix(img, poses, K)
        for img in support_images
    }

    keypoints, descriptors = get_descriptors_and_keypoints(images, save_path=save_path)
    inliers = get_inliers(support_images, keypoints, descriptors)
    tracks = get_tracks(support_images, inliers)
    scene_points, image2inliers, image2scene = get_triangulation(tracks, projection_matrices, keypoints, K)

    keypoints_filt, descriptors_filt = {}, {}
    for img in support_images:
        ids = image2inliers[img]
        all_ids = list(range(len(keypoints[img])))
        keypoints_filt[img]   = [keypoints[img][i] for i in all_ids if i in ids]
        descriptors_filt[img] = np.array([descriptors[img][i] for i in all_ids if i in ids])
    for img in unknown_images:
        keypoints_filt[img]   = keypoints[img]
        descriptors_filt[img] = descriptors[img]

    inliers2 = get_inliers2(
        support_images, unknown_images, keypoints_filt, descriptors_filt
    )
    unknown_poses = get_poses(unknown_images, image2scene, inliers2, keypoints_filt, K)

    m = len(images)
    n = len(support_images)
    print("\n\n")
    print(f"# of images               : {m}")
    print(f"# of support images       : {n}")
    print(f"Keypoints per image       : {np.mean([len(k) for k in keypoints.values()]):.2f}")
    print(f"# of support pairs        : {n * (n - 1) // 2}")
    print(f"# of pairs with inliers   : {len(inliers)}")
    print(f"Inliers per support pair  : {np.mean([len(t) for t in inliers.values()]):.2f}")
    print(f"Tracks found              : {len(tracks)}")
    print(f"Tracks per inliers pair   : {len(tracks) / len(inliers):.2f}")
    print(f"Scene points found        : {len(scene_points)}")
    print(f"Scene points per track    : {len(scene_points) / len(tracks):.2f}")
    print(f"# of pairs with inliers2  : {len(inliers2)}")
    print(f"Inliers2 per support pair : {np.mean([len(t) for t in inliers2.values()]):.2f}")

    trajectory = {}
    for img in poses.index:
        trajectory[img] = Trajectory.to_matrix4(poses.loc[img].values.ravel())
    for img in unknown_poses:
        trajectory[img] = unknown_poses[img]

    Trajectory.write(Dataset.get_result_poses_file(out_dir), trajectory)
