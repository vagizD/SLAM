import numpy as np
import cv2
from collections import defaultdict


def get_triangulation(tracks, projection_matrices, keypoints, K):
    scene_points = {}  # track <--> 3D point
    image2scene = defaultdict(lambda: {})

    # for each track, solve OLS and get 3D point
    image2inliers = defaultdict(lambda: set())
    for track in tracks:
        ( (img1, img2, img3), (kp1, kp2, kp3) ) = track
        pm1 = projection_matrices[img1]  # (projection_matrix, rodrigues_matrix, translation)
        pm2 = projection_matrices[img2]
        pm3 = projection_matrices[img3]

        pt1 = keypoints[img1][kp1]  # cv2.KeyPoint
        pt2 = keypoints[img2][kp2]
        pt3 = keypoints[img3][kp3]

        # build matrix equation
        n = 3
        A = np.zeros((2 * n, 4))
        points = [pt1, pt2, pt3]
        pms    = [pm1, pm2, pm3]

        for i in range(n):
            pt = points[i].pt
            pm = pms[i][0]

            u, v = pt
            A[    2 * i, :] = u * pm[2, :] - pm[0, :]
            A[2 * i + 1, :] = v * pm[2, :] - pm[1, :]

        # convert AX = 0 to OLS task
        A13 = A[:, :3]
        A4  = A[:, 3:4]
        pt_3D = - np.linalg.inv(A13.T @ A13) @ A13.T @ A4  # X, 3 coords
        # pt_4D = np.concatenate((pt_3D, [[1]]))
        # pt_3D = pt_3D.flatten() / pt_3D[3]  # now in homogeneous coordinates

        # reproject back to images
        is_good = True
        for i in range(n):
            pt = points[i].pt
            rodrigues = pms[i][1]
            translation = pms[i][2]
            reprojection, _ = cv2.projectPoints(
                pt_3D[0:3].T,
                rodrigues,
                translation,
                K,
                None
            )
            error = np.linalg.norm(pt - reprojection)
            if error > 7:
                is_good = False
                break

        if is_good:
            image2inliers[img1].add(kp1)
            image2inliers[img2].add(kp2)
            image2inliers[img3].add(kp3)

            image2scene[img1][np.array(pt1.pt).tobytes()] = pt_3D
            image2scene[img2][np.array(pt2.pt).tobytes()] = pt_3D
            image2scene[img3][np.array(pt3.pt).tobytes()] = pt_3D

            scene_points[track] = pt_3D

    return scene_points, image2inliers, image2scene
