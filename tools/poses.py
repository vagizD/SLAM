import numpy as np
import cv2


def get_poses(unknown_images, image2scene, inliers2, keypoints_filt, K):
    poses = {}

    for img in unknown_images:
        img_inliers = [k for k in inliers2 if k[1] == img]  # get inliers for unknown image

        scene_pts   = []
        unknown_pts = []
        for pair in img_inliers:
            inliers = inliers2[pair]
            support_img = pair[0]
            support_kp_all  = keypoints_filt[support_img]
            support_kp_idx  = [inlier[0] for inlier in inliers]
            support_kp      = [support_kp_all[i] for i in support_kp_idx]

            unknown_kp_all  = keypoints_filt[img]
            unknown_kp_idx  = [inlier[1] for inlier in inliers]
            unknown_kp      = [unknown_kp_all[i] for i in unknown_kp_idx]

            scene_pt   = [image2scene[support_img][np.array(pt.pt).tobytes()] for pt in support_kp]
            unknown_pt = [np.array(pt.pt) for pt in unknown_kp]
            scene_pts.extend(scene_pt)
            unknown_pts.extend(unknown_pt)

        objectPoints = np.array(scene_pts)
        imagePoints  = np.array(unknown_pts)

        try:
            _, rvec, tvec, _ = cv2.solvePnPRansac(objectPoints, imagePoints, K, None)
        except Exception as e:
            print(objectPoints.shape)
            print(imagePoints.shape)
            raise e

        rotation, _ = cv2.Rodrigues(rvec)
        rotation = np.linalg.inv(rotation)

        translation = -1.0 * np.matmul(rotation, tvec.reshape(1, -1).T)

        tm = np.zeros((4, 4), dtype=np.float32)
        tm[:3, :3] = rotation
        tm[:3, 3] = translation.ravel()
        tm[3, 3] = 1

        poses[img] = tm
    return poses
