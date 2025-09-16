import numpy as np
import cv2


def get_inliers(support_images, keypoints, descriptors):
    inliers = {}
    si = list(support_images.keys())
    for i, id1 in enumerate(si):
        for id2 in si[i + 1:]:
            ip = get_inliers_pair(
                keypoints[id1], keypoints[id2],
                descriptors[id1], descriptors[id2]
            )
            if ip is not None:
                inliers[(id1, id2)] = ip
    return inliers


def get_inliers_pair(kp1, kp2, des1, des2, matcher="bf"):
    # FlannMatcher
    if matcher == "flann":
        FLANN_INDEX_LSH = 6
        index_params = dict(algorithm=FLANN_INDEX_LSH,
                            table_number=12,
                            key_size=20,
                            multi_probe_level=2)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        matches = flann.knnMatch(des1, des2, k=2)
        matches = [m for m in matches if len(m) == 2]

    # BFMatcher
    elif matcher == "bf":
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        matches = bf.knnMatch(des1, des2, k=2)

    else:
        raise RuntimeError(f"Provided matcher is not implemented: {matcher}.")

    inliers = []  # (queryIdx, trainIdx)
    pts1    = []
    pts2    = []

    # ratio test as per Lowe's paper
    for i, (m, n) in enumerate(matches):  # pt1 - best match, pt2 - second best match
        if m.distance < 0.75 * n.distance:
            inliers.append((m.queryIdx, m.trainIdx))
            # inliers.append((m.queryIdx, m.trainIdx, m.distance))
            # inliers.append((kp1[m.queryIdx], kp2[m.trainIdx], m.distance))
            pts2.append(kp2[m.trainIdx].pt)
            pts1.append(kp1[m.queryIdx].pt)

    if len(inliers) < 8:
        return None

    # filter using RANSAC and fundamental matrix
    pts1 = np.int32(pts1)
    pts2 = np.int32(pts2)
    F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC)

    if len(inliers) == 0:
        raise ValueError
    inliers = np.array(inliers)[mask.ravel() == 1]

    return inliers


def get_inliers2(support_images, unknown_images, keypoints_filt, descriptors_filt):
    inliers = {}
    si = list(support_images.keys())
    ui = list(unknown_images.keys())

    for id1 in si:
        for id2 in ui:
            ip = get_inliers_pair(
                keypoints_filt[id1], keypoints_filt[id2],
                descriptors_filt[id1], descriptors_filt[id2]
            )
            if ip is not None:
                inliers[(id1, id2)] = ip
    return inliers



def extract_inliers(img1, img2, inliers):
    if img1 < img2:
        return inliers.get((img1, img2), None)
    x = inliers.get((img2, img1), None)
    if x is not None:
        x = [(p[1], p[0]) for p in x]
    return x
