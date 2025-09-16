import numpy as np
import cv2


def quaternion_to_rotation_matrix(quaternion):
    """
    Method generates rotation matrix 3x3 from the unit quaternion.

    :param quaternion: tuple consisting of (qx,qy,qz,qw).
    :return: 3x3 rotation matrix.
    """
    q = np.array(quaternion, dtype=np.float64, copy=True)
    nq = np.dot(q, q)
    eps = np.finfo(float).eps * 4.0
    assert nq > eps
    q *= np.sqrt(2.0 / nq)
    q = np.outer(q, q)
    return np.array((
        (1.0 - q[1, 1] - q[2, 2], q[0, 1] - q[2, 3], q[0, 2] + q[1, 3]),
        (q[0, 1] + q[2, 3], 1.0 - q[0, 0] - q[2, 2], q[1, 2] - q[0, 3]),
        (q[0, 2] - q[1, 3], q[1, 2] + q[0, 3], 1.0 - q[0, 0] - q[1, 1])
    ), dtype=np.float64)


def get_intrinsics_matrix(intrinsics):
    f_x, f_y, c_x, c_y = intrinsics
    K = np.array([
        [f_x,   0, c_x],
        [  0, f_y, c_y],
        [  0,   0,   1]
    ])
    return K


def get_projection_matrix(img, poses, K):
    translation = poses.loc[img, :].values[:3].reshape((1, -1))
    quaternion  = poses.loc[img, :].values[3:]

    rotation = np.linalg.inv(quaternion_to_rotation_matrix(quaternion))
    rodrigues, _ = cv2.Rodrigues(rotation)
    translation  = -1.0 * np.matmul(rotation, translation.T)

    projection_matrix = np.matmul(
        K, np.concatenate((rotation, translation), axis=1)
    )
    return projection_matrix, rodrigues, translation
