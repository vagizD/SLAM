import cv2


def get_descriptor_and_keypoints(img_path):
    img = cv2.imread(img_path, 0)
    orb = cv2.ORB_create()
    kp = orb.detect(img, None)
    kp, des = orb.compute(img, kp)
    return kp, des


def get_descriptors_and_keypoints(images, save_path=None):
    # des_path = os.path.join(save_path, 'descriptors.pickle')
    # kp_path  = os.path.join(save_path, 'keypoints.pickle')

    # if os.path.exists(des_path):
    #     descriptors = read(des_path)
    #     keypoints   = read(kp_path)
    #
    # else:
    descriptors, keypoints = {}, {}
    for image_id, image_path in images.items():
        kp, des = get_descriptor_and_keypoints(image_path)
        descriptors[image_id] = des
        keypoints[image_id]   = kp

        # if save_path is not None:
        #     os.mkdir(save_path)
        #     save(descriptors, des_path)
        #     save(keypoints, kp_path)

    return keypoints, descriptors
