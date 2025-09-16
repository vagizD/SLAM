from tools.inliers import extract_inliers


def get_tracks(support_images, inliers):
    tracks = []  # ( (img1, img2, img3), (kp1, kp2, kp3) )
    si = list(support_images.keys())
    for i in range(len(support_images)):
        for j in range(len(support_images) - 2):
                k = j + 2

                if i == j or i == k or j == k:
                    continue

                img1 = si[i]
                img2 = si[j]
                img3 = si[k]

                inliers12 = extract_inliers(img1, img2, inliers)
                inliers23 = extract_inliers(img2, img3, inliers)
                inliers13 = extract_inliers(img1, img3, inliers)
                if inliers12 is None or inliers23 is None or inliers13 is None:
                    continue

                # p1 -> p2 = pp1 -> pp2 = ppp1 -> ppp2 = p1
                for (p1, p2) in inliers12:
                    for (pp1, pp2) in inliers23:
                        if p2 != pp1:
                            continue
                        for (ppp2, ppp1) in inliers13:
                            if pp2 != ppp1 or ppp2 != p1:
                                continue
                            tracks.append(
                                ( (img1, img2, img3), (p1, pp1, ppp1) )
                            )

    return tracks
