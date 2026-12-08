"""Image alignment, III.B. Reference [17], Saleemi & Shah (2013), §4.1.

Reference [17] specifies Harris corners, SIFT descriptors and RANSAC
homography. Nussberger et al. do not state their exact implementation or
parameters. The OpenCV adapter below is a reference-informed reconstruction.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RegistrationConfig:
    max_corners: int
    quality_level: float
    min_distance_px: float
    block_size: int
    harris_k: float
    sift_keypoint_size_px: float
    ratio_threshold: float
    ransac_threshold_px: float
    ransac_iterations: int
    ransac_confidence: float
    min_inliers: int
    intensity_max: float


class RegistrationError(RuntimeError):
    """No reliable registration; do not silently substitute identity."""


def estimate_transform(previous, current, config: RegistrationConfig):
    """Return previous→current homography and number of inlier matches.

    Matching uses a nearest-neighbour ratio test, an explicit reconstruction
    choice. Only descriptor inputs are rescaled to 8-bit as required by SIFT;
    original frames remain untouched for the differencing detector.
    """
    import cv2
    c = config
    if not (c.max_corners >= c.min_inliers >= 4 and 0 < c.quality_level <= 1
            and c.min_distance_px >= 0 and c.block_size >= 2 and c.harris_k > 0
            and c.sift_keypoint_size_px > 0 and 0 < c.ratio_threshold < 1
            and c.ransac_threshold_px > 0 and c.ransac_iterations > 0
            and 0 < c.ransac_confidence < 1 and c.intensity_max > 0):
        raise ValueError("Invalid explicit registration parameters")
    def features(image):
        image = np.asarray(image, dtype=float)
        if image.ndim != 2 or not image.size or not np.isfinite(image).all():
            raise ValueError("Expected finite grayscale image")
        converted = np.rint(np.clip(image / c.intensity_max, 0, 1)*255).astype(np.uint8)
        points = cv2.goodFeaturesToTrack(converted, c.max_corners, c.quality_level,
                                        c.min_distance_px, blockSize=c.block_size,
                                        useHarrisDetector=True, k=c.harris_k)
        if points is None:
            raise RegistrationError("No Harris corners")
        keypoints = [cv2.KeyPoint(float(x),float(y),c.sift_keypoint_size_px) for x,y in points.reshape(-1,2)]
        kp, desc = cv2.SIFT_create().compute(converted,keypoints)
        if desc is None or len(kp) < 4:
            raise RegistrationError("Insufficient SIFT descriptors")
        return kp,desc
    a, da = features(previous)
    b, db = features(current)
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    matches = [pair[0] for pair in pairs if len(pair)==2 and pair[0].distance < c.ratio_threshold*pair[1].distance]
    # Keep one match per destination feature.
    unique = {}
    for m in sorted(matches,key=lambda m:m.distance):
        unique.setdefault(m.trainIdx,m)
    matches = list(unique.values())
    if len(matches) < c.min_inliers:
        raise RegistrationError("Insufficient unique matches")
    src = np.array([a[m.queryIdx].pt for m in matches])
    dst = np.array([b[m.trainIdx].pt for m in matches])
    matrix, mask = cv2.findHomography(src,dst,cv2.RANSAC,c.ransac_threshold_px,
                                     maxIters=c.ransac_iterations,confidence=c.ransac_confidence)
    inliers = 0 if mask is None else int(mask.sum())
    if matrix is None or inliers < c.min_inliers or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix)<3:
        raise RegistrationError("Homography rejected")
    return matrix,inliers
