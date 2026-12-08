"""Section III.B: morphology and registered frame difference."""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class Detection:
    x: float
    y: float
    width: int
    height: int
    area: int
    detector: str


def _image(frame):
    image = np.asarray(frame, dtype=float)
    if image.ndim != 2 or not image.size or not np.isfinite(image).all():
        raise ValueError("Expected finite, nonempty grayscale image")
    return image


def components(mask, detector):
    # 8-connectivity is a reproduction choice, not a reported paper parameter.
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    result = []
    for k, region in enumerate(ndimage.find_objects(labels), 1):
        ys, xs = region
        y, x = np.nonzero(labels[region] == k)
        result.append(Detection(float(x.mean()+xs.start), float(y.mean()+ys.start),
                                xs.stop-xs.start, ys.stop-ys.start, len(x), detector))
    return result


def close_minus_open(frame, sky, *, footprint, threshold):
    """III.B; grayscale closing minus opening, threshold only in sky."""
    image = _image(frame)
    sky = np.asarray(sky, dtype=bool)
    footprint = np.asarray(footprint, dtype=bool)
    if sky.shape != image.shape or footprint.ndim != 2 or not footprint.any():
        raise ValueError("Invalid mask or structuring element")
    if threshold < 0:
        raise ValueError("Threshold must be nonnegative")
    response = ndimage.grey_closing(image, footprint=footprint) - ndimage.grey_opening(image, footprint=footprint)
    return response, components((response > threshold) & sky, "cmo")


def image_difference(previous, current, sky, *, old_to_current, sky_threshold, terrain_threshold):
    """III.B: warp old frame, subtract, binarize by region, label components.

    Explicit interface for a registration matrix from matched keypoints. A 3x3
    homography, bilinear interpolation and absolute residual are reproduction
    choices; original keypoint matcher/transform family are not disclosed.
    Invalid warped pixels are excluded, never interpreted as foreground.
    """
    old, new = _image(previous), _image(current)
    sky = np.asarray(sky, dtype=bool)
    matrix = np.asarray(old_to_current, dtype=float)
    if sky.shape != new.shape or matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Invalid mask or transform")
    if min(sky_threshold, terrain_threshold) < 0:
        raise ValueError("Thresholds must be nonnegative")
    y, x = np.indices(new.shape, dtype=float)
    pix = np.linalg.inv(matrix) @ np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
    with np.errstate(divide='ignore', invalid='ignore'):
        u, v = (pix[:2] / pix[2]).reshape(2, *new.shape)
    valid = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (v >= 0) & (u <= old.shape[1]-1) & (v <= old.shape[0]-1)
    warped = ndimage.map_coordinates(old, [np.where(valid, v, 0), np.where(valid, u, 0)], order=1)
    response = np.where(valid, np.abs(new-warped), 0)
    mask = valid & (response > np.where(sky, sky_threshold, terrain_threshold))
    return response, components(mask, "difference")
