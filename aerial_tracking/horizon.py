"""Section III.A: spherical Earth initial horizon and constrained refinement."""
import numpy as np


def horizon_pitch(altitude_m: float, earth_radius_m: float, camera_pitch_rad: float) -> float:
    """Equations (1)-(4); stable equivalent gamma_e - psi_c, including h=0."""
    if altitude_m < 0 or earth_radius_m <= 0:
        raise ValueError("Require nonnegative altitude and positive Earth radius")
    return float(np.arccos(earth_radius_m / (earth_radius_m + altitude_m)) - camera_pitch_rad)


def sky_mask(ray_ned: np.ndarray, altitude_m: float, earth_radius_m: float) -> np.ndarray:
    """Initial spherical-Earth horizon using calibrated NED rays, not a flat line.

    Last axis of rays is (north, east, down). Positive elevation is up.
    Equivalent geometric form of III.A; ignores terrain protrusions.
    """
    rays = np.asarray(ray_ned, dtype=float)
    depression = horizon_pitch(altitude_m, earth_radius_m, 0)
    norms = np.linalg.norm(rays, axis=-1)
    if np.any(norms == 0):
        raise ValueError("Zero ray")
    return rays[..., 2] / norms < np.sin(depression)


def refine_horizon(edge_strength: np.ndarray, initial_rows: np.ndarray, *, max_step: int,
                   transition_penalty: float, position_penalty: float = 0.) -> np.ndarray:
    """Edge-based DP restricted to rows at or above initial horizon (III.A).

    Reproduction choice: maximize edge strength minus row-jump penalty.
    Caller supplies edge map, step bound and penalties; paper does not specify these.
    The optional position penalty favors the initial estimate, as inspired by [15].
    Coordinates are zero-based, rows increase down. Requires visible horizon.
    """
    edge = np.asarray(edge_strength, dtype=float)
    limits = np.asarray(initial_rows, dtype=int)
    if edge.ndim != 2 or limits.shape != (edge.shape[1],) or not edge.size:
        raise ValueError("Expected nonempty HxW edges and W initial rows")
    h, w = edge.shape
    if np.any((limits < 0) | (limits >= h)) or max_step < 0 or transition_penalty < 0 or position_penalty < 0:
        raise ValueError("Invalid horizon or DP parameters")
    costs = np.full(h, -np.inf)
    costs[:limits[0]+1] = edge[:limits[0]+1, 0] - position_penalty*(limits[0]-np.arange(limits[0]+1))
    parent = np.full((h, w), -1, dtype=int)
    for x in range(1, w):
        nxt = np.full(h, -np.inf)
        for y in range(limits[x]+1):
            candidates = np.arange(max(0, y-max_step), min(h, y+max_step+1))
            score = costs[candidates] - transition_penalty * np.abs(candidates-y)
            k = len(score)-1-int(np.argmax(score[::-1]))
            nxt[y] = score[k] + edge[y, x] - position_penalty*(limits[x]-y)
            parent[y, x] = candidates[k]
        costs = nxt
    if not np.isfinite(costs).any():
        raise ValueError("No feasible horizon path")
    path = np.empty(w, dtype=int)
    path[-1] = h-1-int(np.argmax(costs[::-1]))
    for x in range(w-1, 0, -1):
        path[x-1] = parent[path[x], x]
    return path


def edges_from_image(image, *, intensity_max, low_threshold, high_threshold):
    """Binary edge map for the DP refinement; Lie et al. (2005) use edges
    and thresholding. Canny and its thresholds are reconstruction choices.
    Only this adapter rescales to 8 bits, not the detection input.
    """
    import cv2
    frame=np.asarray(image,dtype=float)
    if frame.ndim!=2 or not frame.size or not np.isfinite(frame).all() or intensity_max<=0 or not 0<=low_threshold<=high_threshold:
        raise ValueError("Invalid image/edge parameters")
    converted=np.rint(np.clip(frame/intensity_max,0,1)*255).astype(np.uint8)
    return (cv2.Canny(converted,low_threshold,high_threshold)>0).astype(float)
