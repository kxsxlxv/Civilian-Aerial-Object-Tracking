"""Section III.C: project detections and fuse by position and size.

The original merge metric and thresholds are unspecified. This reconstruction
uses angular distance, angular bounding-box diameter, and complete-link groups.
"""
from dataclasses import dataclass
import numpy as np
from .geometry import Camera, angles, direction, in_vertical_fov
from .detection import Detection


def angular_distance(a, b):
    a,b = np.asarray(a),np.asarray(b)
    return float(np.arctan2(np.linalg.norm(np.cross(a,b)), np.dot(a,b)))


@dataclass(frozen=True)
class Observation:
    camera_id: str
    pixel: tuple[float,float]
    detector: str
    direction: np.ndarray
    angular_size: float


def project(camera_id: str, camera: Camera, detection: Detection):
    d = detection
    ray = camera.ray(d.x,d.y)
    if not in_vertical_fov(angles(ray)):
        return None
    # Angular diameter proxy: corner-to-corner ray separation.
    a = camera.ray(d.x-d.width/2,d.y-d.height/2)
    b = camera.ray(d.x+d.width/2,d.y+d.height/2)
    return Observation(camera_id,(d.x,d.y),d.detector,ray,angular_distance(a,b))


@dataclass(frozen=True)
class Measurement:
    azimuth_elevation: np.ndarray
    angular_size: float
    observations: tuple[Observation,...]


def fuse(observations, *, angle_gate_rad: float, size_ratio_gate: float):
    """Fuse same-time observations; original gate/averaging rules unavailable.

    A group cannot contain two detections from the same camera and detector.
    Complete-link rule prevents transitive chains of distant detections.
    """
    if not 0 <= angle_gate_rad < np.pi/2 or size_ratio_gate < 1:
        raise ValueError("Invalid fusion gate")
    groups = []
    for o in observations:
        if o is None:
            continue
        if o.angular_size <= 0 or not np.isfinite(o.angular_size):
            raise ValueError("Invalid angular size")
        def compatible(p):
            return ((p.camera_id,p.detector)!=(o.camera_id,o.detector)
                    and angular_distance(p.direction,o.direction)<=angle_gate_rad
                    and max(p.angular_size,o.angular_size)/min(p.angular_size,o.angular_size)<=size_ratio_gate)
        eligible = [g for g in groups if all(compatible(p) for p in g)]
        if eligible:
            min(eligible,key=lambda g:max(angular_distance(p.direction,o.direction) for p in g)).append(o)
        else:
            groups.append([o])
    return [Measurement(angles(np.sum([o.direction for o in g],axis=0)),
                        float(np.mean([o.angular_size for o in g])),tuple(g)) for g in groups]
