"""III.D verification: static-object and ground-clutter geometric evidence.

Thresholds, history length and terrain intersection method are reconstruction
choices, not numerical settings reported by the authors.
"""
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq
from .fusion import Measurement, angular_distance
from .geometry import direction


@dataclass(frozen=True)
class Sample:
    time: float
    measurement: Measurement
    origin_ned: np.ndarray  # common local tangent frame, meters


@dataclass(frozen=True)
class StaticConfig:
    min_samples: int
    pixel_span_px: float
    angular_span_rad: float
    relative_size_span: float


def _diameter(points, distance):
    return max((distance(a,b) for i,a in enumerate(points) for b in points[i+1:]), default=0.)


def static_object(history, config: StaticConfig):
    """III.D: reject stationary image/sphere tracks only when size is constant.

    Returns None for insufficient history. Constancy uses explicit span gates.
    Only a camera present throughout the window can establish pixel constancy.
    Size is angular, to remain comparable between cameras. Unlike 2015 thesis,
    we use the 2014 wording (constant size, not decreasing size).
    """
    c = config
    if c.min_samples < 2 or min(c.pixel_span_px,c.angular_span_rad,c.relative_size_span)<0:
        raise ValueError("Invalid static filter settings")
    if len(history)<c.min_samples:
        return None
    history = history[-c.min_samples:]
    sizes = [s.measurement.angular_size for s in history]
    if min(sizes)<=0 or (max(sizes)-min(sizes))/min(sizes)>c.relative_size_span:
        return False
    rays = [direction(*s.measurement.azimuth_elevation) for s in history]
    stationary_world = _diameter(rays,angular_distance)<=c.angular_span_rad
    per_frame = []
    for s in history:
        pixels = {}
        for o in s.measurement.observations:
            pixels.setdefault(o.camera_id,[]).append(o.pixel)
        per_frame.append({k:np.mean(v,axis=0) for k,v in pixels.items()})
    common = set.intersection(*(set(f) for f in per_frame))
    stationary_pixel = any(_diameter([f[k] for f in per_frame],lambda a,b: np.linalg.norm(a-b))<=c.pixel_span_px for k in common)
    return bool(stationary_world or stationary_pixel)


@dataclass(frozen=True)
class GroundConfig:
    min_samples: int
    projection_span_m: float
    ray_step_m: float
    max_ray_distance_m: float


class TerrainGrid:
    """DTM grid in a shared local NED frame. Values are down coordinates, meters.

    Bilinear grid interpolation and sampled/bracketed ray intersection are
    reconstruction choices. Unknown/out-of-bounds cells are not flat ground.
    """
    def __init__(self, north, east, down):
        north,east,down = map(lambda v:np.asarray(v,dtype=float),(north,east,down))
        if north.ndim != 1 or east.ndim != 1 or min(len(north),len(east))<2 or down.shape != (len(north),len(east)) or not (np.all(np.diff(north)>0) and np.all(np.diff(east)>0)):
            raise ValueError("Expected increasing axes and a matching DTM grid")
        self.interp = RegularGridInterpolator((north,east),down,bounds_error=False,fill_value=np.nan)

    def project(self, origin, ray, *, step_m, max_distance_m):
        """Return the terrain intersection or None; see trace for provenance."""
        return self.trace(origin,ray,step_m=step_m,max_distance_m=max_distance_m)[1]

    def trace(self, origin, ray, *, step_m, max_distance_m):
        """Return (hit/clear/unknown, point). Clear is bounded by the supplied range."""
        origin,ray = np.asarray(origin,dtype=float),np.asarray(ray,dtype=float)
        if origin.shape!=(3,) or ray.shape!=(3,) or not np.isfinite(origin).all() or not np.isfinite(ray).all() or not np.isfinite([step_m,max_distance_m]).all() or step_m<=0 or max_distance_m<=0 or np.linalg.norm(ray)==0:
            raise ValueError("Invalid projection ray")
        ray = ray/np.linalg.norm(ray)
        def clearance(t):
            p=origin+t*ray
            return float(self.interp(p[:2][None,:])[0]-p[2])
        last=clearance(0.)
        if not np.isfinite(last) or last<=0:
            return "unknown",None
        t=0.
        while t<max_distance_m:
            nxt=min(max_distance_m,t+step_m)
            v=clearance(nxt)
            if not np.isfinite(v):
                return "unknown",None
            if v<=0:
                hit=brentq(clearance,t,nxt)
                return "hit",origin+hit*ray
            t,last=nxt,v
        return "clear",None


def ground_clutter(history, terrain: TerrainGrid, config: GroundConfig):
    """III.D / Fig.14: test if successive terrain projections stay together.

    None means insufficient evidence or unavailable terrain. All fully
    sampled, nonintersecting rays pass this bounded check (not applicable);
    the paper does not disclose behavior for missing/mixed intersections.
    """
    c=config
    if c.min_samples<2 or c.projection_span_m<0 or c.ray_step_m<=0 or c.max_ray_distance_m<=0:
        raise ValueError("Invalid ground filter settings")
    if len(history)<c.min_samples:
        return None
    traces=[terrain.trace(s.origin_ned,direction(*s.measurement.azimuth_elevation),step_m=c.ray_step_m,max_distance_m=c.max_ray_distance_m) for s in history[-c.min_samples:]]
    if all(status=='clear' for status,_ in traces):
        return False
    if not all(status=='hit' for status,_ in traces):
        return None
    hits=[point for _,point in traces]
    return bool(_diameter(hits,lambda a,b:np.linalg.norm(a-b))<=c.projection_span_m)
