"""Offline synchronized-frame processing, following paper Fig. 9.

No autopilot integration or operational claims. Calibration, timestamps,
terrain and all tunable settings are supplied by the experimenter.
"""
from dataclasses import dataclass
import numpy as np
from .geometry import Camera, image_rays
from .horizon import sky_mask, edges_from_image, refine_horizon
from .registration import RegistrationConfig, RegistrationError, estimate_transform
from .detection import close_minus_open, image_difference
from .fusion import project, fuse


@dataclass(frozen=True)
class Frame:
    camera_id: str
    camera: Camera
    image: np.ndarray


@dataclass(frozen=True)
class DetectorConfig:
    footprint: np.ndarray
    morphology_threshold: float
    sky_threshold: float
    terrain_threshold: float
    edge_intensity_max: float
    edge_low: float
    edge_high: float
    horizon_max_step: int
    horizon_transition_penalty: float
    horizon_position_penalty: float
    registration: RegistrationConfig
    fusion_angle_rad: float
    fusion_size_ratio: float
    earth_radius_m: float


class OfflinePipeline:
    def __init__(self, config, tracker):
        self.config=config
        self.tracker=tracker
        self.previous={}

    def step(self, frames, *, time, altitude_m, origin_ned, terrain=None):
        c=self.config
        frames=list(frames)
        if len({f.camera_id for f in frames})!=len(frames):
            raise ValueError("Provide at most one synchronized frame per camera")
        observations=[]; diagnostic={}; new_previous={}
        for f in frames:
            image=np.asarray(f.image)
            if image.ndim!=2:
                raise ValueError("Expected grayscale frame")
            sky=sky_mask(image_rays(f.camera,image.shape),altitude_m,c.earth_radius_m)
            # DP assumes a single top-to-bottom skyline crossing per column.
            # Do not fake a skyline when a column is entirely sky/terrain or
            # the camera is heavily rolled. Retain the geometric mask then.
            refinable=(image.shape[0]>1 and np.all(sky[0]) and np.all(~sky[-1])
                       and not np.any(~sky[:-1]&sky[1:]))
            if refinable:
                initial=np.sum(sky,axis=0).astype(int)
                edges=edges_from_image(image,intensity_max=c.edge_intensity_max,low_threshold=c.edge_low,high_threshold=c.edge_high)
                rows=refine_horizon(edges,initial,max_step=c.horizon_max_step,transition_penalty=c.horizon_transition_penalty,position_penalty=c.horizon_position_penalty)
                sky=np.arange(image.shape[0])[:,None]<rows
            _,det=close_minus_open(image,sky,footprint=c.footprint,threshold=c.morphology_threshold)
            info={'horizon_refined':bool(refinable),'registration':'first_frame','morphology_count':len(det),'difference_count':0}
            if f.camera_id in self.previous:
                try:
                    old=self.previous[f.camera_id]
                    transform,inliers=estimate_transform(old,image,c.registration)
                    _,diff=image_difference(old,image,sky,old_to_current=transform,sky_threshold=c.sky_threshold,terrain_threshold=c.terrain_threshold)
                    det+=diff; info.update(registration='ok',inliers=inliers,difference_count=len(diff))
                except RegistrationError as exc:
                    # No identity fallback: skip this detector and report the gap.
                    info.update(registration='failed',reason=str(exc))
            observations.extend(project(f.camera_id,f.camera,d) for d in det)
            new_previous[f.camera_id]=image.copy(); diagnostic[f.camera_id]=info
        measurements=fuse(observations,angle_gate_rad=c.fusion_angle_rad,size_ratio_gate=c.fusion_size_ratio)
        tracks=self.tracker.step(measurements,time=time,origin_ned=origin_ned,terrain=terrain)
        self.previous=new_previous
        return tracks,diagnostic
