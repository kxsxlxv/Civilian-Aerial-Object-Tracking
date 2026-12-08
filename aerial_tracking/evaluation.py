"""Offline evaluation definitions in Section IV.A, not a collision predictor."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class EncounterMetric:
    distance_m: float
    time_to_cpa_s: float


def encounter_metric(index, own_positions, traffic_positions, own_speeds):
    """Paper IV.A: ground-truth distance and constant-speed time to observed CPA.

    All positions must share a Cartesian meter-based coordinate frame and be
    synchronized. CPA is the sample of minimum separation; no interpolation
    or estimation from the bearing-only tracking output is claimed.
    """
    own,traffic,speed=map(lambda a:np.asarray(a,dtype=float),(own_positions,traffic_positions,own_speeds))
    if own.ndim!=2 or own.shape[1]!=3 or traffic.shape!=own.shape or speed.shape!=(len(own),) or not len(own) or not np.isfinite(own).all() or not np.isfinite(traffic).all() or not np.isfinite(speed).all():
        raise ValueError("Require synchronized finite 3D positions and speeds")
    if not 0<=index<len(own) or speed[index]<=0:
        raise ValueError("Invalid measurement index or speed")
    distance=np.linalg.norm(own-traffic,axis=1)
    cpa=int(np.argmin(distance))
    if index>cpa:
        raise ValueError("Evaluation index is after CPA")
    return EncounterMetric(float(distance[index]),float(np.linalg.norm(own[index]-own[cpa])/speed[index]))


def precision(correct_tracks, false_tracks):
    """Equation (7), undefined when no tracks exist."""
    if min(correct_tracks,false_tracks)<0:
        raise ValueError("Track counts must be nonnegative")
    total=correct_tracks+false_tracks
    return correct_tracks/total if total else None
