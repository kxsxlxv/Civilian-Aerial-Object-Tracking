"""III.D: covariance-gated multi-track research implementation.

Assignment, initial covariances, confirmation and deletion rules were not
specified in the 2014 paper. Explicit policies below are reconstruction choices.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment
from .ekf import AngularEKF, wrap
from .verification import Sample, StaticConfig, GroundConfig, static_object, ground_clutter


@dataclass(frozen=True)
class TrackerConfig:
    initial_covariance: np.ndarray
    rate_noise: np.ndarray
    measurement_noise: np.ndarray
    gate_squared: float
    min_hits: int
    max_misses: int
    history_limit: int
    static: StaticConfig
    ground: GroundConfig


@dataclass
class Track:
    id: int
    filter: AngularEKF
    history: list[Sample] = field(default_factory=list)
    misses: int = 0
    hits: int = 0
    status: str = 'candidate'
    ground_evidence: str = 'unknown'


class Tracker:
    def __init__(self, config: TrackerConfig):
        if (config.gate_squared<=0 or config.min_hits<2 or config.max_misses<0 or
                config.history_limit<max(config.min_hits,config.static.min_samples,config.ground.min_samples)):
            raise ValueError("Invalid explicit tracking parameters")
        self.config=config
        self.tracks=[]
        self.next_id=1
        self.time=None

    def step(self, measurements, *, time, origin_ned, terrain=None):
        """One synchronized observation time. Return current candidates/tracks.

        `verified` requires static check and a passed bounded terrain check;
        `terrain_unknown` is never represented as full verification. A prediction
        with no current match is explicitly `coasting`, not a fresh verified hit.
        """
        c=self.config
        origin=np.asarray(origin_ned,dtype=float)
        if origin.shape!=(3,) or not np.isfinite(origin).all() or not np.isfinite(time) or (self.time is not None and time<=self.time):
            raise ValueError("Require finite origin and increasing timestamps")
        measurements=list(measurements)
        if self.time is not None:
            for t in self.tracks:
                t.filter.predict(time-self.time)
        self.time=time
        n,m=len(self.tracks),len(measurements)
        assigned_tracks=set(); assigned_measurements=set()
        if n and m:
            # Dummy columns allow unmatched tracks. Costs outside gate are worse
            # than not matching; gate is on predicted angular covariance.
            cost=np.full((n,m+n),(n+1)*c.gate_squared+1.)
            dummy=(n+1)*c.gate_squared
            for i,t in enumerate(self.tracks):
                cost[i,m+i]=dummy
                for j,z in enumerate(measurements):
                    d=t.filter.distance_squared(z.azimuth_elevation)
                    if d<=c.gate_squared:
                        cost[i,j]=d
            rows,cols=linear_sum_assignment(cost)
            for i,j in zip(rows,cols):
                if j>=m or cost[i,j]>c.gate_squared:
                    continue
                t=self.tracks[i]; z=measurements[j]
                t.filter.update(z.azimuth_elevation)
                # Initial zero-speed angular heading is unobservable. Derive
                # first motion estimate from two matched observations instead.
                if t.hits==1:
                    a=t.history[-1]; delta=z.azimuth_elevation-a.measurement.azimuth_elevation
                    delta[0]=wrap(delta[0]); elapsed=time-a.time
                    t.filter.x[2]=np.arctan2(delta[1],delta[0]); t.filter.x[3]=np.linalg.norm(delta)/elapsed
                self._record(t,z,time,origin,terrain)
                assigned_tracks.add(i); assigned_measurements.add(j)
        for i,t in enumerate(self.tracks):
            if i not in assigned_tracks:
                t.misses+=1; t.status='coasting'
        self.tracks=[t for t in self.tracks if t.status!='rejected' and t.misses<=c.max_misses]
        for j,z in enumerate(measurements):
            if j in assigned_measurements:
                continue
            ekf=AngularEKF([*z.azimuth_elevation,0.,0.],c.initial_covariance,c.rate_noise,c.measurement_noise)
            t=Track(self.next_id,ekf); self.next_id+=1
            self._record(t,z,time,origin,terrain)
            self.tracks.append(t)
        return tuple(self.tracks)

    def _record(self,t,z,time,origin,terrain):
        c=self.config
        t.history.append(Sample(time,z,origin.copy())); t.history=t.history[-c.history_limit:]
        t.hits+=1; t.misses=0
        static=static_object(t.history,c.static)
        ground=None if terrain is None else ground_clutter(t.history,terrain,c.ground)
        t.ground_evidence='unknown' if ground is None else ('stationary' if ground else 'passed')
        if static is True or ground is True:
            t.status='rejected'
        elif t.hits<c.min_hits or static is None:
            t.status='candidate'
        else:
            t.status='verified' if ground is False else 'terrain_unknown'
