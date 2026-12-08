"""Section III.C: calibrated pixel rays on the attitude-independent NED sphere."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import root


@dataclass(frozen=True)
class Camera:
    # Intrinsics map normalized (right, down) to pixels; optical axis forward.
    matrix: np.ndarray
    distortion: tuple[float, float, float, float, float]  # k1,k2,p1,p2,k3
    camera_to_ned: np.ndarray  # includes extrinsic mounting and current IMU attitude

    def ray(self, u: float, v: float):
        """Invert radial/tangential pinhole distortion and rotate into NED.

        Five-coefficient polynomial is an explicit standard calibration model;
        paper describes distortion correction but not its exact parameterization.
        """
        k = np.asarray(self.matrix, dtype=float)
        rot = np.asarray(self.camera_to_ned, dtype=float)
        if k.shape != (3, 3) or rot.shape != (3, 3) or not np.allclose(rot.T @ rot, np.eye(3)) or not np.isclose(np.linalg.det(rot), 1):
            raise ValueError("Expected camera intrinsics and proper rotation")
        q = np.linalg.solve(k, [u, v, 1.0]); target = q[:2]/q[2]
        k1,k2,p1,p2,k3 = self.distortion
        def residual(z):
            x,y = z; r2 = x*x+y*y
            radial = 1+k1*r2+k2*r2*r2+k3*r2*r2*r2
            return np.array([x*radial+2*p1*x*y+p2*(r2+2*x*x), y*radial+p1*(r2+2*y*y)+2*p2*x*y])-target
        fit = root(residual, target)
        if not fit.success or np.linalg.norm(residual(fit.x)) > 1e-7:
            raise ValueError("Unable to invert camera distortion")
        ray = rot @ np.r_[fit.x, 1.0]
        return ray/np.linalg.norm(ray)


def angles(ray_ned):
    n,e,d = np.asarray(ray_ned, dtype=float)
    if n == e == d == 0:
        raise ValueError("Zero ray")
    return np.array([np.arctan2(e,n), np.arctan2(-d,np.hypot(n,e))])


def direction(azimuth, elevation):
    return np.array([np.cos(elevation)*np.cos(azimuth), np.cos(elevation)*np.sin(azimuth), -np.sin(elevation)])


def in_vertical_fov(azimuth_elevation):
    """III.C: vertical field of view restricted to +/-15 degrees."""
    return abs(azimuth_elevation[1]) <= np.deg2rad(15)
