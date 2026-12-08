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


def image_rays(camera: Camera, shape):
    """Vectorized calibrated rays; same pinhole model as Camera.ray.

    This is an offline image adapter using OpenCV's numerical distortion
    inversion. A full grid can be expensive at the paper's 8 MP resolution.
    """
    import cv2
    h,w=shape
    if h<=0 or w<=0:
        raise ValueError("Invalid image dimensions")
    k=np.asarray(camera.matrix,dtype=float); rot=np.asarray(camera.camera_to_ned,dtype=float)
    if k.shape!=(3,3) or rot.shape!=(3,3) or not np.allclose(rot.T@rot,np.eye(3)) or not np.isclose(np.linalg.det(rot),1):
        raise ValueError("Invalid camera calibration")
    y,x=np.indices((h,w),dtype=float)
    q=np.linalg.solve(k,np.stack([x.ravel(),y.ravel(),np.ones(x.size)]))
    norm=(q[:2]/q[2]).T.reshape(-1,1,2)
    d=np.asarray(camera.distortion,dtype=float)
    criteria=(cv2.TERM_CRITERIA_COUNT+cv2.TERM_CRITERIA_EPS,30,1e-12)
    if hasattr(cv2,'undistortPointsIter'):
        undistorted=cv2.undistortPointsIter(norm,np.eye(3),d,None,None,criteria)
    else:
        undistorted=cv2.undistortPoints(norm,np.eye(3),d,criteria=criteria)
    undistorted=undistorted.reshape(-1,2)
    rays=np.column_stack([undistorted,np.ones(x.size)])@rot.T
    return (rays/np.linalg.norm(rays,axis=1,keepdims=True)).reshape(h,w,3)
