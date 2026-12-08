"""Section III.D equations (5)-(6): angular constant-velocity EKF primitives."""
import numpy as np

H = np.array([[1.,0,0,0],[0,1.,0,0]])


def wrap(angle):
    return (angle+np.pi)%(2*np.pi)-np.pi


def transition(state, dt):
    """Eq. (6) deterministic part; radians, seconds, radians/second."""
    x = np.asarray(state,dtype=float)
    _,_,phi,omega = x
    updated = x + dt*np.array([np.cos(phi)*omega,np.sin(phi)*omega,0,0])
    updated[0] = wrap(updated[0]); updated[2] = wrap(updated[2])
    return updated


def jacobian(state, dt):
    _,_,phi,omega = state
    f = np.eye(4)
    f[0,2] = -dt*omega*np.sin(phi); f[0,3] = dt*np.cos(phi)
    f[1,2] = dt*omega*np.cos(phi); f[1,3] = dt*np.sin(phi)
    return f


class AngularEKF:
    """Single angular track. Q is covariance of rate noise in Eq. (6).

    P, Q and R are caller supplied: original noise/covariance values unknown.
    Standard EKF covariance propagation and Joseph update are reconstruction
    details. No range or collision prediction is inferred.
    """
    def __init__(self, state, covariance, rate_noise, measurement_noise):
        self.x = np.array(state, dtype=float, copy=True)
        self.p = np.array(covariance, dtype=float, copy=True)
        self.q = np.array(rate_noise, dtype=float, copy=True)
        self.r = np.array(measurement_noise, dtype=float, copy=True)
        if self.x.shape != (4,) or self.p.shape != (4,4) or self.q.shape != (4,4) or self.r.shape != (2,2):
            raise ValueError("Invalid EKF dimensions")
        for matrix in (self.p,self.q,self.r):
            if not np.isfinite(matrix).all() or not np.allclose(matrix,matrix.T) or np.linalg.eigvalsh(matrix).min() < -1e-12:
                raise ValueError("Covariance must be finite, symmetric, positive semidefinite")

    def predict(self, dt):
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and nonnegative")
        f = jacobian(self.x,dt)
        self.x = transition(self.x,dt)
        self.p = f @ self.p @ f.T + dt**2*self.q
        return self.x.copy()

    def innovation(self, measurement):
        z = np.asarray(measurement,dtype=float)
        if z.shape != (2,) or not np.isfinite(z).all():
            raise ValueError("Expected finite azimuth and elevation")
        residual = z-H@self.x; residual[0] = wrap(residual[0])
        return residual, H@self.p@H.T+self.r

    def distance_squared(self, measurement):
        """Covariance-dependent association gate; threshold is caller supplied."""
        residual,s = self.innovation(measurement)
        return float(residual@np.linalg.solve(s,residual))

    def update(self, measurement):
        residual,s = self.innovation(measurement)
        gain = np.linalg.solve(s,H@self.p).T
        self.x += gain@residual
        self.x[0] = wrap(self.x[0]); self.x[2] = wrap(self.x[2])
        a = np.eye(4)-gain@H
        self.p = a@self.p@a.T+gain@self.r@gain.T
        return self.x.copy()
