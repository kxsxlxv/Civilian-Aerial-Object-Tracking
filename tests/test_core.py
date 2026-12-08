import unittest
import numpy as np
from aerial_tracking.horizon import horizon_pitch, sky_mask, refine_horizon
from aerial_tracking.geometry import Camera, angles, direction, in_vertical_fov
from aerial_tracking.detection import close_minus_open, image_difference
from aerial_tracking.ekf import AngularEKF, transition, jacobian


class CoreTests(unittest.TestCase):
    def test_horizon_equations(self):
        r,h,p = 6371000.,1000.,.01
        dh = np.sqrt((r+h)**2-r*r)
        gamma = np.arccos(r/(r+h))
        dp = np.tan(gamma)*(r+h)
        self.assertAlmostEqual(horizon_pitch(h,r,p),np.arccos(dh/dp)-p,places=8)
        self.assertEqual(horizon_pitch(0,r,0),0)
        np.testing.assert_array_equal(sky_mask(np.array([[1,0,0],[1,0,.1]]),h,r),[True,False])

    def test_dp_only_upward(self):
        e = np.zeros((8,5)); e[2,:] = 5; e[7,:]=10
        path = refine_horizon(e,np.full(5,5),max_step=1,transition_penalty=1)
        np.testing.assert_array_equal(path,2)

    def test_morphology_both_polarities_and_sky_only(self):
        frame = np.full((20,20),100,dtype=np.uint16)
        frame[4,5]=1000; frame[5,14]=0; frame[15,5]=1000
        sky = np.indices(frame.shape)[0]<10
        _,det = close_minus_open(frame,sky,footprint=np.ones((3,3)),threshold=20)
        self.assertEqual({(d.x,d.y) for d in det},{(5.,4.),(14.,5.)})

    def test_registered_difference_and_border(self):
        old=np.zeros((12,12)); old[:,0]=1; old[3,3]=100
        current=np.zeros_like(old); current[:,1]=1; current[3,4]=100; current[8,8]=50
        current[:,0]=200
        _,det=image_difference(old,current,np.zeros_like(old,dtype=bool),old_to_current=[[1,0,1],[0,1,0],[0,0,1]],sky_threshold=10,terrain_threshold=20)
        self.assertEqual([(d.x,d.y) for d in det],[(8.,8.)])

    def test_projection(self):
        camera=Camera(np.array([[100,0,50],[0,100,40],[0,0,1]]),(0,0,0,0,0),np.array([[0,0,1],[1,0,0],[0,1,0]]))
        np.testing.assert_allclose(angles(camera.ray(50,40)),[0,0])
        np.testing.assert_allclose(angles(direction(.2,-.1)),[.2,-.1])
        self.assertTrue(in_vertical_fov([0,np.deg2rad(15)])); self.assertFalse(in_vertical_fov([0,.3]))

    def test_ekf(self):
        x=np.array([.1,.2,.4,.03]); dt=.5
        numerical=np.column_stack([(transition(x+np.eye(4)[i]*1e-6,dt)-transition(x-np.eye(4)[i]*1e-6,dt))/2e-6 for i in range(4)])
        np.testing.assert_allclose(jacobian(x,dt),numerical,atol=1e-8)
        ekf=AngularEKF([np.pi-.01,0,0,0],np.eye(4),np.eye(4)*.001,np.eye(2)*.001)
        ekf.predict(.1)
        self.assertLess(ekf.distance_squared([-np.pi+.01,0]),.001)
        ekf.update([-np.pi+.01,0]); self.assertLess(ekf.p[0,0],.01)

if __name__=='__main__':
    unittest.main()
