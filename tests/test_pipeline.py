import importlib.util
import unittest
import numpy as np
from aerial_tracking.detection import Detection
from aerial_tracking.geometry import Camera, angles, direction, image_rays
from aerial_tracking.fusion import Observation, Measurement, fuse, project
from aerial_tracking.registration import RegistrationConfig, estimate_transform, RegistrationError
from aerial_tracking.verification import Sample, StaticConfig, GroundConfig, TerrainGrid, static_object, ground_clutter
from aerial_tracking.tracker import Tracker, TrackerConfig
from aerial_tracking.pipeline import DetectorConfig, Frame, OfflinePipeline
from aerial_tracking.evaluation import encounter_metric, precision

CV2=importlib.util.find_spec('cv2') is not None

def measurement(azi,ele,size=0.01,pixel=(10.,10.),camera='a'):
    o=Observation(camera,pixel,'cmo',direction(azi,ele),size)
    return Measurement(np.array([azi,ele]),size,(o,))

def sample(t,position,target,size=.01,pixel=(10.,10.)):
    az,el=angles(np.asarray(target)-position)
    return Sample(t,measurement(az,el,size,pixel),np.array(position))

def camera():
    return Camera(np.array([[100,0,50],[0,100,40],[0,0,1.]]),(0,0,0,0,0),np.array([[0,0,1.],[1,0,0],[0,1,0]]))

def tracker():
    return Tracker(TrackerConfig(np.eye(4)*.1,np.eye(4)*.01,np.eye(2)*.001,9,2,1,5,StaticConfig(2,0.1,0.001,0.1),GroundConfig(2,1,1,200)))

def registration():
    # Synthetic-test settings only; not author settings.
    return RegistrationConfig(300,.01,4,3,.04,8,.75,2,1000,.99,8,255)


class PipelineTests(unittest.TestCase):
    def test_fusion_wrap_and_size(self):
        a=measurement(np.pi-.001,0).observations[0]
        b=measurement(-np.pi+.001,0,camera='b').observations[0]
        c=measurement(-np.pi+.001,0,size=.1,camera='c').observations[0]
        m=fuse([a,b,c],angle_gate_rad=.01,size_ratio_gate=2)
        self.assertEqual(len(m),2)
        self.assertAlmostEqual(abs(m[0].azimuth_elevation[0]),np.pi)
        self.assertEqual(len(m[0].observations),2)

    def test_projection_fov(self):
        self.assertIsNotNone(project('a',camera(),Detection(50,40,2,2,4,'cmo')))
        self.assertIsNone(project('a',camera(),Detection(50,1,2,2,4,'cmo')))

    def test_static_growth_preserved(self):
        h=[Sample(i,measurement(0,0,size),np.zeros(3)) for i,size in enumerate([.01,.02])]
        c=StaticConfig(2,1,.001,.1)
        self.assertFalse(static_object(h,c))
        h[1]=Sample(1,measurement(0,0,.01),np.zeros(3))
        self.assertTrue(static_object(h,c))

    def test_terrain_projection(self):
        terrain=TerrainGrid([0,200],[-100,100],np.zeros((2,2)))
        config=GroundConfig(2,.1,1,200)
        a=sample(0,[10,0,-10],[90,0,0]); b=sample(1,[20,0,-10],[90,0,0])
        self.assertTrue(ground_clutter([a,b],terrain,config))
        b2=sample(1,[20,0,-10],[100,0,0])
        self.assertFalse(ground_clutter([a,b2],terrain,config))
        self.assertIsNone(terrain.project([10,0,-10],[0,0,-1],step_m=1,max_distance_m=100))

    def test_terrain_unknown_vs_clear(self):
        terrain=TerrainGrid([0,200],[-100,100],np.zeros((2,2)))
        cfg=GroundConfig(2,1,1,20)
        good=[sample(0,[10,0,-10],[10,0,-20]), sample(1,[20,0,-10],[20,0,-20])]
        self.assertFalse(ground_clutter(good,terrain,cfg))
        unknown=[sample(0,[199,0,-10],[300,0,-10]),sample(1,[200,0,-10],[301,0,-10])]
        self.assertIsNone(ground_clutter(unknown,terrain,cfg))

    def test_evaluation(self):
        metric=encounter_metric(0,[[0,0,0],[10,0,0],[20,0,0]],[[40,0,0],[30,0,0],[20,0,0]],[10,10,10])
        self.assertEqual(metric.distance_m,40)
        self.assertEqual(metric.time_to_cpa_s,2)
        self.assertEqual(precision(3,1),.75)
        self.assertIsNone(precision(0,0))

    def test_tracker_lifecycle(self):
        tr=tracker()
        first=tr.step([measurement(0,0)],time=0,origin_ned=[0,0,0]); tid=first[0].id
        second=tr.step([measurement(.01,0,size=.02,pixel=(12.,10.))],time=1,origin_ned=[0,0,0])
        self.assertEqual(second[0].id,tid); self.assertEqual(second[0].status,'terrain_unknown')
        self.assertEqual(tr.step([],time=2,origin_ned=[0,0,0])[0].status,'coasting')
        self.assertEqual(tr.step([],time=3,origin_ned=[0,0,0]),())

    def test_tracker_ground_rejected_and_moving_verified(self):
        terrain=TerrainGrid([0,200],[-100,100],np.zeros((2,2)))
        for stationary in [True,False]:
            tr=tracker(); a=sample(0,[10,0,-10],[90,0,0],.01)
            b=sample(1,[20,0,-10],[90 if stationary else 110,0,0],.02,(12.,10.))
            tr.step([a.measurement],time=0,origin_ned=a.origin_ned,terrain=terrain)
            out=tr.step([b.measurement],time=1,origin_ned=b.origin_ned,terrain=terrain)
            if stationary: self.assertEqual(out,())
            else: self.assertEqual(out[0].status,'verified')

    @unittest.skipUnless(CV2,'OpenCV optional dependency not installed')
    def test_registration_translation(self):
        import cv2
        rng=np.random.default_rng(42)
        frame=rng.integers(0,256,(150,180),dtype=np.uint8)
        translated=cv2.warpAffine(frame,np.float32([[1,0,7],[0,1,4]]),(180,150))
        matrix,inliers=estimate_transform(frame,translated,registration())
        result=matrix@np.array([60.,60.,1.]); result=result[:2]/result[2]
        np.testing.assert_allclose(result,[67,64],atol=1.)
        self.assertGreaterEqual(inliers,8)
        with self.assertRaises(RegistrationError): estimate_transform(np.zeros_like(frame),frame,registration())

    @unittest.skipUnless(CV2,'OpenCV optional dependency not installed')
    def test_frame_pipeline(self):
        cam=camera(); rays=image_rays(cam,(80,100))
        np.testing.assert_allclose(rays[10,20],cam.ray(20,10),atol=1e-8)
        cfg=DetectorConfig(np.ones((3,3)),30,20,30,255,30,60,2,1,.1,registration(),.01,2,6371000)
        p=OfflinePipeline(cfg,tracker()); img=np.full((80,100),100,dtype=np.uint8); img[30,50]=255
        tracks,diag=p.step([Frame('a',cam,img)],time=0,altitude_m=0,origin_ned=[0,0,-100])
        self.assertEqual(diag['a']['registration'],'first_frame')
        self.assertEqual(diag['a']['morphology_count'],1)
        self.assertEqual(len(tracks),1)
        _,diag=p.step([Frame('a',cam,img)],time=1,altitude_m=0,origin_ned=[0,0,-100])
        self.assertEqual(diag['a']['registration'],'failed')

if __name__=='__main__': unittest.main()
