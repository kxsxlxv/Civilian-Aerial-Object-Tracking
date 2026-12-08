# Civilian Aerial Object Tracking

An independent, offline research implementation of **Nussberger, Grabner & Van Gool (2014), Aerial Object Tracking from an Airborne Platform**, ICUAS 2014.

**Not author code, not validated on the original flight dataset, not flight-qualified.** The pipeline follows the paper's architecture but the exact published results cannot be reproduced without the original settings, data, and implementation. Parameters are explicit; choices not specified by the authors are identified below. This software is for saved data and simulation, not operational collision avoidance.

## Sources

- Nussberger et al., 2014: [original paper (PDF)](https://homes.esat.kuleuven.be/~konijn/publications/2014/2014_nussberger_aerial_object_tracking_from_an_airborne_platform.pdf), Sections III and IV, Figures 9–14, Eqs. (1)–(7).
- Nussberger, 2015: [dissertation (PDF)](https://www.research-collection.ethz.ch/bitstream/handle/20.500.11850/113116/eth-48631-02.pdf), Chapter 3 (supporting explanation; later improvements are not silently incorporated).
- Lie et al., 2005, [reference 15](https://doi.org/10.1016/j.patrec.2004.08.021): the accessible abstract describes thresholded edge maps, dynamic programming and preferences for skyline position/orientation. The exact full algorithm was not verified; our DP objective is a reconstruction.
- Saleemi & Shah, 2013, [reference 17, full text](https://www.crcv.ucf.edu/papers/Saleemi-Shah-IJCV-2013.pdf), §4.1: Harris corner extraction, SIFT descriptors, RANSAC homography. This informs registration; it does not prove that the 2014 authors used identical parameters.

## Install and test

Python 3.10+:

```sh
python -m pip install -e '.[registration]'
python -m unittest discover -s tests -v
```

OpenCV is required for the image-based horizon and registration adapters. NumPy/SciPy-only components and tests run without it (OpenCV-dependent tests are then skipped). The tests are synthetic and independently check equations, geometry, registration, filters, metric definitions and frame processing. No claimed detection distance or flight performance follows from them.

## Architecture and traceability

| Paper | Implementation | Basis / limitations |
|---|---|---|
| III.A, Eqs. (1)–(4), Fig. 10 | `horizon.horizon_pitch`, `sky_mask`, `geometry.image_rays` | Spherical Earth and calibrated rays, no terrain in initial estimate. |
| III.A, Fig. 11, Ref. 15 | `horizon.edges_from_image`, `refine_horizon` | Upward-only edge DP; exact edge/cost implementation not reported. |
| III.B; thesis §3.2.1 | `detection.close_minus_open` | Closing minus opening in sky, explicit footprint and threshold. |
| III.B; Ref. 17 §4.1 | `registration.estimate_transform`, `detection.image_difference` | Harris/SIFT/RANSAC from cited paper; warp, subtract, region thresholds and connected components. |
| III.C, Fig. 12 | `geometry.Camera`, `fusion.project`, `fusion.fuse` | Distortion-corrected pinhole bearings in NED, ±15° elevation, fusion by position and size. |
| III.D, Eqs. (5)–(6) | `ekf.AngularEKF`, `tracker.Tracker` | Four-state angular EKF, covariance gating, multi-track association, history. |
| III.D, Fig. 13 | `verification.static_object` | Pixel/sphere constancy; constant size requirement preserves growing constant-bearing candidates. |
| III.D, Fig. 14 | `verification.TerrainGrid`, `ground_clutter` | Project historical rays into a supplied DTM; check if projected points stay together. |
| III, Fig. 9 | `pipeline.OfflinePipeline` | Orchestration over synchronized frames and externally supplied calibration, altitude, position, terrain. |
| IV.A, Eq. (7) | `evaluation.encounter_metric`, `precision` | Offline metrics with independently supplied truth and speeds. Original Tables I–II not reproduced. |

## Inputs and interface

- Supply synchronized grayscale frames as `pipeline.Frame(camera_id, Camera(...), image)`. Each `Camera` contains current intrinsics, distortion and a rotation including the camera mounting plus attitude. Passing fixed attitude without the recorded IMU orientation does not compensate aircraft rotation.
- Supply `DetectorConfig`, `RegistrationConfig`, `TrackerConfig`, `StaticConfig` and `GroundConfig` explicitly. The source does not disclose their numeric values; there are no hidden operational presets. The sample values in `tests/` are **synthetic test fixtures only**.
- Instantiate `OfflinePipeline(detector_config, Tracker(tracker_config))`. Call `step(frames, time=seconds, altitude_m=..., origin_ned=..., terrain=...)` on consecutive synchronized records. Returns current tracks and per-camera registration/detection diagnostics.
- `TerrainGrid(north, east, down)` accepts a regular local metric grid with increasing axes, and an `(N,E)` array of downward coordinates, not elevations above sea level. The observer positions must be in this same local NED frame. There is no built-in conversion from GPS or ingestion of author-specific recorder formats.
- `candidate`, `coasting`, `terrain_unknown` and `verified` are research statuses, not safety assurances. `verified` means the configured checks passed, and the checks are repeated on new observations. A rejected track is removed; missing observations are marked as coasting. Missing/mixed DTM data does not silently become confirmation.

## Coordinate conventions

Pixels `(x right, y down)`; camera optical ray `(right, down, forward)`; world axes `(north, east, down)`. Positive elevation is up; azimuth is clockwise from north. Angles in radians, time in seconds, distances in meters. The shared local NED origin must be fixed across history. Detector thresholds are in the original image intensity units, including 12-bit data. Only the OpenCV edge/descriptor adapters explicitly rescale to 8 bits.

## Reconstruction choices (not settings reported by Nussberger et al.)

- Horizon: `acos(R/(R+h)) - pitch` is algebraically equivalent to Eqs. (1)–(4). The ray-based mask is geometrically equivalent; refinement is applied only when a visible single horizon crossing exists per column. Canny, bounded-step DP, transition and position penalties are our reconstruction using [15]'s available summary. At ambiguous/heavily rolled horizons, only the geometric mask is retained.
- Morphology: SciPy grayscale operations, 8-connected components, centroid and bounding box; footprint and thresholds are explicit.
- Registration: Harris → SIFT → RANSAC as documented by [17]. Descriptor ratio matching, duplicate removal and rejection gates are our choices. Registration failure is reported and the difference detector is skipped; identity is never silently substituted. Homography, bilinear interpolation and absolute residual are reconstruction choices (the 2014 paper does not disclose its sign/ghost suppression convention), so two-frame ghost detections remain possible.
- Sphere: five-coefficient radial/tangential pinhole model, angular bounding-box diagonal for size, complete-link groups and direction-vector averaging with explicit gates. Fusion grouping order and merge metric are not specified by the paper. Neither range nor physical speed of the target is inferred.
- EKF: Eq. (6) used literally in local angular coordinates, no extra cos(elevation) correction. Rate covariance is scaled with dt², azimuth wrapped and Joseph covariance update used. Initial/measurement/process noise, Mahalanobis gating, assignment via Hungarian method, motion initialization from two measurements, history length and missed-hit policy are reconstruction decisions.
- Static filter: 2014 text requires constant size when dropping a stationary track. We use angular size span and pixel/angular spans; only a camera observed throughout the window can establish pixel constancy. The 2015 thesis also mentions decreasing size; that is deliberately not substituted for the 2014 condition.
- DTM: local Cartesian grid and bilinear interpolation; bracketed sampling to find the first crossing, then spread of intersections. Step, search range and spread threshold are configurable; narrow features may be missed between samples. Full bounded nonintersection passes the terrain check; mixed/unknown/interrupted coverage is marked unknown. The source does not state these missing-data rules.
- Evaluation: CPA is the sampled minimum separation; no interpolation is assumed. TTC in IV.A is evaluated using observer truth speed and distance to the observer's CPA position; it is not estimated online from imagery.

## Remaining validation work

1. Obtain original calibration, data, exact detector parameters and/or original source, and compare the edge refinement against full text of [15].
2. Add a real synchronized data adapter (frames, GPS, IMU, DTM and independent truth) after the actual dataset format is known.
3. Evaluate first correct detection/validated track range and TTC, false-track counts and lifetimes on recorded encounters and compare with Table I and Table II. The authors report false tracks from lens flare; the 2014 method does not solve this, and we have not added later flare algorithms.
4. Check runtime, memory and numerical behavior on actual 8 MP data before making any performance claims.
