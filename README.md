# Civilian Aerial Object Tracking

Research reproduction of **Nussberger, Grabner & Van Gool (2014), Aerial Object Tracking from an Airborne Platform**, ICUAS 2014.

- [Original paper (PDF)](https://homes.esat.kuleuven.be/~konijn/publications/2014/2014_nussberger_aerial_object_tracking_from_an_airborne_platform.pdf)
- [Nussberger's dissertation, 2015 (PDF)](https://www.research-collection.ethz.ch/bitstream/handle/20.500.11850/113116/eth-48631-02.pdf), chapter 3.

**Status: first research implementation, not author code, not a complete tracker, not flight-qualified.** No experimental data from the authors is included. The paper does not specify all implementation details, so parameters are supplied explicitly and reconstruction choices are labeled. No performance/detection-range claims are made from synthetic tests.

## Install and test

Python 3.10+, NumPy and SciPy:

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Paper traceability

| Paper | Implementation | Status / limitations |
|---|---|---|
| III.A, Eqs. (1)–(4), Fig. 10 | `horizon.horizon_pitch`, `sky_mask` | Spherical Earth geometry; calibrated rays supplied by caller. |
| III.A, Fig. 11 | `horizon.refine_horizon` | Upward-only edge-based DP; exact objective and parameters not reported. Caller supplies edge strength. |
| III.B; thesis §3.2.1 | `detection.close_minus_open` | Grayscale closing minus opening; sky mask, threshold and footprint explicit. |
| III.B; thesis §3.2.2 | `detection.image_difference` | Registered frame subtraction, distinct sky/terrain thresholds and component labeling. Caller supplies transform; automatic keypoint extraction/matching not implemented. |
| III.C, Fig. 12 | `geometry.Camera`, `angles`, `direction`, `in_vertical_fov` | Calibrated camera-ray to NED angles; ±15° elevation limit. Cross-detector/camera fusion still pending. |
| III.D, Eqs. (5)–(6) | `ekf.AngularEKF` | Single-track model, prediction, update and covariance gate; multi-track lifecycle and association are pending. |
| III.D, Figs. 13–14 | — | Static object and DTM verification not yet implemented. |
| IV, Tables I–II | — | Flight-data evaluation not reproduced. |

## Coordinate conventions

Pixels use (x right, y down), angles are radians. The camera ray is (right, down, forward); the provided rotation maps it to NED (north, east, down). Elevation is positive above the horizontal; azimuth is clockwise from north. A camera's calibrated intrinsics, distortion and attitude must be supplied, not inferred from the paper's approximate FOV. Altitude and Earth radius use meters; time uses seconds. All intensity thresholds use the original image units (including 12-bit values); images are not quantized to 8-bit.

## Reproduction choices, not claimed as author settings

- Initial horizon formula uses the algebraically equivalent `acos(R/(R+h)) - pitch` (well-defined at zero altitude).
- The edge refinement uses a bounded-step DP with explicit transition penalty. The 2014 text points to Lie et al. (2005); this implementation is a constrained reconstruction, not a verified reproduction of that cited algorithm.
- Morphology uses SciPy grayscale operations and 8-connected components; footprint and threshold are required inputs.
- Image subtraction accepts an externally estimated homography and uses absolute residuals with bilinear interpolation; the paper does not disclose the exact transform/matching/sign convention. Invalid warp borders are ignored.
- Camera uses a standard five-coefficient radial/tangential pinhole model; original intrinsics and extrinsics are unavailable.
- The EKF follows the four-state model literally, with local angular coordinates and no extra cos(elevation) correction. Process noise is a per-step rate covariance, scaled by dt² as in Eq. (6); measurement covariance and association gate are not specified by authors. Joseph-form update and wrapped azimuth are standard numerical reconstruction choices.

## Next research milestones

1. Verify the cited horizon refinement and registration references, then implement and test feature extraction/matching and the edge-map adapter.
2. Reproduce fusion by position and size and document the still-unknown merging thresholds.
3. Implement track initialization, association, history, verification and deletion, with configurable policies.
4. Implement and validate static-object and DTM projection tests, including constant-bearing approach cases.
5. Evaluate on synchronized calibrated flight recordings with independent ground truth; compare first detection and first valid track distance and TTC against paper Table I. A synthetic test is not a substitute for the author's dataset.
