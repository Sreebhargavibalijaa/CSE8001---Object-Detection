B2 drift (drift_static-low: fixed 640 px x5, no reconfiguration): steady 0.5 x C1, static-camera streams, then moving-camera streams from the halfway point

| Phase | Frames | Frames at 1280 px (%) | Boxes checked | Box-shape assertion pass (%) | HOTA | MOTA | IDF1 | SLO attainment (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| static camera (02, 04, 09) | 1328 | 0.0 | 53384 | 82.8 | 37.0 | 26.4 | 40.5 | 100.0 |
| moving camera (05, 10, 11, 13) | 1330 | 0.0 | 43279 | 76.1 | 36.4 | 31.2 | 40.8 | 100.0 |

Change after the switch: assertion pass rate -6.7 points, HOTA -0.6 points.
