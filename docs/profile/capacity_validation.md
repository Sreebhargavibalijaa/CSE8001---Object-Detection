Validation of the planned capacities with Poisson traffic at exactly that rate (pass: >= 95 % of frames within the 324 ms SLO end to end; a miss lowers that configuration's capacities by 10 %, 20 % if under 85 % were within)

| # | Config | Replicas | Rate (frames/s) | Frames | Detector p95 (ms) | Tracker p95 (ms) | End-to-end p95 (ms) | Within SLO (%) | Result | Scale after |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | 640@1 | 7 | 46.34 | 5572 | 235 | 91 | 280 | 97.9 | pass | 1.00 |
| 2 | 1280@3 | 3 | 5.34 | 653 | 280 | 43 | 313 | 96.0 | pass | 1.00 |
| 3 | 1280@3 | 2 | 2.32 | 523 | 276 | 37 | 308 | 95.6 | pass | 1.00 |
