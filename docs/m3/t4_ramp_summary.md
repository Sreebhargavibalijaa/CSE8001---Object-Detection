T4 (ramp trace): one run per configuration on the same seeded trace

| Run | SLO attainment (%) | Cost (core-s) | Detector cost (core-s) | HOTA on served frames | Reconfigurations (switches) | Timeouts (%) | p95 latency (ms, timeouts = deadline) | Frames at 1280 px (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Optimizer (T3) | 99.1 | 3892 | 3291 | 37.1 | 11 (1) | 0.0 | 248 | 2.4 |
| Static high accuracy (1280 px x4) | 28.1 | 7809 | 7209 | 30.7 | 0 (0) | 45.8 | 1000 | 100.0 |
| Static low cost (640 px x5) | 98.0 | 3602 | 3002 | 36.8 | 0 (0) | 0.0 | 260 | 0.0 |
