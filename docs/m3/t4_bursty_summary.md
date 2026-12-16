T4 (bursty trace): one run per configuration on the same seeded trace

| Run | SLO attainment (%) | Cost (core-s) | Detector cost (core-s) | HOTA on served frames | Reconfigurations (switches) | Timeouts (%) | p95 latency (ms, timeouts = deadline) | Frames at 1280 px (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Optimizer (T3) | 66.3 | 5308 | 4707 | 30.7 | 10 (3) | 23.8 | 1000 | 3.6 |
| Static high accuracy (1280 px x4) | 10.7 | 7807 | 7207 | 10.5 | 0 (0) | 80.9 | 1000 | 100.0 |
| Static low cost (640 px x5) | 92.1 | 3601 | 3001 | 36.8 | 0 (0) | 0.0 | 356 | 0.0 |
