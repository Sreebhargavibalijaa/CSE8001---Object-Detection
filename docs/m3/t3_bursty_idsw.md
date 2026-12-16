T3 ID switches around each resolution switch (bursty, optimizer run; 100 frames before vs after, per stream, summed)

| # | Time (s) | From | To | Streams | Frames before | Frames after | IDSW before | IDSW after |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | 55.0 | 1280 x3 | 640 x4 | 3 | 256 | 300 | 0 | 18 |
| 2 | 333.4 | 640 x6 | 1280 x3 | 3 | 103 | 300 | 1 | 35 |
| 3 | 400.7 | 1280 x3 | 640 x7 | 3 | 300 | 300 | 0 | 17 |

Not counted (no frames served after the switch, e.g. after the trace ended): #4 at 684.8 s (640 x5 -> 1280 x3)
