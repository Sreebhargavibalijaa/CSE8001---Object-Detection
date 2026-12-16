T3 ID switches around each resolution switch (ramp, optimizer run; 100 frames before vs after, per stream, summed)

| # | Time (s) | From | To | Streams | Frames before | Frames after | IDSW before | IDSW after |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1 | 52.2 | 1280 x3 | 640 x2 | 3 | 266 | 300 | 21 | 12 |

Not counted (no frames served after the switch, e.g. after the trace ended): #2 at 677.9 s (640 x2 -> 1280 x3)
