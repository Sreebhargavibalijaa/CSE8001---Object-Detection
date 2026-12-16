Capacity table (SLO p95 <= 324 ms, target 34.9 frames/s, C1 = 8.83 frames/s)
All rows measured on k3s node node-m3-ppzfq (16 vCPU), CPU only.

| Variant | Cores / replica | Batch | Frames/s per replica | Frames/s per core | x C1 | HOTA | Replicas for target | Cores for target | Source |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| fasterrcnn-mv3-320 | 1 | 1 | 0.00 | 0.00 | 0.00 | 20.5 | - | - | M3 T2, 60 s probes |
| yolo26n-onnx-imgsz640 | 1 | 1 | 7.10 | 7.10 | 0.80 | 34.9 | 5 | 5 | M3 T2, 60 s probes |
| yolo26n-onnx-int8-imgsz640 | 1 | 1 | 5.23 | 5.23 | 0.59 | 33.4 | 7 | 7 | M3 T2, 60 s probes |
| yolo26n-pt-imgsz1280 | 1 | 1 | 0.00 | 0.00 | 0.00 | 46.7 | - | - | M3 T2, 60 s probes |
| yolo26n-pt-imgsz1280 | 2 | 1 | 4.53 | 2.26 | 0.51 | 46.7 | 8 | 16 | M3 T2, 300 s probes |
| yolo26n-pt-imgsz1280 | 3 | 1 | 5.36 | 1.79 | 0.61 | 46.7 | 7 | 21 | M3 T2, 300 s probes |
| yolo26n-pt-imgsz640 | 1 | 1 | 8.83 | 8.83 | 1.00 | 36.6 | 4 | 4 | M3 T2, 300 s probes |
