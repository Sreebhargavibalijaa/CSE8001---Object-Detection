# MOT17 Person Detection and Tracking (CSE 8001)

We detect people in MOT17 videos, link the detections into tracks, and measure tracking
accuracy (HOTA, MOTA, IDF1). Over three milestones the pipeline grows from offline scripts
(M1), to services on Kubernetes (M2), to a system that adapts to the load by itself (M3).

| Folder | What is in it |
|---|---|
| `mot_pipeline (Object_Detection + Tracking)/` | M1: detect, track and evaluate scripts, model registry |
| `Object_Detection/` | M1: first detection scripts (YOLO, Faster R-CNN, DETR) |
| `services/` | M2: gRPC services (detect, track, evaluate, gateway) and the frame router |
| `k8s/` | Kubernetes manifests, Prometheus and Grafana |
| `profiling/` | M2 profiling and the M3 capacity measurements |
| `m3/` | M3: trace player, optimizer and analysis |
| `scripts/` | Helper scripts (T1 measurement, deploy, scale) |
| `docs/` | Results: tables and plots |

## Setup

Put the MOT17 dataset at the root of this folder (`MOT17/train/...`), then:

```bash
python3 -m venv "mot_pipeline (Object_Detection + Tracking)/venv"
source "mot_pipeline (Object_Detection + Tracking)/venv/bin/activate"
pip install "torch==2.9.1" "torchvision==0.24.1" --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-serve.txt "ultralytics==8.4.214" \
  --extra-index-url https://download.pytorch.org/whl/cpu
```

---

## Milestone 1: detection and tracking pipeline

We ran pretrained detectors and trackers on the seven MOT17 training videos and scored
every combination with TrackEval. We also added a motion check that flags boxes that
jump too far between frames. No model is trained or fine-tuned.

- **Detectors:** YOLO26n (input 640, 960 or 1280 px) and Faster R-CNN MobileNetV3 320
- **Trackers:** ByteTrack and OC-SORT

```bash
cd "mot_pipeline (Object_Detection + Tracking)"
python run_benchmark.py      # all detectors x trackers on the 7 videos
```

**Result:** the best setup is **YOLO26n at 1280 px + ByteTrack (HOTA 41.3)**, compared with
36.3 at 640 px. A larger input helps because MOT17 has many small people. Tables are in
`mot_pipeline (Object_Detection + Tracking)/results/`.

---

## Milestone 2: serving on Kubernetes

We turned the pipeline into gRPC services (detect, track, evaluate) running on k3s on one
Chameleon VM (`m1.xxlarge`: 16 vCPUs, 32 GB RAM, CPU only). Models are stored in a MinIO
model registry, and Prometheus and Grafana show live metrics.

**VM setup** (Ubuntu 24.04):

```bash
sudo apt-get update && sudo apt-get install -y git python3-venv unzip tmux libgl1 libglib2.0-0t64
git clone https://github.com/Sreebhargavibalijaa/CSE8001---Object-Detection.git
cd CSE8001---Object-Detection
wget https://motchallenge.net/data/MOT17.zip && unzip -q MOT17.zip && rm MOT17.zip
curl -sSL https://get.docker.com/ | sudo sh && sudo usermod -aG docker $USER   # then log in again
curl -sfL https://get.k3s.io | INSTALL_K3S_EXEC="--write-kubeconfig-mode 644" sh -
mkdir -p ~/.kube && cp /etc/rancher/k3s/k3s.yaml ~/.kube/config
```

Then create the Python environment as in **Setup** and run:

```bash
make profile      # deploy and run all M2 measurements (about 5 hours; use tmux)
```

**Grafana:** run `kubectl -n mot17 port-forward svc/grafana 3000:3000` on the VM, then
`ssh -L 3000:127.0.0.1:3000 cc@<floating-ip> -N` on your laptop and open
http://localhost:3000 (`admin` / `admin`).

**Result:** the SLO is **p95 ≤ 324 ms per frame** and the target load is **34.9 frames/s**.
YOLO26n at 640 px + ByteTrack meets it with 5 detector replicas and 1 tracker (6 cores,
p95 156 ms, HOTA 36.6). YOLO26n at 1280 px is more accurate (HOTA 46.7) but much slower.
Results are in `docs/profile/` and `docs/plots/`.

---

## Milestone 3: load-adaptive detector

An optimizer switches the detector between 640 px (fast) and 1280 px (accurate) and changes
the number of detector replicas as the load changes. Everything runs on the same kind of VM
as M2.

- Two detector Deployments, `detect-640` (1 core per replica) and `detect-1280` (3 cores).
  The `detect-active` ConfigMap says which one gets frames.
- The frame router (`services/lib/detect_router.py`) sends each frame to a ready pod of the
  active resolution.
- The optimizer (`m3/optimizer.py`) runs every 15 s. It reads the frame rate from
  Prometheus and changes the deployment through the Kubernetes API.
- Only the detectors are scaled. The tracker stays at 1 replica because streams are routed
  to trackers by `md5(stream_id) % replicas`.

```bash
./run_profile_k8s.sh image deploy   # build and deploy
make t1          # T1: scale 1 -> 3 replicas and switch 640 <-> 1280 while frames are sent
make t2          # T2: max frames/s of one replica, capacity table
make calibrate   # check the capacities the optimizer uses (once, before make m3)
make m3          # T3 + T4: optimizer, static-high and static-low runs, then all figures
make m3-bursty   # bonus B1
make m3-drift    # bonus B2
```

The Grafana dashboard for M3 is **MOT17 M3: load-adaptive optimizer**.

**Results**

- **T1:** a new detector pod serves its first frame about 9 s after the scale command, and
  switching 640 <-> 1280 never stopped the service (1,495 frames, 0 errors).
- **T2:** one replica handles 4.53 frames/s (1280 px, 2 cores), 5.36 (1280 px, 3 cores) and
  8.83 (640 px, 1 core).
- **T4** (10-minute ramp trace, Poisson arrivals, seed 8001):

| | Optimizer | Static high (1280 px x4) | Static low (640 px x5) |
|---|---|---|---|
| SLO attainment | 99.1% | 28.1% | 98.0% |
| Cost (core-seconds) | 3,892 | 7,809 | 3,602 |
| HOTA on served frames | 37.1 | 30.7 | 36.8 |
| Reconfigurations | 11 | 0 | 0 |

- **B1 (bursty load):** static low did better (92.1% vs 66.3% within the SLO), because the
  optimizer reacts too slowly to sudden spikes.
- **B2 (drift):** after switching to moving-camera videos, the box-shape check pass rate
  dropped 6.7 points while HOTA dropped only 0.6.

Tables are in `docs/m3/` and `docs/profile/`, and figures in `docs/plots/m3_*.png`.
