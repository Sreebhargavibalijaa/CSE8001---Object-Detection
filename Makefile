.PHONY: profile profile-k8s slices t1 t2 calibrate m3 m3-bursty m3-drift m3-report

PYTHON ?= mot_pipeline (Object_Detection + Tracking)/venv/bin/python3

# Milestone 2: every T5-T7 table and plot from the k3s deployment (see README).
profile:
	chmod +x run_profile_k8s.sh
	./run_profile_k8s.sh

profile-k8s: profile

slices:
	"$(PYTHON)" "mot_pipeline (Object_Detection + Tracking)/build_slices.py"

# Milestone 3 (on the course VM, after ./run_profile_k8s.sh image deploy)

# T1: scale detect-640 from 1 to 3 and switch 640 <-> 1280 while frames are sent
t1:
	"$(PYTHON)" scripts/measure_reconfig.py

# T2: max frames/s within the SLO of one replica, then the capacity table
T2ARGS = --resume
t2:
	"$(PYTHON)" -m profiling.k8s_profile long $(T2ARGS)
	"$(PYTHON)" -m profiling.k8s_profile long $(T2ARGS) --long-variant yolo26n-pt-imgsz640 --long-cores 1
	"$(PYTHON)" -m profiling.k8s_profile long $(T2ARGS) --long-cores 1 --long-seconds 60 \
	  --long-variant yolo26n-pt-imgsz1280 yolo26n-onnx-imgsz640 yolo26n-onnx-int8-imgsz640 fasterrcnn-mv3-320
	"$(PYTHON)" -m profiling.capacity_table

# Check the capacities the optimizer uses (run once before make m3)
calibrate:
	bash run_profile_k8s.sh image deploy restore
	"$(PYTHON)" -m m3.calibrate

# T3 + T4: optimizer, static-high and static-low on the ramp trace, then all figures
m3:
	"$(PYTHON)" -m m3.run --trace ramp --resume

# Bonus B1 (bursty trace) and B2 (drift)
m3-bursty:
	"$(PYTHON)" -m m3.run --trace bursty --resume

m3-drift:
	"$(PYTHON)" -m m3.run --trace drift --resume

# Redo all M3 tables and figures from finished runs
m3-report:
	"$(PYTHON)" -m m3.run --trace ramp --only analyze
	"$(PYTHON)" -m m3.run --trace bursty --only analyze
	"$(PYTHON)" -m m3.run --trace drift --only analyze
