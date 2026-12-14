#!/usr/bin/env bash
# Deploy the serving stack on Docker Desktop or the course k3s VM.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ "$(kubectl config current-context)" == docker-desktop ]]; then
  if [[ ! -d "$ROOT/MOT17/train" ]]; then
    echo "Place the MOT17 dataset at $ROOT/MOT17 before deploying." >&2
    exit 1
  fi

  if [[ "${REUSE_IMAGE:-0}" == 1 ]]; then
    docker image inspect mot17-serve:local >/dev/null
  else
    docker build -f services/Dockerfile -t mot17-serve:local .
  fi
  docker compose up -d --wait --wait-timeout 120 minio

  sed -e 's|value: "[^"]*:19000"|value: "host.docker.internal:19000"|' \
      -e "s|path: .*/MOT17$|path: \"$ROOT/MOT17\"|" \
      k8s/pipeline.yaml | kubectl --context docker-desktop apply -f -
  kubectl --context docker-desktop apply -f k8s/monitoring.yaml

  for workload in deployment/detect-640 deployment/detect-1280 statefulset/track deployment/evaluate deployment/gateway deployment/prometheus deployment/grafana; do
    kubectl --context docker-desktop -n mot17 rollout status "$workload" --timeout=180s
  done
  echo "Grafana + Prometheus with live traffic: ./scripts/dashboard.sh"
  exit 0
fi

./run_profile_k8s.sh image deploy
echo
echo "Grafana:    kubectl -n mot17 port-forward svc/grafana 3000:3000   (sign in admin / admin)"
echo "Prometheus: kubectl -n mot17 port-forward svc/prometheus 9090:9090"
echo "Scale:      ./scripts/scale_stage.sh detect 2"
