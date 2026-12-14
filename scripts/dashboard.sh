#!/usr/bin/env bash
set -euo pipefail

FRAMES="${FRAMES:-600}"
if [[ ! "$FRAMES" =~ ^[1-9][0-9]*$ ]]; then
  echo "FRAMES must be a positive integer." >&2
  exit 1
fi

for command in kubectl curl; do
  if ! command -v "$command" >/dev/null 2>&1; then
    echo "Missing required command: $command" >&2
    exit 1
  fi
done

echo "Checking the existing mot17 Kubernetes deployment..."
for workload in deployment/prometheus deployment/grafana deployment/detect-640 deployment/detect-1280 statefulset/track deployment/evaluate deployment/gateway; do
  if ! kubectl -n mot17 rollout status "$workload" --timeout=120s; then
    echo "The pipeline and monitoring must be deployed and healthy first; see scripts/deploy.sh." >&2
    exit 1
  fi
done

log_dir="$(mktemp -d)"
grafana_pid=""
prometheus_pid=""
cleanup() {
  for pid in "$grafana_pid" "$prometheus_pid"; do
    if [[ -n "$pid" ]]; then
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
  rm -f "$log_dir/grafana.log" "$log_dir/prometheus.log"
  rmdir "$log_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

kubectl -n mot17 port-forward --address 127.0.0.1 svc/grafana :3000 >"$log_dir/grafana.log" 2>&1 &
grafana_pid=$!
kubectl -n mot17 port-forward --address 127.0.0.1 svc/prometheus :9090 >"$log_dir/prometheus.log" 2>&1 &
prometheus_pid=$!

grafana_port=""
prometheus_port=""
for ((i = 0; i < 30; i++)); do
  if ! kill -0 "$grafana_pid" 2>/dev/null || ! kill -0 "$prometheus_pid" 2>/dev/null; then
    echo "A port-forward failed:" >&2
    cat "$log_dir/grafana.log" "$log_dir/prometheus.log" >&2
    exit 1
  fi
  grafana_port="$(sed -n 's/^Forwarding from 127\.0\.0\.1:\([0-9]*\) -> 3000$/\1/p' "$log_dir/grafana.log" | head -n 1)"
  prometheus_port="$(sed -n 's/^Forwarding from 127\.0\.0\.1:\([0-9]*\) -> 9090$/\1/p' "$log_dir/prometheus.log" | head -n 1)"
  if [[ -n "$grafana_port" && -n "$prometheus_port" ]] &&
    curl -fsS "http://127.0.0.1:$grafana_port/api/health" >/dev/null 2>&1 &&
    curl -fsS "http://127.0.0.1:$prometheus_port/-/ready" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
if [[ "$i" -eq 30 ]]; then
  echo "Grafana or Prometheus did not become reachable:" >&2
  cat "$log_dir/grafana.log" "$log_dir/prometheus.log" >&2
  exit 1
fi

dashboard_url="http://127.0.0.1:$grafana_port/d/mot17-pipeline"
echo "Grafana dashboard: $dashboard_url"
echo "Prometheus: http://127.0.0.1:$prometheus_port"
if [[ "${OPEN_BROWSER:-1}" == 1 ]] && command -v open >/dev/null 2>&1; then
  open "$dashboard_url" || echo "Could not open the browser; use the Grafana URL above." >&2
fi

echo "Running $FRAMES frames to generate metrics..."
kubectl -n mot17 exec deploy/gateway -- python -m services.gateway.run_pipeline \
  --sequence MOT17-02-DPM --max-frames "$FRAMES"
echo "Run complete. Request metrics become idle without traffic."
echo "Keep this terminal open for the dashboard; press Ctrl+C to stop the port-forwards."

while kill -0 "$grafana_pid" 2>/dev/null && kill -0 "$prometheus_pid" 2>/dev/null; do
  sleep 2
done
echo "A monitoring port-forward stopped unexpectedly:" >&2
cat "$log_dir/grafana.log" "$log_dir/prometheus.log" >&2
exit 1
