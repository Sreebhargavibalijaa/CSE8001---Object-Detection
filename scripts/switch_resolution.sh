#!/usr/bin/env bash
# Switch detector resolution without stopping the service.
# Scale the new Deployment up, wait until every pod is Ready, point the frame
# router at it, then scale the old Deployment to zero.
set -euo pipefail

NS="${NS:-mot17}"
NEW="${1:?usage: switch_resolution.sh <640|1280>}"
case "$NEW" in
  640|1280) ;;
  *) echo "resolution must be 640 or 1280" >&2; exit 1 ;;
esac

OLD="$(kubectl -n "$NS" get cm detect-active -o jsonpath='{.data.resolution}')"
if [[ "$NEW" == "$OLD" ]]; then
  echo "already serving detect-${NEW}"
  exit 0
fi

REPLICAS="$(kubectl -n "$NS" get deploy "detect-${OLD}" -o jsonpath='{.spec.replicas}')"
REPLICAS="${REPLICAS:-1}"
if [[ "$REPLICAS" -lt 1 ]]; then
  REPLICAS=1
fi

START="$(python3 -c 'import time; print(f"{time.time():.3f}")')"
echo "scale detect-${NEW} to ${REPLICAS} (frames stay on detect-${OLD} until it is Ready)"
kubectl -n "$NS" scale "deployment/detect-${NEW}" --replicas="$REPLICAS"
kubectl -n "$NS" rollout status "deployment/detect-${NEW}" --timeout=900s

kubectl -n "$NS" patch cm detect-active --type merge -p "{\"data\":{\"resolution\":\"${NEW}\"}}"
kubectl -n "$NS" patch svc detect --type merge -p "{\"spec\":{\"selector\":{\"stage\":\"detect\",\"resolution\":\"${NEW}\"}}}"
echo "router redirected to detect-${NEW}; scaling detect-${OLD} to 0"
sleep "${DRAIN_S:-1}"
kubectl -n "$NS" scale "deployment/detect-${OLD}" --replicas=0
echo "switch ${OLD} -> ${NEW} requested at unix ${START}"
echo "Reconfiguration time, until a new pod serves a frame: python3 scripts/measure_reconfig.py --k8s"
