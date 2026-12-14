#!/usr/bin/env bash
# Scripted scale for a pipeline stage (T4).
# Detectors are stateless and are the only stage we scale.
# The tracker stays at 1 replica: frames are routed by md5(stream_id) % replicas,
# so a different count sends streams to a tracker without their history.
# One tracker is far above peak load.
set -euo pipefail

NS="${NS:-mot17}"
STAGE="${1:?usage: scale_stage.sh <detect|evaluate> <replicas>}"
REPLICAS="${2:?usage: scale_stage.sh <detect|evaluate> <replicas>}"

case "$STAGE" in
  detect|detect-640|detect-1280)
    if [[ "$STAGE" == "detect" ]]; then
      ACTIVE="$(kubectl -n "$NS" get cm detect-active -o jsonpath='{.data.resolution}' 2>/dev/null || echo 640)"
      STAGE="detect-${ACTIVE}"
    fi
    kubectl -n "$NS" scale deployment "$STAGE" --replicas="$REPLICAS"
    kubectl -n "$NS" rollout status deployment "$STAGE"
    ;;
  evaluate)
    kubectl -n "$NS" scale deployment "$STAGE" --replicas="$REPLICAS"
    kubectl -n "$NS" rollout status deployment "$STAGE"
    ;;
  track)
    echo "refusing to scale track to ${REPLICAS}." >&2
    echo "Frames are routed by md5(stream_id) % replicas. Changing the replica count sends streams to a tracker without their history." >&2
    echo "One tracker is far above peak load. Scale detectors only: ./scripts/scale_stage.sh detect <replicas>" >&2
    exit 1
    ;;
  *)
    echo "unknown stage: $STAGE" >&2
    exit 1
    ;;
esac

echo "scaled $STAGE -> $REPLICAS"
kubectl -n "$NS" get deploy,sts
