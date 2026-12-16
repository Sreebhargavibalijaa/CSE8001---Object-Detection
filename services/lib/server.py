"""Shared gRPC + metrics process bootstrap."""

from __future__ import annotations

import os
import signal
import socket
from concurrent import futures

import grpc

from services.lib.metrics import serve_metrics


def serve(add_servicer, metrics_port=None, grpc_port=None, workers=8):
    metrics_port = int(os.environ.get("METRICS_PORT", metrics_port or 8080))
    grpc_port = int(os.environ.get("GRPC_PORT", grpc_port or 50051))
    serve_metrics(metrics_port)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=int(os.environ.get("GRPC_WORKERS", workers))))
    add_servicer(server)
    server.add_insecure_port(f"0.0.0.0:{grpc_port}")
    print(f"gRPC :{grpc_port}  metrics :{metrics_port}", flush=True)
    server.start()

    def stop(signum, frame):
        # Kubernetes has already marked this pod terminating, so routers stop sending
        # new frames; finish the frames in flight, refuse new ones, then exit.
        server.stop(grace=float(os.environ.get("SHUTDOWN_GRACE_S", 10)))

    signal.signal(signal.SIGTERM, stop)
    server.wait_for_termination()


def timing_metadata(context, queue_s, infer_s):
    """Send server-side queue and inference time back to the client."""
    context.set_trailing_metadata((
        ("x-queue-ms", f"{queue_s * 1000:.3f}"),
        ("x-infer-ms", f"{infer_s * 1000:.3f}"),
        ("x-pod", os.environ.get("POD_NAME", socket.gethostname())),
    ))
