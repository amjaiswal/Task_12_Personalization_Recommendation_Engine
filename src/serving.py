"""
serving.py
----------
Stage D: Serving path within the latency SLO.

Bar (stated per Stage D.1):
    - SLO: p95 end-to-end latency <= 150ms for a candidate->jobs or
      job->candidates request.
    - Metric that decides it: measured p50/p95/p99 over a batch of
      simulated requests (see tests/test_serving_latency.py).
    - What happens when the model is unavailable: falls back to a
      precomputed popularity list within the same SLO, and the response
      says degraded=true so the frontend/observability layer can see it -
      it never just hangs or 500s.

No external web framework is available in this sandboxed environment
(no network access to pip install fastapi/uvicorn), so this ships a small
stdlib-only HTTP server (http.server) that exposes the same contract a
FastAPI service would. Swapping this for FastAPI in a real deployment is
a drop-in change (see README "Hand-off" section) - the RecoService class
below has no framework dependency at all, only the thin HTTP wrapper does.
"""
import json
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

sys.path.insert(0, "src")
from data_layer import Catalog, time_split
from baseline import PopularityBaseline
from recommender import HybridRecommender

SLO_MS = 150


class TimeoutError_(Exception):
    pass


def _run_with_timeout(fn, timeout_s):
    """Run fn() in a worker thread and enforce a hard wall-clock timeout so
    a slow model call can never blow through the SLO - it gets pre-empted
    and the caller falls back instead."""
    result = {}

    def target():
        try:
            result["value"] = fn()
        except Exception as e:  # noqa: BLE001
            result["error"] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        raise TimeoutError_("model call exceeded SLO budget")
    if "error" in result:
        raise result["error"]
    return result["value"]


class RecoService:
    """Framework-agnostic service object: load once, serve many. This is
    the piece that would be reused unchanged if wrapped in FastAPI/Flask
    instead of the stdlib server below."""

    def __init__(self, data_dir="data", model_timeout_s=(SLO_MS - 20) / 1000):
        self.catalog = Catalog(data_dir)
        train, _ = time_split(self.catalog.interactions, holdout_frac=0.2)
        self.model = HybridRecommender(self.catalog, train)
        self.baseline = PopularityBaseline(self.catalog, train)
        self.model_timeout_s = model_timeout_s
        # simulate an occasional slow/unavailable model for demo purposes
        self._force_degrade = False

    def force_degrade(self, on: bool):
        """Test/demo hook: 'break it on purpose' (Stage E.3)."""
        self._force_degrade = on

    def recommend_jobs(self, candidate_id, k=10):
        start = time.perf_counter()
        degraded = False
        error = None
        if candidate_id not in self.catalog.candidates:
            error = "unknown_candidate_id"
            recs = []
        else:
            try:
                if self._force_degrade:
                    raise TimeoutError_("simulated model outage")

                def call():
                    return self.model.recommend_jobs_for_candidate(candidate_id, k=k)

                recs = _run_with_timeout(call, self.model_timeout_s)
            except Exception:
                degraded = True
                recs = [{"job_id": j, "score": None, "reasons": ["fallback: trending jobs platform-wide"]}
                        for j in self.baseline.recommend_jobs_for_candidate(candidate_id, k=k)]
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "candidate_id": candidate_id,
            "recommendations": recs,
            "degraded": degraded,
            "error": error,
            "latency_ms": latency_ms,
            "slo_ms": SLO_MS,
            "within_slo": latency_ms <= SLO_MS,
        }

    def recommend_candidates(self, job_id, k=10):
        start = time.perf_counter()
        degraded = False
        error = None
        if job_id not in self.catalog.jobs:
            error = "unknown_job_id"
            recs = []
        else:
            try:
                if self._force_degrade:
                    raise TimeoutError_("simulated model outage")

                def call():
                    return self.model.recommend_candidates_for_job(job_id, k=k)

                recs = _run_with_timeout(call, self.model_timeout_s)
            except Exception:
                degraded = True
                recs = [{"candidate_id": c, "score": None, "reasons": ["fallback: most-active candidates platform-wide"]}
                        for c in self.baseline.recommend_candidates_for_job(job_id, k=k)]
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "job_id": job_id,
            "recommendations": recs,
            "degraded": degraded,
            "error": error,
            "latency_ms": latency_ms,
            "slo_ms": SLO_MS,
            "within_slo": latency_ms <= SLO_MS,
        }


# ---------------- thin stdlib HTTP wrapper ----------------
_service = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # keep demo output clean; real deployment would structured-log this

    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        k = int(qs.get("k", [10])[0])

        if parsed.path == "/health":
            self._send(200, {"status": "ok"})
        elif parsed.path == "/recommend/jobs":
            cid = qs.get("candidate_id", [None])[0]
            if not cid:
                self._send(400, {"error": "candidate_id required"})
                return
            self._send(200, _service.recommend_jobs(cid, k=k))
        elif parsed.path == "/recommend/candidates":
            jid = qs.get("job_id", [None])[0]
            if not jid:
                self._send(400, {"error": "job_id required"})
                return
            self._send(200, _service.recommend_candidates(jid, k=k))
        elif parsed.path == "/admin/force_degrade":
            on = qs.get("on", ["true"])[0].lower() == "true"
            _service.force_degrade(on)
            self._send(200, {"force_degrade": on})
        else:
            self._send(404, {"error": "not found"})


def serve(port=8000, data_dir="data"):
    global _service
    _service = RecoService(data_dir=data_dir)
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"PlaceMux recommendation API listening on :{port}  (SLO={SLO_MS}ms)")
    print("  GET /recommend/jobs?candidate_id=U0001&k=10")
    print("  GET /recommend/candidates?job_id=J0001&k=10")
    print("  GET /admin/force_degrade?on=true   (demo: force fallback path)")
    print("  GET /health")

    def _stop(*_):
        server.shutdown()
    signal.signal(signal.SIGINT, _stop)
    server.serve_forever()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    serve(port=port)
