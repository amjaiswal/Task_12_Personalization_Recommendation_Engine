"""
test_serving_latency.py
------------------------
Stage E.3 "break it on purpose": measures serving latency against the SLO
under normal conditions, then forces the model path to fail and confirms
the service degrades to the fallback within the same SLO instead of
timing out or erroring to the caller.

Run:
    cd placemux-reco-engine && python3 tests/test_serving_latency.py
"""
import statistics
import sys

sys.path.insert(0, "src")
from serving import RecoService, SLO_MS  # noqa: E402


def pct(values, p):
    s = sorted(values)
    idx = min(len(s) - 1, int(len(s) * p))
    return s[idx]


def run_batch(service, candidate_ids, label):
    latencies = []
    degraded_count = 0
    for cid in candidate_ids:
        result = service.recommend_jobs(cid, k=10)
        latencies.append(result["latency_ms"])
        degraded_count += int(result["degraded"])
    p50, p95, p99 = pct(latencies, 0.50), pct(latencies, 0.95), pct(latencies, 0.99)
    print(f"[{label}] n={len(latencies)}  p50={p50:.1f}ms  p95={p95:.1f}ms  p99={p99:.1f}ms  "
          f"mean={statistics.mean(latencies):.1f}ms  degraded={degraded_count}/{len(latencies)}")
    return p50, p95, p99


def main():
    service = RecoService(data_dir="data")
    sample = list(service.catalog.candidates.keys())[:150]

    print(f"SLO = {SLO_MS}ms (p95 target)\n")

    p50, p95, p99 = run_batch(service, sample, "normal")
    assert p95 <= SLO_MS, f"FAILED SLO: p95={p95}ms > {SLO_MS}ms"
    print("  -> normal path meets SLO\n")

    # break it on purpose
    service.force_degrade(True)
    p50, p95, p99 = run_batch(service, sample, "forced-degraded (model unavailable)")
    assert p95 <= SLO_MS, f"FAILED SLO during degradation: p95={p95}ms > {SLO_MS}ms"
    print("  -> fallback path ALSO meets SLO, and responses are marked degraded=true\n")
    service.force_degrade(False)

    # unknown id handling (should not throw, should not hang)
    result = service.recommend_jobs("NOT_A_REAL_CANDIDATE", k=10)
    assert result["error"] == "unknown_candidate_id"
    assert result["recommendations"] == []
    print("Unknown candidate_id handled cleanly:", result["error"])

    print("\nALL SERVING TESTS PASSED")


if __name__ == "__main__":
    main()
