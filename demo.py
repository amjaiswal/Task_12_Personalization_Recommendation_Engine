"""
demo.py
-------
Stage E "Integrate, verify & make demoable" - runs the whole journey once,
start to finish, on real (synthetic-but-logged) data:

  1. Load catalog + logged interactions
  2. Train the hybrid recommender on the chronological train split
  3. Show a real candidate's job recommendations with plain-English reasons
  4. Show a real job's candidate recommendations with plain-English reasons
  5. Print the offline eval table (hybrid vs popularity baseline)
  6. Hit the serving path, then force it to degrade, and show the fallback
     still returns a usable (marked) response within the SLO

Run:
    python3 demo.py
"""
import json
import sys

sys.path.insert(0, "src")
from data_layer import Catalog, time_split          # noqa: E402
from recommender import HybridRecommender            # noqa: E402
from serving import RecoService                      # noqa: E402
from evaluate import run_eval                         # noqa: E402


def line(title=""):
    print("\n" + "=" * 78)
    if title:
        print(title)
        print("=" * 78)


def worked_example_candidate(catalog, model, candidate_id):
    cand = catalog.candidates[candidate_id]
    print(f"Candidate {candidate_id}: cluster={cand['primary_cluster']}, "
          f"seniority={cand['seniority']}, location={cand['location']}, "
          f"skills={cand['skills']}")
    recs = model.recommend_jobs_for_candidate(candidate_id, k=5)
    for r in recs:
        job = catalog.jobs[r["job_id"]]
        print(f"  -> {r['job_id']} | {job['title']} @ {job['company_id']} "
              f"(score={r['score']})")
        print(f"     why: {'; '.join(r['reasons'])}")


def worked_example_job(catalog, model, job_id):
    job = catalog.jobs[job_id]
    print(f"Job {job_id}: {job['title']} @ {job['company_id']} "
          f"cluster={job['primary_cluster']} seniority={job['seniority']} "
          f"skills={job['skills']}")
    recs = model.recommend_candidates_for_job(job_id, k=5)
    for r in recs:
        cand = catalog.candidates[r["candidate_id"]]
        print(f"  -> {r['candidate_id']} | {cand['primary_cluster']}/{cand['seniority']} "
              f"(score={r['score']})")
        print(f"     why: {'; '.join(r['reasons'])}")


def main():
    line("STEP 1-2 · Load catalog + train hybrid model on chronological train split")
    catalog = Catalog("data")
    train, test = time_split(catalog.interactions, holdout_frac=0.2)
    print(f"candidates={len(catalog.candidates)} jobs={len(catalog.jobs)} "
          f"companies={len(catalog.companies)}")
    print(f"train interactions={len(train)}  held-out test interactions={len(test)}")
    model = HybridRecommender(catalog, train)

    line("STEP 3 · Worked example: candidate -> jobs, with reasons")
    sample_candidate = next(iter(catalog.candidates))
    worked_example_candidate(catalog, model, sample_candidate)

    line("STEP 4 · Worked example: job -> candidates, with reasons")
    sample_job = next(iter(catalog.jobs))
    worked_example_job(catalog, model, sample_job)

    line("STEP 5 · Offline eval: hybrid vs popularity baseline (held-out test split)")
    results = run_eval()
    print(json.dumps(results, indent=2))
    c2j = results["direction"]["candidate_to_job"]
    j2c = results["direction"]["job_to_candidate"]
    print("\nSummary (hybrid+MMR is what's actually served):")
    print(f"  candidate->job  precision@10  hybrid={c2j['hybrid_mmr']['precision_at_k']} "
          f"vs baseline={c2j['popularity_baseline']['precision_at_k']} "
          f"({c2j['hybrid_mmr']['precision_at_k'] / max(c2j['popularity_baseline']['precision_at_k'], 1e-9):.1f}x)")
    print(f"  candidate->job  coverage@10   hybrid={c2j['hybrid_mmr']['coverage_at_k']} "
          f"vs baseline={c2j['popularity_baseline']['coverage_at_k']}")
    print(f"  candidate->job  diversity@10  hybrid+MMR={c2j['hybrid_mmr']['diversity_at_k']} "
          f"vs hybrid-no-MMR={c2j['hybrid_plain_no_diversify']['diversity_at_k']} "
          f"vs baseline={c2j['popularity_baseline']['diversity_at_k']}")
    print(f"  job->candidate  precision@10  hybrid={j2c['hybrid_mmr']['precision_at_k']} "
          f"vs baseline={j2c['popularity_baseline']['precision_at_k']}")
    print(f"  job->candidate  coverage@10   hybrid={j2c['hybrid_mmr']['coverage_at_k']} "
          f"vs baseline={j2c['popularity_baseline']['coverage_at_k']}")
    print("  note: baseline's diversity number looks 'better' only because it recommends")
    print("  near-random unrelated jobs to everyone - see experiments/experiment_log.md")
    print("  for the full MMR trade-off analysis and why precision+coverage, not diversity")
    print("  in isolation, is the deciding bar.")

    line("STEP 6 · Serving path: normal request, then break it on purpose")
    service = RecoService(data_dir="data")
    normal = service.recommend_jobs(sample_candidate, k=5)
    print(f"Normal request: degraded={normal['degraded']} latency_ms={normal['latency_ms']} "
          f"within_slo={normal['within_slo']}")

    service.force_degrade(True)
    degraded = service.recommend_jobs(sample_candidate, k=5)
    print(f"Forced-outage request: degraded={degraded['degraded']} "
          f"latency_ms={degraded['latency_ms']} within_slo={degraded['within_slo']}")
    print("Fallback recommendations (platform-wide trending, not personalized):")
    for r in degraded["recommendations"][:3]:
        print(f"  -> {r['job_id']}  ({r['reasons'][0]})")
    service.force_degrade(False)

    line("DONE")
    print("Recommendation API contract for hand-off to Frontend:")
    print("  GET /recommend/jobs?candidate_id=<id>&k=<n>")
    print("  GET /recommend/candidates?job_id=<id>&k=<n>")
    print("  Every response includes: recommendations[], degraded, latency_ms, within_slo")
    print("  See README.md 'Hand-off' section for the full contract + how to run the server.")


if __name__ == "__main__":
    main()
