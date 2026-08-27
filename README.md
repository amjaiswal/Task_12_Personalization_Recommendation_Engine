# PlaceMux — Personalization & Recommendation Engine (Task 12)

Two-sided recommendation engine (candidate→jobs, company/job→candidates)
with explainable reasons, an offline evaluation harness, and a serving
path with an enforced latency SLO and graceful degradation.

## Quick start

```bash
# 1. Generate the logged interaction dataset (deterministic, seeded)
python3 data/generate_data.py

# 2. Run the full offline evaluation (hybrid vs MMR-reranked vs popularity baseline)
python3 src/evaluate.py
cat experiments/eval_results.json

# 3. Run the end-to-end demo (worked examples + eval + serving + forced outage)
python3 demo.py

# 4. Run the serving latency / SLO / degradation test suite
python3 tests/test_serving_latency.py

# 5. Start the live HTTP API
python3 src/serving.py 8000
#   GET  /health
#   GET  /recommend/jobs?candidate_id=U0010&k=10
#   GET  /recommend/candidates?job_id=J0001&k=10
#   GET  /admin/force_degrade?on=true   (demo/testing: force the fallback path)
```

No dependencies beyond the Python 3 standard library + numpy/pandas/
scikit-learn already present in this environment (they're imported nowhere
critical — the model itself is pure-Python for portability; see "Why no
FastAPI" below).

## Repository layout

```
data/
  generate_data.py     synthetic-but-realistic logged event generator
  candidates.csv, jobs.csv, companies.csv, interactions.csv   (generated)
src/
  data_layer.py         CSV loading, chronological train/test split, ground-truth builders
  baseline.py            popularity baseline (the bar every model must beat)
  recommender.py          hybrid content+collaborative model, explanations, MMR diversification
  evaluate.py            precision@k / coverage@k / diversity@k, hybrid vs baseline vs MMR
  serving.py              RecoService (framework-agnostic) + stdlib HTTP wrapper, SLO + fallback
demo.py                  end-to-end walkthrough: load -> train -> worked examples -> eval -> serve -> break it
experiments/
  experiment_log.md      the actual numbers, the trade-off decisions, and the offline/online caveats
  eval_results.json       machine-readable output of the latest evaluate.py run
tests/
  test_serving_latency.py   p50/p95/p99 measurement + forced-degradation + bad-input handling
```

## How the model works (see `src/recommender.py` docstring for full detail)

`final_score = 0.55 * content_score + 0.45 * collaborative_score`, then
MMR re-ranking on top for intra-list diversity.

- **Content score**: skill-set Jaccard overlap + role-cluster match +
  seniority distance + location compatibility. Available for every
  candidate/job from day one — this is what a brand-new user or job
  posting gets (cold start doesn't crash or return nothing, it just
  degrades to content-only, which is what you'd want).
- **Collaborative score**: item-item co-application — jobs frequently
  applied to by the same people are pulled toward each other, and
  symmetrically for candidates on the job→candidate side. Zero when there's
  no interaction history yet (new job, new candidate).
- **MMR re-ranking**: greedily re-orders the top candidates from the
  combined score to avoid recommending near-duplicate items back to back.
  See `experiments/experiment_log.md` "Run 1 vs Run 2" for the measured
  precision/diversity trade-off this bought.
- **Explanations**: every recommendation returns a `reasons` list built
  from the actual features that drove its score (shared skills, role
  match, location, seniority, or "similar people/jobs" from the
  collaborative signal) — not a generic template.

## Offline evaluation methodology

Chronological 80/20 train/test split (not random — see
`experiments/experiment_log.md` for why that matters). Metrics computed
identically for the hybrid model and the popularity baseline:

- **precision@10**: fraction of a candidate's held-out `apply` events that
  land in their top-10 recommendations (mirrored for job→candidate).
- **coverage@10**: fraction of the full job (or candidate) catalog that
  appears in *anyone's* top-10 — the direct instrument against
  "popularity collapse."
- **diversity@10**: mean pairwise skill-set dissimilarity within one
  person's own top-10 list — catches "10 near-duplicate recommendations"
  even when precision and coverage look fine.

Full numbers, the Run 1 → Run 2 (MMR) decision, and an explicit
offline-vs-expected-online-effect discussion are in
`experiments/experiment_log.md`. Read that before trusting the raw
multipliers (7x, 47x, etc.) as an online lift estimate — they're not.

## Serving path & SLO

- **SLO**: p95 latency ≤ 150ms per request (`SLO_MS` in `src/serving.py`).
- **Enforcement**: every model call runs inside a hard wall-clock timeout
  (`_run_with_timeout`); if it doesn't return in time (or raises, or is
  forced into a simulated outage), the service falls back to a
  precomputed popularity list and marks the response `degraded: true`.
  It never hangs or 500s to the caller.
- **Unknown IDs**: return a clean `error` field and empty
  `recommendations`, not an exception.
- **Why no FastAPI**: this sandbox has no network access to install
  external packages, so the API is a small stdlib `http.server` wrapper
  around `RecoService`, which itself has zero framework dependency. In a
  real deployment, swap the `Handler`/`serve()` functions at the bottom of
  `src/serving.py` for a FastAPI app that calls the same `RecoService`
  methods — no model or business logic changes needed.

## Hand-off: Recommendation API → Frontend

**Base contract** (JSON over HTTP):

```
GET /recommend/jobs?candidate_id=<id>&k=<n>
GET /recommend/candidates?job_id=<id>&k=<n>
```

**Response shape** (identical fields on both endpoints, item key differs):

```json
{
  "candidate_id": "U0010",
  "recommendations": [
    {"job_id": "J0323", "score": 0.8586, "reasons": ["shares skills: ...", "role area match (product)"]}
  ],
  "degraded": false,
  "error": null,
  "latency_ms": 5.7,
  "slo_ms": 150,
  "within_slo": true
}
```

Frontend integration notes:
- **Always render `reasons[0]`** at minimum — product requirement is
  explainability, not just a ranked list.
- **Check `degraded`** — if true, consider a lighter-weight UI treatment
  ("Trending now" instead of "Recommended for you") since these aren't
  personalized.
- **`error` is non-null only when the id is unknown** (e.g., brand-new
  candidate not yet in the catalog snapshot the service loaded) —
  `recommendations` will be `[]` in that case; don't treat it as a 500.
- Admin/test-only: `GET /admin/force_degrade?on=true|false` — do not wire
  this into production frontend code, it's for demoing the fallback path.

## Known gaps to pick up next (see experiment log for detail)

1. ALPHA (content/collab weight) and MMR λ were chosen by inspection, not
   grid search — worth a proper sweep on a validation slice.
2. MMR similarity is skill-Jaccard only; an embedding-based similarity
   (title + description text) would likely find a better precision/
   diversity frontier.
3. No online A/B test yet — offline precision numbers are a lower bound
   on relevance, not a lift estimate. See experiment log for the exact
   caveat before quoting these numbers to stakeholders.
4. The stdlib HTTP server is for this sandboxed demo only; production
   should run this behind FastAPI/uvicorn (or the team's standard
   service framework) with the same `RecoService` class underneath.
