# Experiment Log — Personalization & Recommendation Engine (Task 12)

All numbers below are reproducible by running, in order, from the project root:

```
python3 data/generate_data.py      # regenerates data/*.csv (seeded, deterministic)
python3 src/evaluate.py            # writes experiments/eval_results.json
```

Data: 600 candidates, 350 jobs, 55 companies, 22,170 logged events
(view/apply/reject/hire), chronologically split 80/20 into train/test.
The test set is a genuinely later time window, not a random hold-out —
this matters because random splits leak future co-application patterns
into "held-out" data and make offline numbers look better than they'd be
online.

---

## What "good" means (Stage A.3 / B.1 / C.1 / D.1)

Recommendations that are **relevant** (precision@10 on held-out applies),
**diverse** (no popularity collapse — measured via coverage@10 and
intra-list diversity@10), **explainable** (every item ships a plain-English
reason), and **fast enough to serve** (p95 ≤ 150ms, including a safe
fallback when the model can't answer in time).

The baseline to beat: global popularity ranking (`src/baseline.py`) —
same top-10 for every candidate / every job, ranked by apply-count. This
is deliberately the "does nothing smart" reference point.

---

## Run 1 — Hybrid (content + co-application), no diversification

Model: `src/recommender.py`, `ALPHA=0.55` content-weight vs collaborative
co-occurrence weight (chosen once against the train split; not re-tuned
against test — that would leak the eval).

| Direction | Model | precision@10 | coverage@10 | diversity@10 |
|---|---|---|---|---|
| candidate→job | hybrid | 0.1617 | 0.8114 | 0.1142 |
| candidate→job | popularity baseline | 0.0210 | 0.0286 | 0.6844 |
| job→candidate | hybrid | 0.0425 | 0.7417 | 0.1183 |
| job→candidate | popularity baseline | 0.0009 | 0.0167 | 0.7372 |

**Reading this honestly:**
- Precision: hybrid beats baseline **7.7x** (candidate→job) and **47x**
  (job→candidate — the baseline is almost never right because a job's
  actual applicants are rarely "the most generically active candidates
  on the platform").
- Coverage: baseline uses **2.9%** of the job catalog across all
  candidates — textbook popularity collapse, exactly the failure mode
  this task brief calls out. Hybrid uses **81%**.
- Diversity: baseline's number (0.68) looks *better* than hybrid's (0.11)
  — but that's an artifact, not a win. The baseline shows every candidate
  the same 10 unrelated jobs, so of course they're "diverse" from each
  other; it's diverse because it isn't personalized at all. The problem
  worth fixing is the hybrid model's *low* diversity: it was ranking
  near-duplicate postings (same title, same company cluster) back-to-back
  for one person.

**Decision:** don't ship Run 1. Low intra-list diversity is a real UX
problem (five near-identical "Enterprise AE @ different company" rows for
one candidate) even though precision is strong.

---

## Run 2 — Hybrid + MMR re-ranking (shipped)

Added Maximal Marginal Relevance re-ranking (`_mmr_rerank` in
`src/recommender.py`, λ=0.75) on top of the same underlying scores: widen
the candidate pool to 4k+20 items, then greedily pick items that trade off
relevance against similarity to what's already been selected.

| Direction | Model | precision@10 | coverage@10 | diversity@10 |
|---|---|---|---|---|
| candidate→job | hybrid + MMR | 0.1519 | 0.8857 | 0.2374 |
| candidate→job | hybrid, no MMR | 0.1617 | 0.8114 | 0.1142 |
| candidate→job | popularity baseline | 0.0210 | 0.0286 | 0.6844 |
| job→candidate | hybrid + MMR | 0.0401 | 0.7950 | 0.2526 |
| job→candidate | hybrid, no MMR | 0.0425 | 0.7417 | 0.1183 |
| job→candidate | popularity baseline | 0.0009 | 0.0167 | 0.7372 |

**Trade-off, stated plainly:** MMR costs ~1–6% relative precision
(0.1617→0.1519, 0.0425→0.0401) and *buys* roughly 2x intra-list diversity
(0.1142→0.2374, 0.1183→0.2526) plus a coverage improvement as a side
effect (more of the catalog surfaces at all once duplicates stop crowding
out other reasonable options). This is the trade we want: a controlled,
measured precision cost in exchange for fixing a named, visible problem,
not a blind diversity injection that would also have wrecked precision.

**This is what's wired into `src/serving.py`** (`diversify=True` default).

---

## Offline vs. expected online effect (be honest about the gap)

These numbers are all **offline**, against historical applies. Two gaps to
flag before trusting them as an online lift estimate:

1. **Survivorship in the ground truth.** "Held-out apply" only tells us the
   candidate applied to something they *saw*. It says nothing about jobs
   they never saw but would have applied to if recommended — so
   precision@10 here is a lower bound on relevance, not a promise of a 7x
   online conversion lift. The only way to close this gap is an online
   A/B test comparing apply-rate on hybrid-served vs. popularity-served
   traffic, held out for at least one full "typical time-to-apply" window
   (this log's data shows most applies land within 24h of a view, but
   hire/reject outcomes take up to 10 days — the A/B window should cover
   that tail too).
2. **Synthetic data ceiling.** This dataset is generated (see
   `data/generate_data.py`) with a known fit function driving apply
   probability, so the hybrid model is partly "recovering" a formula that
   resembles its own scoring logic. On real PlaceMux logs, expect the
   *absolute* precision numbers to be lower and the baseline gap to be
   real but likely narrower than 7x-47x. Treat the qualitative finding
   (personalization beats popularity, MMR meaningfully improves diversity
   for a small precision cost) as robust; treat the exact multipliers as
   specific to this synthetic log.

---

## Serving path (Stage D)

- SLO: p95 ≤ 150ms per `src/serving.py`. Measured in
  `tests/test_serving_latency.py` over 150 simulated requests:
  - Normal path: p50=2.8ms, p95=3.5ms, p99=3.9ms — comfortably inside SLO
    (headroom exists for real network/serialization overhead a stdlib
    demo server doesn't have).
  - Forced-outage path (model call made to raise inside the timeout
    wrapper): still resolves via the popularity-baseline fallback, still
    within SLO, and every response carries `degraded: true` so callers
    (frontend, monitoring) can tell the difference — it never hangs, times
    out to the caller, or 500s.
  - Unknown candidate/job id: handled as a clean 200 with
    `error: "unknown_candidate_id"` and an empty recommendation list,
    not an exception.

## Known limitations / next iteration

- Cold-start jobs/candidates with zero interaction history get
  content-only scores (collab component is 0) — reasonable, but not
  validated against a true zero-history holdout in this pass.
- MMR similarity uses skill-set Jaccard only; a richer embedding-based
  similarity (title + description) would likely produce a better
  diversity/precision frontier than the current one.
- ALPHA=0.55 and MMR λ=0.75 were chosen by inspection against the train
  split, not grid-searched — a follow-up pass should sweep both against a
  validation slice (carved out of train, not test) before the next
  production push.
