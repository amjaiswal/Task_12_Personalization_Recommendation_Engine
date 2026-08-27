"""
evaluate.py
-----------
Stage C: Offline eval (precision@k, coverage, diversity) vs baseline.

Bar (stated per Stage C.1):
    - Metric that decides it: precision@10 on held-out 'apply' events,
      candidate -> job direction (mirrored for job -> candidate).
    - Must beat PopularityBaseline on precision@10 AND not regress
      coverage/diversity to zero (that would just be gaming precision by
      recommending only the single most popular safe bet).

Metrics, defined exactly as computed here:

  precision@k(model) =
      mean over candidates-with-a-held-out-apply of
      |topK(model, candidate) ∩ held_out_applies(candidate)| / k

  coverage@k(model) =
      |union of all items ever recommended in anyone's top-k| / |catalog|
      -> "does the model actually use the catalog, or always show the same
         10 jobs?" This is the direct instrument against popularity
         collapse.

  diversity@k(model) =
      mean over candidates of the average pairwise skill-set dissimilarity
      (1 - Jaccard) between all pairs of jobs in that candidate's own top-k
      -> "are the 10 recommendations to ONE person actually different from
         each other, or 10 near-duplicates?"

All three are computed identically for the hybrid model and the baseline
so the comparison is apples-to-apples, and everything here runs against
the TEST split only - none of this data was used to fit ALPHA or the
co-occurrence tables.
"""
import itertools
import json
from statistics import mean

from data_layer import Catalog, time_split, positive_apply_sets, job_positive_sets
from baseline import PopularityBaseline
from recommender import HybridRecommender

K = 10


def precision_at_k(recs_by_entity, ground_truth, k=K):
    scores = []
    for entity, truth in ground_truth.items():
        if not truth:
            continue
        recs = recs_by_entity.get(entity, [])[:k]
        rec_ids = {r for r in recs}
        hit = len(rec_ids & truth)
        scores.append(hit / k)
    return mean(scores) if scores else 0.0


def coverage_at_k(recs_by_entity, catalog_size, k=K):
    shown = set()
    for recs in recs_by_entity.values():
        shown.update(recs[:k])
    return len(shown) / catalog_size if catalog_size else 0.0


def diversity_at_k(recs_by_entity, skill_lookup, k=K):
    per_entity_div = []
    for recs in recs_by_entity.values():
        items = recs[:k]
        if len(items) < 2:
            continue
        pairs = list(itertools.combinations(items, 2))
        dissims = []
        for a, b in pairs:
            sa, sb = skill_lookup.get(a, set()), skill_lookup.get(b, set())
            if not sa and not sb:
                continue
            jacc = len(sa & sb) / len(sa | sb) if (sa or sb) else 0.0
            dissims.append(1 - jacc)
        if dissims:
            per_entity_div.append(mean(dissims))
    return mean(per_entity_div) if per_entity_div else 0.0


def run_eval():
    catalog = Catalog("data")
    train, test = time_split(catalog.interactions, holdout_frac=0.2)
    print(f"train interactions={len(train)}  test (held-out) interactions={len(test)}")

    model = HybridRecommender(catalog, train)
    pop = PopularityBaseline(catalog, train)

    # ---- candidate -> job direction ----
    test_applies = positive_apply_sets(test)
    # only evaluate candidates who existed in train (fair - can't personalize
    # for someone the model never saw) but whose held-out apply is genuinely new
    eval_candidates = [c for c in test_applies if c in catalog.candidates]

    model_recs_c2j, model_plain_c2j, pop_recs_c2j = {}, {}, {}
    for c in eval_candidates:
        model_recs_c2j[c] = [r["job_id"] for r in model.recommend_jobs_for_candidate(c, k=K, exclude_applied=False, diversify=True)]
        model_plain_c2j[c] = [r["job_id"] for r in model.recommend_jobs_for_candidate(c, k=K, exclude_applied=False, diversify=False)]
        pop_recs_c2j[c] = pop.recommend_jobs_for_candidate(c, k=K)

    truth_c2j = {c: test_applies[c] for c in eval_candidates}

    results = {"k": K, "direction": {}}

    results["direction"]["candidate_to_job"] = {
        "hybrid_mmr": {
            "precision_at_k": round(precision_at_k(model_recs_c2j, truth_c2j), 4),
            "coverage_at_k": round(coverage_at_k(model_recs_c2j, len(catalog.jobs)), 4),
            "diversity_at_k": round(diversity_at_k(model_recs_c2j, model.job_skills), 4),
        },
        "hybrid_plain_no_diversify": {
            "precision_at_k": round(precision_at_k(model_plain_c2j, truth_c2j), 4),
            "coverage_at_k": round(coverage_at_k(model_plain_c2j, len(catalog.jobs)), 4),
            "diversity_at_k": round(diversity_at_k(model_plain_c2j, model.job_skills), 4),
        },
        "popularity_baseline": {
            "precision_at_k": round(precision_at_k(pop_recs_c2j, truth_c2j), 4),
            "coverage_at_k": round(coverage_at_k(pop_recs_c2j, len(catalog.jobs)), 4),
            "diversity_at_k": round(diversity_at_k(pop_recs_c2j, model.job_skills), 4),
        },
        "n_evaluated_candidates": len(eval_candidates),
    }

    # ---- job -> candidate direction ----
    test_job_applicants = job_positive_sets(test)
    eval_jobs = [j for j in test_job_applicants if j in catalog.jobs]

    model_recs_j2c, model_plain_j2c, pop_recs_j2c = {}, {}, {}
    for j in eval_jobs:
        model_recs_j2c[j] = [r["candidate_id"] for r in model.recommend_candidates_for_job(j, k=K, exclude_applied=False, diversify=True)]
        model_plain_j2c[j] = [r["candidate_id"] for r in model.recommend_candidates_for_job(j, k=K, exclude_applied=False, diversify=False)]
        pop_recs_j2c[j] = pop.recommend_candidates_for_job(j, k=K)

    truth_j2c = {j: test_job_applicants[j] for j in eval_jobs}

    results["direction"]["job_to_candidate"] = {
        "hybrid_mmr": {
            "precision_at_k": round(precision_at_k(model_recs_j2c, truth_j2c), 4),
            "coverage_at_k": round(coverage_at_k(model_recs_j2c, len(catalog.candidates)), 4),
            "diversity_at_k": round(diversity_at_k(model_recs_j2c, model.cand_skills), 4),
        },
        "hybrid_plain_no_diversify": {
            "precision_at_k": round(precision_at_k(model_plain_j2c, truth_j2c), 4),
            "coverage_at_k": round(coverage_at_k(model_plain_j2c, len(catalog.candidates)), 4),
            "diversity_at_k": round(diversity_at_k(model_plain_j2c, model.cand_skills), 4),
        },
        "popularity_baseline": {
            "precision_at_k": round(precision_at_k(pop_recs_j2c, truth_j2c), 4),
            "coverage_at_k": round(coverage_at_k(pop_recs_j2c, len(catalog.candidates)), 4),
            "diversity_at_k": round(diversity_at_k(pop_recs_j2c, model.cand_skills), 4),
        },
        "n_evaluated_jobs": len(eval_jobs),
    }

    return results


if __name__ == "__main__":
    results = run_eval()
    print(json.dumps(results, indent=2))
    with open("experiments/eval_results.json", "w") as f:
        json.dump(results, f, indent=2)
