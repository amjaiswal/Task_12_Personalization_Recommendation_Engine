"""
baseline.py
-----------
The baseline every candidate recommendation must beat: rank by global
popularity (apply-count), identical for every user. This is intentionally
"the thing that causes popularity collapse" so the offline eval can show,
in numbers, why we need something smarter.
"""
from collections import Counter


class PopularityBaseline:
    def __init__(self, catalog, interactions):
        self.catalog = catalog
        job_applies = Counter(r["job_id"] for r in interactions if r["event"] == "apply")
        job_views = Counter(r["job_id"] for r in interactions if r["event"] == "view")
        # score = applies with a small view-based smoothing so zero-apply
        # jobs aren't all tied at 0
        self.job_rank = sorted(
            catalog.jobs.keys(),
            key=lambda j: (job_applies.get(j, 0), job_views.get(j, 0)),
            reverse=True,
        )

        cand_applies = Counter(r["candidate_id"] for r in interactions if r["event"] == "apply")
        cand_views = Counter(r["candidate_id"] for r in interactions if r["event"] == "view")
        self.candidate_rank = sorted(
            catalog.candidates.keys(),
            key=lambda c: (cand_applies.get(c, 0), cand_views.get(c, 0)),
            reverse=True,
        )

    def recommend_jobs_for_candidate(self, candidate_id, k=10):
        return self.job_rank[:k]

    def recommend_candidates_for_job(self, job_id, k=10):
        return self.candidate_rank[:k]
