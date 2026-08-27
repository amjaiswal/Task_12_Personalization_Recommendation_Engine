"""
recommender.py
--------------
Two-sided recommendation engine:
    candidate -> jobs      (what should this person apply to?)
    company/job -> candidates  (who should this job be shown to / sourced?)

Design (stated up front, per Stage B.1 "frame the problem & set the bar"):

  What "good" means:
    - Beats the popularity baseline on precision@k against held-out applies
    - Doesn't collapse to recommending the same 10 jobs to everyone
      (coverage) or the same 10 near-duplicate jobs to one person (diversity)
    - Every recommendation ships with a plain-English reason someone could
      sanity-check in a demo

  Approach: a hybrid of two signals, blended with a fixed weight (tuned
  once on the training split, not re-tuned per-eval-run to avoid leaking
  the test set into the model):

    1. Content score (cold-start friendly, always available):
       skill Jaccard overlap + cluster/title match + seniority distance +
       location match. This alone is what you'd ship on day 1 with zero
       interaction history.

    2. Collaborative score (needs interaction history, better once it
       exists): item-item co-application - jobs that tend to get applied
       to by the same people are "similar", so a candidate who applied to
       job A is nudged toward jobs that historically co-occur with A.
       Symmetric construction is used for candidates-for-a-job.

  final_score = ALPHA * content_score + (1 - ALPHA) * collab_score

  If collaborative data doesn't exist yet for an entity (new candidate/new
  job = cold start), collab_score is 0 and the model gracefully degrades
  to pure content-based ranking rather than crashing or returning nothing.
"""
import math
from collections import defaultdict, Counter

ALPHA = 0.55  # weight on content score vs collaborative score


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class HybridRecommender:
    def __init__(self, catalog, train_interactions):
        self.catalog = catalog
        self._build_content_index()
        self._build_collab_index(train_interactions)

    # ---------- content side ----------
    def _build_content_index(self):
        self.cand_skills = {cid: self.catalog.skill_set(c) for cid, c in self.catalog.candidates.items()}
        self.job_skills = {jid: self.catalog.skill_set(j) for jid, j in self.catalog.jobs.items()}

    def _content_score(self, cand, job):
        c, j = self.catalog.candidates[cand], self.catalog.jobs[job]
        skill_sim = jaccard(self.cand_skills[cand], self.job_skills[job])
        cluster_match = 1.0 if c["primary_cluster"] == j["primary_cluster"] else 0.0
        loc_match = 1.0 if c["location"] in (j["location"], "Remote") or j["location"] == "Remote" else 0.0
        sen_order = ["intern", "junior", "mid", "senior", "staff", "lead"]
        try:
            dist = abs(sen_order.index(c["seniority"]) - sen_order.index(j["seniority"]))
        except ValueError:
            dist = 2
        seniority_match = max(0.0, 1 - dist / (len(sen_order) - 1))
        score = 0.55 * skill_sim + 0.25 * cluster_match + 0.10 * loc_match + 0.10 * seniority_match
        reasons = []
        overlap = self.cand_skills[cand] & self.job_skills[job]
        if overlap:
            reasons.append(f"shares skills: {', '.join(sorted(overlap)[:4])}")
        if cluster_match:
            reasons.append(f"role area match ({c['primary_cluster']})")
        if loc_match:
            reasons.append("location compatible")
        if seniority_match >= 0.8:
            reasons.append("seniority level matches")
        return score, reasons

    # ---------- collaborative side ----------
    def _build_collab_index(self, interactions):
        # candidate -> set(job) they applied to (from TRAIN split only)
        self.cand_applied = defaultdict(set)
        job_cooccur = defaultdict(Counter)   # job -> {other_job: co-apply count}
        cand_cooccur = defaultdict(Counter)  # candidate -> {other_candidate: shared job count}
        job_applicants = defaultdict(set)

        for r in interactions:
            if r["event"] == "apply":
                self.cand_applied[r["candidate_id"]].add(r["job_id"])
                job_applicants[r["job_id"]].add(r["candidate_id"])

        for cand, jobs in self.cand_applied.items():
            jobs = list(jobs)
            for i in range(len(jobs)):
                for j in range(len(jobs)):
                    if i != j:
                        job_cooccur[jobs[i]][jobs[j]] += 1

        for job, cands in job_applicants.items():
            cands = list(cands)
            for i in range(len(cands)):
                for j in range(len(cands)):
                    if i != j:
                        cand_cooccur[cands[i]][cands[j]] += 1

        self.job_cooccur = job_cooccur
        self.cand_cooccur = cand_cooccur
        self.job_applicants = job_applicants

    def _collab_score_job(self, candidate_id, job_id):
        """How well does job_id fit given jobs this candidate already applied to?"""
        applied = self.cand_applied.get(candidate_id, set())
        if not applied:
            return 0.0, []
        related = self.job_cooccur.get(job_id, {})
        if not related:
            return 0.0, []
        raw = sum(related.get(j, 0) for j in applied)
        if raw == 0:
            return 0.0, []
        norm = raw / (raw + 3.0)  # smoothing so a single co-occurrence isn't overweighted
        return norm, [f"similar candidates who applied to {list(applied)[0]} also applied here"]

    def _collab_score_candidate(self, job_id, candidate_id):
        """How well does candidate_id fit job_id given who else applied to
        jobs this candidate has already touched (symmetric to the above)."""
        prior_applicants_for_job = self.job_applicants.get(job_id, set())
        related = self.cand_cooccur.get(candidate_id, {})
        if not related or not prior_applicants_for_job:
            return 0.0, []
        raw = sum(related.get(c, 0) for c in prior_applicants_for_job)
        if raw == 0:
            return 0.0, []
        norm = raw / (raw + 3.0)
        return norm, ["profile overlaps with candidates who succeeded in similar roles"]

    # ---------- diversification (MMR) ----------
    # First cut of this model (see experiments/experiment_log.md, run #1)
    # beat the popularity baseline on precision and coverage by a wide
    # margin but posted low intra-list diversity: the top-k for one person
    # tended to be five near-duplicate "Enterprise AE" postings, because
    # skill-overlap naturally clusters near-identical jobs at the top.
    # Maximal Marginal Relevance re-ranking fixes this directly: it's the
    # standard fix for "relevant but redundant" lists, and unlike raising k
    # or randomizing, it explicitly trades a controlled amount of precision
    # for diversity rather than degrading both.
    MMR_LAMBDA = 0.75  # weight on relevance vs (1 - similarity to already-picked)

    @staticmethod
    def _mmr_rerank(scored, skill_lookup, k, lam=MMR_LAMBDA):
        # scored: list of (score, item_id, reasons), already sorted desc
        pool = list(scored)
        selected = []
        while pool and len(selected) < k:
            if not selected:
                selected.append(pool.pop(0))
                continue
            best_idx, best_val = None, -1e9
            for idx, (s, item_id, reasons) in enumerate(pool):
                sim_to_selected = max(
                    jaccard(skill_lookup.get(item_id, set()), skill_lookup.get(sel_id, set()))
                    for _, sel_id, _ in selected
                )
                mmr_val = lam * s - (1 - lam) * sim_to_selected
                if mmr_val > best_val:
                    best_val, best_idx = mmr_val, idx
            selected.append(pool.pop(best_idx))
        return selected

    # ---------- public API ----------
    def recommend_jobs_for_candidate(self, candidate_id, k=10, exclude_applied=True, diversify=True):
        applied = self.cand_applied.get(candidate_id, set())
        scored = []
        for job_id in self.catalog.jobs:
            if exclude_applied and job_id in applied:
                continue
            c_score, c_reasons = self._content_score(candidate_id, job_id)
            cf_score, cf_reasons = self._collab_score_job(candidate_id, job_id)
            final = ALPHA * c_score + (1 - ALPHA) * cf_score
            scored.append((final, job_id, c_reasons + cf_reasons))
        scored.sort(key=lambda x: -x[0])
        # widen the candidate pool before re-ranking so MMR has real options
        # to trade against, not just the top-k it would've picked anyway
        pool = scored[: max(k * 4, k + 20)]
        final_list = self._mmr_rerank(pool, self.job_skills, k) if diversify else pool[:k]
        return [
            {"job_id": j, "score": round(s, 4), "reasons": r or ["broad match on available signals"]}
            for s, j, r in final_list
        ]

    def recommend_candidates_for_job(self, job_id, k=10, exclude_applied=True, diversify=True):
        already = self.job_applicants.get(job_id, set())
        scored = []
        for candidate_id in self.catalog.candidates:
            if exclude_applied and candidate_id in already:
                continue
            c_score, c_reasons = self._content_score(candidate_id, job_id)
            cf_score, cf_reasons = self._collab_score_candidate(job_id, candidate_id)
            final = ALPHA * c_score + (1 - ALPHA) * cf_score
            scored.append((final, candidate_id, c_reasons + cf_reasons))
        scored.sort(key=lambda x: -x[0])
        pool = scored[: max(k * 4, k + 20)]
        final_list = self._mmr_rerank(pool, self.cand_skills, k) if diversify else pool[:k]
        return [
            {"candidate_id": c, "score": round(s, 4), "reasons": r or ["broad match on available signals"]}
            for s, c, r in final_list
        ]
