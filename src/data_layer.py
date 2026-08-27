"""
data_layer.py
-------------
Loads the logged CSVs and builds the feature/interaction structures shared
across the baseline, the recommender, offline eval, and the serving path.
Kept in one place so every consumer sees identical features -> no
train/serve skew between eval numbers and what the API actually returns.
"""
import csv
from collections import defaultdict


def _read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


class Catalog:
    """Holds candidates, jobs, companies and the raw interaction log."""

    def __init__(self, data_dir="data"):
        self.candidates = {r["candidate_id"]: r for r in _read_csv(f"{data_dir}/candidates.csv")}
        self.jobs = {r["job_id"]: r for r in _read_csv(f"{data_dir}/jobs.csv")}
        self.companies = {r["company_id"]: r for r in _read_csv(f"{data_dir}/companies.csv")}
        self.interactions = _read_csv(f"{data_dir}/interactions.csv")
        for r in self.interactions:
            r["skills_cand"] = self.candidates[r["candidate_id"]]["skills"]
            r["skills_job"] = self.jobs[r["job_id"]]["skills"]

    def jobs_for_company(self, company_id):
        return [j for j in self.jobs.values() if j["company_id"] == company_id]

    @staticmethod
    def skill_set(entity):
        return set(s for s in entity["skills"].split(";") if s)


def time_split(interactions, holdout_frac=0.2):
    """Chronological split (not random) - held-out data is genuinely
    'in the future' relative to training, as it would be in production."""
    ordered = sorted(interactions, key=lambda r: r["ts"])
    cut = int(len(ordered) * (1 - holdout_frac))
    return ordered[:cut], ordered[cut:]


def positive_apply_sets(interactions):
    """candidate_id -> set(job_id) for 'apply' events (used as ground-truth
    relevance for precision@k: did we rank something the candidate actually
    acted on?)."""
    out = defaultdict(set)
    for r in interactions:
        if r["event"] == "apply":
            out[r["candidate_id"]].add(r["job_id"])
    return out


def job_positive_sets(interactions):
    """job_id -> set(candidate_id) for 'apply' events, used as ground truth
    on the company->candidates side (a job 'received' an applicant)."""
    out = defaultdict(set)
    for r in interactions:
        if r["event"] == "apply":
            out[r["job_id"]].add(r["candidate_id"])
    return out
