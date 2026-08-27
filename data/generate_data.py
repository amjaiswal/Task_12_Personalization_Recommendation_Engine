"""
generate_data.py
-----------------
Generates a "logged interaction" dataset that stands in for PlaceMux's real
event stream (candidate/job views, applies, rejects, hires). This is used
instead of a hand-curated toy sample so that the recommender and evaluator
are exercised the same way they would be against production logs:

  - noisy, skewed (popularity long-tail), time-ordered
  - contains negative signal (rejects) as well as positive signal (applies/hires)
  - has enough candidates/jobs that popularity-only and cold-start effects
    actually show up in the metrics

Run:
    python3 data/generate_data.py

Outputs (all under data/):
    candidates.csv   - candidate_id, skills, seniority, location, years_exp
    jobs.csv         - job_id, company_id, title, skills, seniority, location, salary_band
    companies.csv    - company_id, name, industry
    interactions.csv - candidate_id, job_id, event, ts   (event in view/apply/reject/hire)
"""
import csv
import random
from datetime import datetime, timedelta

random.seed(42)

N_CANDIDATES = 600
N_JOBS = 350
N_COMPANIES = 55

SKILL_POOL = [
    "python", "java", "javascript", "typescript", "react", "node", "sql",
    "aws", "gcp", "azure", "docker", "kubernetes", "spark", "airflow",
    "pytorch", "tensorflow", "nlp", "computer-vision", "django", "flask",
    "go", "rust", "c++", "android", "ios", "swift", "kotlin", "graphql",
    "terraform", "ci-cd", "product-management", "figma", "sales",
    "salesforce", "excel", "tableau", "powerbi", "recruiting", "hr-ops",
    "content-writing", "seo", "accounting", "finance-modeling",
]

SENIORITY = ["intern", "junior", "mid", "senior", "staff", "lead"]
LOCATIONS = ["Pune", "Bengaluru", "Mumbai", "Hyderabad", "Remote", "Delhi-NCR", "Chennai"]
INDUSTRIES = ["fintech", "saas", "ecommerce", "healthtech", "edtech", "gaming", "logistics"]

TITLE_BY_CLUSTER = {
    "backend": ["Backend Engineer", "Platform Engineer", "SDE - Backend"],
    "frontend": ["Frontend Engineer", "React Developer", "UI Engineer"],
    "data": ["Data Scientist", "ML Engineer", "Data Analyst", "MLOps Engineer"],
    "mobile": ["Android Engineer", "iOS Engineer", "Mobile Engineer"],
    "product": ["Product Manager", "Associate PM", "Senior PM"],
    "sales": ["Account Executive", "Sales Development Rep", "Enterprise AE"],
    "hr": ["HR Business Partner", "Talent Acquisition Specialist", "Recruiter"],
    "finance": ["Financial Analyst", "Accountant", "FP&A Analyst"],
}

CLUSTER_SKILLS = {
    "backend": ["python", "java", "go", "sql", "aws", "docker", "kubernetes", "ci-cd"],
    "frontend": ["javascript", "typescript", "react", "graphql", "figma"],
    "data": ["python", "sql", "spark", "airflow", "pytorch", "tensorflow", "nlp", "tableau"],
    "mobile": ["android", "ios", "swift", "kotlin"],
    "product": ["product-management", "figma", "sql", "tableau"],
    "sales": ["sales", "salesforce", "excel"],
    "hr": ["recruiting", "hr-ops", "excel"],
    "finance": ["accounting", "finance-modeling", "excel", "powerbi"],
}

CLUSTERS = list(TITLE_BY_CLUSTER.keys())


def sample_skills(cluster, k_range=(3, 6)):
    base = CLUSTER_SKILLS[cluster]
    k = random.randint(*k_range)
    picked = set(random.sample(base, min(k, len(base))))
    # small chance of a cross-cluster skill (people aren't purely one archetype)
    if random.random() < 0.3:
        picked.add(random.choice(SKILL_POOL))
    return sorted(picked)


def gen_companies():
    rows = []
    for i in range(N_COMPANIES):
        rows.append({
            "company_id": f"C{i:03d}",
            "name": f"Company_{i:03d}",
            "industry": random.choice(INDUSTRIES),
        })
    return rows


def gen_candidates():
    rows = []
    for i in range(N_CANDIDATES):
        cluster = random.choice(CLUSTERS)
        years = max(0, int(random.gauss(4, 3)))
        seniority = SENIORITY[min(len(SENIORITY) - 1, years // 2)]
        rows.append({
            "candidate_id": f"U{i:04d}",
            "primary_cluster": cluster,
            "skills": ";".join(sample_skills(cluster)),
            "seniority": seniority,
            "years_exp": years,
            "location": random.choice(LOCATIONS),
        })
    return rows


def gen_jobs(companies):
    rows = []
    # Zipf-like popularity: a handful of jobs (big brands) get disproportionate
    # attention later in interactions.csv - this is what makes "popularity
    # collapse" a real failure mode to test against, not a strawman.
    for i in range(N_JOBS):
        cluster = random.choice(CLUSTERS)
        company = random.choice(companies)
        years = max(0, int(random.gauss(3, 2)))
        seniority = SENIORITY[min(len(SENIORITY) - 1, years // 2)]
        rows.append({
            "job_id": f"J{i:04d}",
            "company_id": company["company_id"],
            "title": random.choice(TITLE_BY_CLUSTER[cluster]),
            "primary_cluster": cluster,
            "skills": ";".join(sample_skills(cluster)),
            "seniority": seniority,
            "location": random.choice(LOCATIONS),
            "salary_band": random.choice(["L1", "L2", "L3", "L4"]),
        })
    return rows


def skill_overlap(a, b):
    sa, sb = set(a.split(";")), set(b.split(";"))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def gen_interactions(candidates, jobs):
    rows = []
    start = datetime(2026, 1, 1)

    # Zipfian job popularity weights, independent of fit, to simulate real
    # platform dynamics (a few jobs/brands get most of the traffic).
    job_weights = [1.0 / (rank + 1) ** 0.9 for rank in range(len(jobs))]
    random.shuffle(job_weights)

    for c in candidates:
        n_events = random.randint(4, 25)
        # candidate scans a working set weighted by fit + a popularity prior
        scored = []
        for j, w in zip(jobs, job_weights):
            fit = skill_overlap(c["skills"], j["skills"])
            fit += 0.3 if c["primary_cluster"] == j["primary_cluster"] else 0
            fit += 0.15 if c["location"] in (j["location"], "Remote") else 0
            score = 0.6 * fit + 0.4 * w
            scored.append((score, j))
        scored.sort(key=lambda x: -x[0])
        # 70% of what they see is "relevant-ish" top of the ranked list,
        # 30% is exploration further down (so the log isn't a perfect oracle)
        pool = scored[:40]
        random.shuffle(pool)
        chosen = pool[:n_events]

        t = start + timedelta(days=random.randint(0, 150))
        for score, j in chosen:
            t += timedelta(hours=random.randint(1, 48))
            rows.append({"candidate_id": c["candidate_id"], "job_id": j["job_id"],
                         "event": "view", "ts": t.isoformat()})
            fit = skill_overlap(c["skills"], j["skills"])
            apply_prob = min(0.85, 0.15 + fit * 1.2)
            if random.random() < apply_prob:
                t += timedelta(hours=random.randint(1, 24))
                rows.append({"candidate_id": c["candidate_id"], "job_id": j["job_id"],
                             "event": "apply", "ts": t.isoformat()})
                # company side outcome
                t += timedelta(days=random.randint(1, 10))
                outcome = "hire" if random.random() < min(0.35, fit) else "reject"
                rows.append({"candidate_id": c["candidate_id"], "job_id": j["job_id"],
                             "event": outcome, "ts": t.isoformat()})
    rows.sort(key=lambda r: r["ts"])
    return rows


def main():
    companies = gen_companies()
    candidates = gen_candidates()
    jobs = gen_jobs(companies)
    interactions = gen_interactions(candidates, jobs)

    def write(path, rows, fields):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    write("data/companies.csv", companies, ["company_id", "name", "industry"])
    write("data/candidates.csv", candidates,
          ["candidate_id", "primary_cluster", "skills", "seniority", "years_exp", "location"])
    write("data/jobs.csv", jobs,
          ["job_id", "company_id", "title", "primary_cluster", "skills", "seniority", "location", "salary_band"])
    write("data/interactions.csv", interactions, ["candidate_id", "job_id", "event", "ts"])

    print(f"companies={len(companies)} candidates={len(candidates)} jobs={len(jobs)} "
          f"interactions={len(interactions)}")


if __name__ == "__main__":
    main()
