"""Reproduces the vote analysis of the human evaluation from
human_data/votes.csv (built by export_votes.py).

For each slice (P2; P2 without the most active participant; P1+P2; P1+P2
without them), prints per pipeline: comparisons, wins, losses, ties, "both
bad", win rate = W / (W + L), and the Bradley-Terry strength with a 95%
bootstrap confidence interval.

Bradley-Terry, as described in the thesis:
  - ties count as half a win for each side;
  - "both bad" votes are excluded;
  - light regularization (Gaussian prior on the strengths, std. dev. PRIOR_SIGMA);
  - strengths on a log scale, centred on the mean (0 = average);
  - 95% CI from N_BOOT bootstrap resamples of the votes (fixed seed).

Usage (from the package root; standard library only):
    python analysis/analyze_votes.py
"""
import csv
import math
import random
from collections import Counter

INPUT = "human_data/votes.csv"
PIPELINES = ["vector", "graph", "adaptive"]
NAMES = {"vector": "Vector", "graph": "Graph", "adaptive": "Adaptive"}
PRIOR_SIGMA = 1.0
N_BOOT = 2000
SEED = 42


def load() -> list[dict]:
    with open(INPUT, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def counts(votes: list[dict]) -> dict:
    c = {p: Counter() for p in PIPELINES}
    for v in votes:
        a, b, verdict = v["pipeline_a"], v["pipeline_b"], v["verdict"]
        for p in (a, b):
            c[p]["comparisons"] += 1
        if verdict == "tie":
            c[a]["ties"] += 1
            c[b]["ties"] += 1
        elif verdict == "both_bad":
            c[a]["both_bad"] += 1
            c[b]["both_bad"] += 1
        else:
            winner, loser = (a, b) if verdict == "a" else (b, a)
            c[winner]["wins"] += 1
            c[loser]["losses"] += 1
    return c


def bradley_terry(votes: list[dict]) -> dict:
    """Penalized maximum likelihood by gradient ascent."""
    games = []  # (i, j, score of i), score in {1, 0.5, 0}
    for v in votes:
        a, b, verdict = v["pipeline_a"], v["pipeline_b"], v["verdict"]
        if verdict == "both_bad":
            continue
        score = {"a": 1.0, "b": 0.0, "tie": 0.5}[verdict]
        games.append((a, b, score))
    beta = {p: 0.0 for p in PIPELINES}
    for _ in range(2000):
        grad = {p: -beta[p] / PRIOR_SIGMA ** 2 for p in PIPELINES}
        for i, j, s in games:
            prob = 1.0 / (1.0 + math.exp(-(beta[i] - beta[j])))
            grad[i] += s - prob
            grad[j] -= s - prob
        for p in PIPELINES:
            beta[p] += 0.05 * grad[p]
    mean = sum(beta.values()) / len(beta)
    return {p: beta[p] - mean for p in PIPELINES}


def interval(votes: list[dict]) -> dict:
    rng = random.Random(SEED)
    samples = {p: [] for p in PIPELINES}
    for _ in range(N_BOOT):
        resample = [rng.choice(votes) for _ in votes]
        for p, b in bradley_terry(resample).items():
            samples[p].append(b)
    ci = {}
    for p, xs in samples.items():
        xs.sort()
        ci[p] = (xs[int(0.025 * N_BOOT)], xs[int(0.975 * N_BOOT) - 1])
    return ci


def report(title: str, votes: list[dict]) -> None:
    print(f"\n== {title}: {len(votes)} votes, "
          f"{len({v['participant'] for v in votes})} participants ==")
    c = counts(votes)
    bt = bradley_terry(votes)
    ci = interval(votes)
    print(f"{'Pipeline':12}{'Comp':>6}{'W':>4}{'L':>4}{'T':>4}{'BB':>4}{'Rate':>7}   BT strength [95% CI]")
    for p in PIPELINES:
        k = c[p]
        decisive = k["wins"] + k["losses"]
        rate = k["wins"] / decisive if decisive else float("nan")
        print(f"{NAMES[p]:12}{k['comparisons']:>6}{k['wins']:>4}{k['losses']:>4}"
              f"{k['ties']:>4}{k['both_bad']:>4}{rate:>7.2f}   "
              f"{bt[p]:+.2f} [{ci[p][0]:+.2f}; {ci[p][1]:+.2f}]")


def main() -> None:
    votes = load()
    p2 = [v for v in votes if v["period"] == "P2"]
    most_active = Counter(v["participant"] for v in p2).most_common(1)[0][0]
    report("P2", p2)
    report(f"P2 without the most active participant ({most_active})",
           [v for v in p2 if v["participant"] != most_active])
    report("P1 + P2", votes)
    report("P1 + P2 without the most active participant",
           [v for v in votes if v["participant"] != most_active])


if __name__ == "__main__":
    main()
