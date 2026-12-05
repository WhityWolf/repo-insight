"""
Simulated participants against the deployed web app: log in, turn on test mode
(so votes are flagged and stay out of the analysis), open a repo, ask, vote.
Needs accounts <prefix>01..NN created with `python -m app.users add ... --admin
--password X` and that password in LOADTEST_PASSWORD (.env is read).

    python scripts/loadtest/loadtest.py https://site --users 20 --questions 8 --think 120 180
    python scripts/loadtest/loadtest.py https://site --users 20 --questions 3 --waves

--waves: everyone asks at once, the next wave starting when the last one ended.
Otherwise each user pauses a random --think seconds between questions.
"""
import argparse
import asyncio
import json
import os
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv

QUESTIONS = [
    "Who authored the most commits?",
    "Which pull requests were merged most recently?",
    "What were the main topics of the recent issues?",
    "Which files were modified most often?",
    "Who reviewed the most pull requests?",
    "Summarize the recent development activity of this project.",
    "Which issues are still open and what are they about?",
    "Which contributors worked on the same files?",
]
# How a pipeline failure reaches the participant (app/main.py, app/pipelines.py).
FAILED_ANSWER = ("erro interno", "couldn't get an answer")

samples: dict[str, list[float]] = {}
outcomes: Counter = Counter()
failed_answers: list[dict] = []


def record(step: str, seconds: float, outcome: str) -> None:
    samples.setdefault(step, []).append(seconds)
    outcomes[f"{step} {outcome}"] += 1


async def call(client: httpx.AsyncClient, step: str, method: str, path: str, **kwargs):
    """Returns the JSON body on 2xx, None otherwise; records time and outcome either way."""
    start = time.perf_counter()
    try:
        response = await client.request(method, path, **kwargs)
    except httpx.HTTPError as e:
        record(step, time.perf_counter() - start, type(e).__name__)
        return None
    outcome = str(response.status_code)
    try:
        body = response.json()
    except ValueError:
        body = None
    if response.status_code >= 400 and isinstance(body, dict) and body.get("code"):
        outcome += f" {body['code']}"
    record(step, time.perf_counter() - start, outcome)
    return body if response.is_success else None


class User:
    def __init__(self, base_url: str, login: str, password: str):
        self.login, self.password = login, password
        self.client = httpx.AsyncClient(base_url=base_url, timeout=httpx.Timeout(900, connect=30))

    async def enter(self) -> bool:
        body = {"login": self.login, "password": self.password}
        if await call(self.client, "login", "POST", "/api/login", json=body) is None:
            return False
        return await call(self.client, "test_mode", "POST", "/api/test-mode", json={"enabled": True}) is not None

    async def open_repo(self, slug: str, timeout: float = 300) -> bool:
        start = time.perf_counter()
        if await call(self.client, "select_request", "POST", "/api/select", json={"slug": slug}) is None:
            return False
        while time.perf_counter() - start < timeout:
            await asyncio.sleep(2)
            response = await self.client.get("/api/session")
            status = response.json().get("status") if response.is_success else None
            if status in ("ready", "error"):
                record("open_repo", time.perf_counter() - start, status)
                return status == "ready"
        record("open_repo", time.perf_counter() - start, "timeout")
        return False

    async def ask(self) -> None:
        question = random.choice(QUESTIONS)
        turn = await call(self.client, "chat", "POST", "/api/chat", json={"message": question})
        if turn is None:
            return
        for card in turn["answers"]:
            if any(marker in card["text"] for marker in FAILED_ANSWER):
                outcomes[f"failed answer {card.get('pipeline')}"] += 1
                failed_answers.append({"user": self.login, "pipeline": card.get("pipeline"), "text": card["text"][:300]})
        vote = {"turn_id": turn["turn_id"], "verdict": random.choice(["a", "b", "tie"])}
        await call(self.client, "vote", "POST", "/api/vote", json=vote)


def percentile(sorted_values: list[float], p: float) -> float:
    return sorted_values[min(len(sorted_values) - 1, int(len(sorted_values) * p))]


def report(args, wall: float) -> None:
    print(f"\n{args.users} users, {wall:.0f}s\n")
    print(f"{'step':16s}{'n':>5s}{'p50':>9s}{'p95':>9s}{'max':>9s}")
    summary = {}
    for step, values in samples.items():
        values = sorted(values)
        summary[step] = {"n": len(values), "p50": percentile(values, 0.5), "p95": percentile(values, 0.95), "max": values[-1]}
        print(f"{step:16s}{len(values):5d}{summary[step]['p50']:8.1f}s{summary[step]['p95']:8.1f}s{values[-1]:8.1f}s")
    print("\noutcomes:")
    for outcome, n in sorted(outcomes.items()):
        print(f"  {n:5d}  {outcome}")
    out = Path(args.out or f"data/loadtest/{datetime.now():%Y%m%d-%H%M%S}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "args": vars(args), "wall_seconds": wall, "summary": summary, "outcomes": outcomes,
        "failed_answers": failed_answers, "samples": samples,
    }, indent=1))
    print(f"\nsaved to {out}")


async def main(args) -> None:
    load_dotenv(".env")
    password = os.environ["LOADTEST_PASSWORD"]
    users = [User(args.base_url, f"{args.prefix}{i:02d}", password) for i in range(1, args.users + 1)]
    start = time.perf_counter()

    entered = await asyncio.gather(*(u.enter() for u in users))
    users = [u for u, ok in zip(users, entered) if ok]
    if not users:
        print("no user could log in")
        print(dict(outcomes))
        return
    listing = (await users[0].client.get("/api/repos")).json()["repos"]
    slugs = args.slugs.split(",") if args.slugs else [r["slug"] for r in listing][:args.max_repos]
    print(f"{len(users)} users logged in; repos: {slugs}", flush=True)

    # Spread evenly over the repos, all opening at once: the cold-start case.
    opened = await asyncio.gather(*(u.open_repo(slugs[i % len(slugs)]) for i, u in enumerate(users)))
    users = [u for u, ok in zip(users, opened) if ok]
    print(f"{len(users)} users in a repo after {time.perf_counter() - start:.0f}s", flush=True)

    if args.waves:
        for wave in range(args.questions):
            await asyncio.gather(*(u.ask() for u in users))
            print(f"wave {wave + 1}/{args.questions} done at {time.perf_counter() - start:.0f}s", flush=True)
    else:
        async def loop(user: User) -> None:
            for n in range(args.questions):
                await user.ask()
                if n < args.questions - 1:
                    await asyncio.sleep(random.uniform(*args.think))

        await asyncio.gather(*(loop(u) for u in users))

    for user in users:
        await user.client.post("/api/logout")
        await user.client.aclose()
    report(args, time.perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base_url")
    parser.add_argument("--users", type=int, default=20)
    parser.add_argument("--questions", type=int, default=2)
    parser.add_argument("--think", type=float, nargs=2, default=[120, 180], metavar=("MIN", "MAX"))
    parser.add_argument("--waves", action="store_true")
    parser.add_argument("--prefix", default="loadtest")
    parser.add_argument("--max-repos", type=int, default=6)
    parser.add_argument("--slugs", help="comma-separated; default: the first --max-repos in the library")
    parser.add_argument("--out")
    asyncio.run(main(parser.parse_args()))
