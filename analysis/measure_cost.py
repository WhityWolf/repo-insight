"""Measure real Claude token usage (and cost) per question for each pipeline.

Runs a few golden questions through eval_ragas.build_eval_pipelines() (the
RAGAS corpus: Neo4j graph + Postgres), one at a time, recording every LLM
call's usage_metadata via a LangChain callback. Thinking tokens are billed
as output and are included in output_tokens.

Run from the package root:
    python analysis/measure_cost.py [q01 q05 ...] [vector graph ...]
Writes results/cost/<timestamp>.jsonl and prints a per-pipeline summary.
"""
import json
import statistics
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path

sys.path.insert(0, "src/repo_insight")

from langchain_core.callbacks import BaseCallbackHandler  # noqa: E402
from langchain_core.tracers.context import register_configure_hook  # noqa: E402

import config  # noqa: E402
from eval_ragas import PIPELINES, build_eval_pipelines, load_golden  # noqa: E402

# US$ per million tokens, Claude Opus 5.5 (Anthropic pricing as of 2026-11-03).
PRICE = {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00}
DEFAULT_IDS = ["q01", "q05", "q12", "q14", "q22", "q27", "q33", "q40"]


class UsageCounter(BaseCallbackHandler):
    def __init__(self):
        self.calls = []

    def on_llm_end(self, response, **kwargs):
        for gens in response.generations:
            for gen in gens:
                msg = getattr(gen, "message", None)
                usage = getattr(msg, "usage_metadata", None)
                if usage:
                    details = usage.get("input_token_details") or {}
                    self.calls.append({
                        "input_tokens": usage.get("input_tokens", 0),
                        "output_tokens": usage.get("output_tokens", 0),
                        "cache_read": details.get("cache_read", 0) or 0,
                        "cache_write": details.get("cache_creation", 0) or 0,
                    })


_var: ContextVar = ContextVar("usage_counter", default=None)
register_configure_hook(_var, inheritable=True)


@contextmanager
def counting():
    counter = UsageCounter()
    token = _var.set(counter)
    try:
        yield counter
    finally:
        _var.reset(token)


def cost(calls: list[dict]) -> float:
    total = 0.0
    for c in calls:
        # usage_metadata.input_tokens already includes cached tokens
        uncached = c["input_tokens"] - c["cache_read"] - c["cache_write"]
        total += (uncached * PRICE["input"] + c["cache_read"] * PRICE["cache_read"]
                  + c["cache_write"] * PRICE["cache_write"] + c["output_tokens"] * PRICE["output"]) / 1e6
    return total


def main():
    ids = [a for a in sys.argv[1:] if a.startswith("q")] or DEFAULT_IDS
    pipelines = [a for a in sys.argv[1:] if a in PIPELINES] or PIPELINES
    golden = {g["id"]: g for g in load_golden("eval/golden.jsonl")}
    items = [golden[i] for i in ids]
    print(f"model={config.ANTHROPIC_MODEL} effort={config.LLM_EFFORT} questions={ids}")
    asks = build_eval_pipelines(pipelines)

    out = Path("results/cost") / f"{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(out, "w", encoding="utf-8") as f:
        for item in items:
            for pipeline in pipelines:
                start = time.time()
                with counting() as counter:
                    try:
                        result = asks[pipeline](item["question"])
                        error = result.get("error")
                    except Exception as e:  # keep going: a failed run still cost tokens
                        result, error = {}, f"exception: {e}"
                row = {
                    "id": item["id"], "category": item["category"], "pipeline": pipeline,
                    "route": result.get("route"), "error": error,
                    "seconds": round(time.time() - start, 1),
                    "llm_calls": len(counter.calls),
                    "input_tokens": sum(c["input_tokens"] for c in counter.calls),
                    "output_tokens": sum(c["output_tokens"] for c in counter.calls),
                    "cost_usd": round(cost(counter.calls), 5),
                    "calls": counter.calls,
                }
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"{item['id']} {pipeline:9} calls={row['llm_calls']} in={row['input_tokens']:>6} "
                      f"out={row['output_tokens']:>5} US${row['cost_usd']:.4f} {row['seconds']}s"
                      + (f" route={row['route']}" if row["route"] else "") + (f" ERR {error}" if error else ""))

    print(f"\nSaved to {out}\n")
    print(f"{'pipeline':10}{'calls':>7}{'in (med)':>10}{'out (med)':>11}{'US$ mean':>11}{'US$ median':>13}{'s (med)':>9}")
    for p in pipelines:
        r = [x for x in rows if x["pipeline"] == p]
        print(f"{p:10}{statistics.mean(x['llm_calls'] for x in r):>7.1f}"
              f"{statistics.median(x['input_tokens'] for x in r):>10.0f}"
              f"{statistics.median(x['output_tokens'] for x in r):>11.0f}"
              f"{statistics.mean(x['cost_usd'] for x in r):>11.4f}"
              f"{statistics.median(x['cost_usd'] for x in r):>13.4f}"
              f"{statistics.median(x['seconds'] for x in r):>9.1f}")
    print(f"\nTotal spent on this measurement: US${sum(x['cost_usd'] for x in rows):.2f}")


if __name__ == "__main__":
    main()
