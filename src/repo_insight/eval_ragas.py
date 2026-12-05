"""
RAGAS evaluation of all five pipelines (Vector, Graph, SQL, Hybrid, Adaptive
Hybrid) against a hand-built golden set — research.md's recommended metrics
(Faithfulness, Answer Relevancy, Context Precision, Context Recall), for direct
comparison with the original HybridRAG paper's numbers.

Two phases, run separately so the expensive one isn't repeated:

  generate  runs every golden question through every pipeline (single-shot, no
            chat history — the same chains the CLI REPLs use) and saves
            question/answer/contexts/reference per pipeline to a responses file.
  score     runs RAGAS over a responses file and writes per-question scores +
            a per-pipeline summary. Re-scoring (e.g. with a different judge
            model) never re-queries the pipelines.

  references  helper for *building* the golden set: runs each item's optional
              reference_sql / reference_cypher (no LLM) and prints the rows, so
              structural references come from the data rather than memory.

What counts as a "retrieved context" per pipeline:
  vector   one string per retrieved parent document (build_vector_retriever(as_list=True))
  graph    the generated Cypher, then one JSON string per result row
  sql      the generated SQL, then one JSON string per result row
  hybrid   vector documents + the graph side's query and rows
  adaptive whatever the routed pipeline retrieved (route recorded alongside)
A pipeline that failed to run its query (blocked/execution error) gets [] — its
context metrics then score 0/NaN, which is the honest outcome, not a bug.

The corpus must stay frozen between building the golden set and running
generate: re-ingesting shifts config.SINCE and invalidates the references.

Run from the repo root:
  python src/repo_insight/eval_ragas.py references
  python src/repo_insight/eval_ragas.py generate [--pipelines vector graph ...] [--limit N]
  python src/repo_insight/eval_ragas.py score results/ragas/<run>_responses.jsonl
"""
import argparse
import json
import math
import sys
import types
from datetime import datetime
from pathlib import Path

import config

PIPELINES = ["vector", "graph", "sql", "hybrid", "adaptive"]


# ---------------------------------------------------------------------------
# Golden set
# ---------------------------------------------------------------------------

def load_golden(path: str) -> list[dict]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            item = json.loads(line)
            if not item.get("question"):
                raise ValueError(f"{path}:{line_no}: missing 'question'")
            items.append(item)
    return items


def show_references(golden: list[dict]):
    from query_graph import load_graph, run_cypher
    from query_sql import load_sql, run_sql

    sql_conn = graph_session = None
    for item in golden:
        print(f"\n=== {item.get('id', '?')}: {item['question']}")
        print(f"    reference: {item.get('reference') or '(empty)'}")
        if item.get("reference_sql"):
            sql_conn = sql_conn or load_sql()
            print(f"    SQL rows: {run_sql(sql_conn, item['reference_sql'])}")
        if item.get("reference_cypher"):
            graph_session = graph_session or load_graph()
            print(f"    Cypher rows: {run_cypher(graph_session, item['reference_cypher'])}")


# ---------------------------------------------------------------------------
# Generation: answer + contexts per pipeline
# ---------------------------------------------------------------------------

def _structured_contexts(query_label: str, query: str, rows: list[dict], error: str | None) -> list[str]:
    # The generated query goes first: a bare row like {"github_login": "x", "n": 46}
    # doesn't say what n counts, so without it the Faithfulness judge can't verify
    # "x authored 46 commits" (measured: 0.0-0.5 rows-only vs 1.0 with the query,
    # same correct answer). The answer prompts see the query too, so this matches
    # what the generator actually had. No contexts at all when the query never ran.
    if error is not None:
        return []
    return [f"{query_label}: {query}"] + [json.dumps(row, ensure_ascii=False, default=str) for row in rows]


def build_eval_pipelines(selected: list[str]) -> dict:
    """
    Returns {pipeline: ask(question) -> {"answer", "contexts", ...extra}}.
    Reuses the retrievers and answer prompts the CLI chains are built from
    (same split app/pipelines.py relies on) instead of the chains themselves,
    since those only return the answer string and RAGAS also needs contexts.
    """
    from langchain_core.output_parsers import StrOutputParser

    from llm import build_llm
    from query import ANSWER_PROMPT as VECTOR_ANSWER_PROMPT, build_vector_retriever, load_vector_store
    from query_graph import ANSWER_PROMPT as GRAPH_ANSWER_PROMPT, build_graph_retriever, load_graph
    from query_hybrid import HYBRID_ANSWER_PROMPT
    from query_sql import ANSWER_PROMPT as SQL_ANSWER_PROMPT, build_sql_retriever, load_sql
    from router import build_route_classifier, classify_route, extract_entity_hints, format_entity_hints

    needs = set(selected)
    if "adaptive" in needs:
        needs |= {"vector", "graph", "sql", "hybrid"}
    if "hybrid" in needs:
        needs |= {"vector", "graph"}

    llm = build_llm()
    asks = {}
    retrieve_vector = retrieve_graph = None

    if "vector" in needs:
        retrieve_vector = build_vector_retriever(load_vector_store(), as_list=True)
        vector_chain = VECTOR_ANSWER_PROMPT | llm | StrOutputParser()

        def ask_vector(question: str) -> dict:
            docs = retrieve_vector(question)
            answer = vector_chain.invoke({"question": question, "context": "\n\n---\n\n".join(docs)})
            return {"answer": answer, "contexts": docs}

        asks["vector"] = ask_vector

    if "graph" in needs:
        retrieve_graph = build_graph_retriever(load_graph())
        graph_chain = GRAPH_ANSWER_PROMPT | llm | StrOutputParser()

        def ask_graph(question: str) -> dict:
            cypher, rows, error = retrieve_graph(question)
            if error is not None:
                answer = f"I couldn't get an answer from the graph ({error}). Try rephrasing the question."
            else:
                answer = graph_chain.invoke({"cypher": cypher, "result": rows, "question": question})
            return {"answer": answer, "contexts": _structured_contexts("Cypher query", cypher, rows, error),
                    "query": cypher, "error": error}

        asks["graph"] = ask_graph

    if "sql" in needs:
        retrieve_sql = build_sql_retriever(load_sql())
        sql_chain = SQL_ANSWER_PROMPT | llm | StrOutputParser()

        def ask_sql(question: str) -> dict:
            sql, rows, error = retrieve_sql(question)
            if error is not None:
                answer = f"I couldn't get an answer from the database ({error}). Try rephrasing the question."
            else:
                answer = sql_chain.invoke({"sql": sql, "result": rows, "question": question})
            return {"answer": answer, "contexts": _structured_contexts("SQL query", sql, rows, error),
                    "query": sql, "error": error}

        asks["sql"] = ask_sql

    if "hybrid" in needs:
        hybrid_chain = HYBRID_ANSWER_PROMPT | llm | StrOutputParser()

        def ask_hybrid(question: str) -> dict:
            hint_text = format_entity_hints(extract_entity_hints(question))
            docs = retrieve_vector(question, entity_hint=hint_text)
            cypher, rows, error = retrieve_graph(question, entity_hint=hint_text)
            answer = hybrid_chain.invoke({
                "question": question,
                "vector_context": "\n\n---\n\n".join(docs),
                "cypher": cypher,
                "graph_result": rows if error is None else f"(unavailable: {error})",
            })
            return {"answer": answer, "contexts": docs + _structured_contexts("Cypher query", cypher, rows, error),
                    "query": cypher, "error": error}

        asks["hybrid"] = ask_hybrid

    if "adaptive" in needs:
        route_classifier = build_route_classifier(llm)

        def ask_adaptive(question: str) -> dict:
            hint_text = format_entity_hints(extract_entity_hints(question))
            route, reasoning = classify_route(route_classifier, question, entity_hint=hint_text)
            print(f"   🧭 Routed to: {route} ({reasoning})")
            return {**asks[route](question), "route": route, "route_reasoning": reasoning}

        asks["adaptive"] = ask_adaptive

    return {name: asks[name] for name in selected}


def generate(golden: list[dict], selected: list[str], out_path: Path):
    asks = build_eval_pipelines(selected)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for i, item in enumerate(golden, 1):
            for pipeline in selected:
                print(f"\n[{i}/{len(golden)}] {pipeline}: {item['question']}")
                try:
                    result = asks[pipeline](item["question"])
                except Exception as e:
                    # One failing call shouldn't throw away a long (paid) run.
                    print(f"   ⚠️  {pipeline} failed: {e}")
                    result = {"answer": "", "contexts": [], "error": f"pipeline exception: {e}"}
                record = {
                    "id": item.get("id"),
                    "category": item.get("category"),
                    "pipeline": pipeline,
                    "question": item["question"],
                    "reference": item.get("reference", ""),
                    **result,
                }
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                f.flush()

    print(f"\n✅ Responses saved to {out_path}")


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _import_ragas():
    # ragas 0.4.x imports langchain_community.chat_models.vertexai at module
    # load (only for an isinstance check), which langchain-community 0.4
    # removed. A placeholder class keeps that check False without pulling in
    # the Vertex SDK.
    try:
        import langchain_community.chat_models.vertexai  # noqa: F401
    except ImportError:
        stub = types.ModuleType("langchain_community.chat_models.vertexai")
        stub.ChatVertexAI = type("ChatVertexAI", (), {})
        sys.modules[stub.__name__] = stub
    import ragas

    return ragas


# Claude 5.x models 400 on any temperature other than 1 ("`temperature` is
# deprecated for this model", tested 2026-10-22 on Opus/Sonnet/Haiku 5.5);
# claude-sonnet-4-5/claude-haiku-4-5 still accept temperature=0, so a 4.5 judge
# gets near-deterministic grading and a 5.x judge does not.
_NO_TEMPERATURE_PREFIXES = ("claude-opus-5", "claude-sonnet-5", "claude-haiku-5", "claude-fable-5")


def judge_supports_temperature() -> bool:
    return config.LLM_PROVIDER != "anthropic" or not config.EVAL_JUDGE_MODEL.startswith(_NO_TEMPERATURE_PREFIXES)


def build_judge_llm():
    if config.LLM_PROVIDER == "anthropic":
        from langchain_anthropic import ChatAnthropic

        if judge_supports_temperature():
            # effort/output_config is a 5.x-generation parameter; 4.5 models
            # don't take it.
            return ChatAnthropic(
                model=config.EVAL_JUDGE_MODEL, api_key=config.ANTHROPIC_API_KEY, max_tokens=8000, temperature=0
            )

        class _JudgeChatAnthropic(ChatAnthropic):
            # RAGAS sets llm.temperature before each call (its sync path even
            # ignores bypass_temperature) — drop it from the request payload.
            def _get_request_payload(self, *args, **kwargs):
                payload = super()._get_request_payload(*args, **kwargs)
                payload.pop("temperature", None)
                return payload

        return _JudgeChatAnthropic(
            model=config.EVAL_JUDGE_MODEL,
            api_key=config.ANTHROPIC_API_KEY,
            max_tokens=16000,
            effort=config.LLM_EFFORT,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=config.EVAL_JUDGE_MODEL, temperature=0, api_key=config.OPENAI_API_KEY)


def _clean(value):
    return None if isinstance(value, float) and math.isnan(value) else value


def score(responses_path: Path):
    _import_ragas()
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy
    from ragas.run_config import RunConfig

    records = [json.loads(line) for line in open(responses_path, encoding="utf-8") if line.strip()]
    missing_ref = [r["id"] for r in records if not r.get("reference")]
    if missing_ref:
        print(f"⚠️  {len(set(missing_ref))} question(s) without a reference — Context Precision/Recall "
              f"will fail for them: {sorted(set(map(str, missing_ref)))}")

    bypass_temperature = not judge_supports_temperature()
    if bypass_temperature:
        print(f"⚠️  Judge {config.EVAL_JUDGE_MODEL} doesn't accept temperature — scores can vary between runs; "
              f"score more than once and report the spread, or set EVAL_JUDGE_MODEL=claude-haiku-4-5.")
    judge = LangchainLLMWrapper(build_judge_llm(), bypass_temperature=bypass_temperature, bypass_n=True)
    embeddings = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL))
    metrics = [Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()]
    # Low concurrency: the judge is a rate-limited remote API and a long run
    # shouldn't trip 429s that RAGAS then records as NaN.
    run_config = RunConfig(max_workers=4, timeout=300)

    stem = responses_path.name.removesuffix("_responses.jsonl")
    scores_path = responses_path.with_name(f"{stem}_scores.jsonl")
    summary = {}
    with open(scores_path, "w", encoding="utf-8") as f:
        for pipeline in [p for p in PIPELINES if any(r["pipeline"] == p for r in records)]:
            rows = [r for r in records if r["pipeline"] == pipeline]
            print(f"\n📏 Scoring {pipeline} ({len(rows)} questions)...")
            dataset = EvaluationDataset.from_list([
                {
                    "user_input": r["question"],
                    "response": r["answer"],
                    "retrieved_contexts": r["contexts"],
                    "reference": r.get("reference", ""),
                }
                for r in rows
            ])
            result = evaluate(dataset, metrics=metrics, llm=judge, embeddings=embeddings, run_config=run_config)
            df = result.to_pandas()
            metric_cols = [m.name for m in metrics]

            for r, (_, scored) in zip(rows, df.iterrows()):
                f.write(json.dumps({
                    "id": r["id"],
                    "category": r.get("category"),
                    "pipeline": pipeline,
                    "route": r.get("route"),
                    **{m: _clean(scored[m]) for m in metric_cols},
                }, ensure_ascii=False) + "\n")

            summary[pipeline] = {
                m: {"mean": _clean(float(df[m].mean())), "n_scored": int(df[m].notna().sum())}
                for m in metric_cols
            }
            summary[pipeline]["n"] = len(rows)

    summary_path = responses_path.with_name(f"{stem}_summary.json")
    summary_path.write_text(json.dumps({
        "judge_model": config.EVAL_JUDGE_MODEL,
        "judge_temperature_controlled": not bypass_temperature,
        "pipelines": summary,
    }, indent=2))

    metric_names = [m.name for m in metrics]
    print("\n" + " | ".join(["pipeline"] + metric_names))
    for pipeline, s in summary.items():
        cells = [f"{s[m]['mean']:.3f}" if s[m]["mean"] is not None else "n/a" for m in metric_names]
        print(" | ".join([pipeline] + cells))
    print(f"\n✅ Scores: {scores_path}\n✅ Summary: {summary_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAGAS evaluation across the five pipelines.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ref = sub.add_parser("references", help="print reference_sql/reference_cypher results for the golden set")
    p_ref.add_argument("--golden", default=config.EVAL_GOLDEN_PATH)

    p_gen = sub.add_parser("generate", help="run the golden set through the pipelines")
    p_gen.add_argument("--golden", default=config.EVAL_GOLDEN_PATH)
    p_gen.add_argument("--pipelines", nargs="+", choices=PIPELINES, default=PIPELINES)
    p_gen.add_argument("--limit", type=int, help="only the first N golden questions (smoke test)")

    p_score = sub.add_parser("score", help="score a responses file with RAGAS")
    p_score.add_argument("responses", type=Path)

    args = parser.parse_args()

    if args.command == "references":
        show_references(load_golden(args.golden))
    elif args.command == "generate":
        golden = load_golden(args.golden)[: args.limit]
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        generate(golden, args.pipelines, Path(config.EVAL_RESULTS_DIR) / f"{run_id}_responses.jsonl")
    else:
        score(args.responses)
