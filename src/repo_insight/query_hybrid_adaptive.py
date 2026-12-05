"""
Adaptive Hybrid: a second, experimental variant of the Hybrid pipeline
alongside query_hybrid.py's blind-concatenation baseline (kept unchanged —
per research.md's own recommendation to implement concatenation first and
add routing as a comparable second variant, not a replacement).

Instead of always running vector+graph and concatenating them, router.
classify_route() classifies each question into sql / graph / vector / hybrid
and dispatches to that single backend's own already-validated chain
(build_rag_chain / build_graph_chain / build_sql_chain), falling back to
query_hybrid.py's build_hybrid_chain concatenation only when the router is
itself unsure. This targets the context-dilution problem Sarmah et al.
observed in the original HybridRAG paper — whichever context got
concatenated second tended to lose influence over the final answer — by only
paying that cost on questions the router can't confidently route to one
backend.

The routing decision is printed for each question specifically so a run's
transcript can be audited afterward for routing mistakes, separately from
generation mistakes (Cypher/SQL/embedding) — see research.md's note on using
this for qualitative failure analysis.
"""
import config
from llm import build_llm
from query import build_rag_chain, load_vector_store
from query_graph import build_graph_chain, load_graph
from query_hybrid import build_hybrid_chain
from query_sql import build_sql_chain, load_sql
from router import build_route_classifier, classify_route, extract_entity_hints, format_entity_hints


def build_adaptive_hybrid_chain(vector_store, graph_session, sql_conn):
    llm = build_llm()
    route_classifier = build_route_classifier(llm)

    dispatch = {
        "vector": build_rag_chain(vector_store).invoke,
        "graph": build_graph_chain(graph_session),
        "sql": build_sql_chain(sql_conn),
        "hybrid": build_hybrid_chain(vector_store, graph_session),
    }

    def ask(question: str) -> str:
        hint_text = format_entity_hints(extract_entity_hints(question))
        route, reasoning = classify_route(route_classifier, question, entity_hint=hint_text)
        print(f"   🧭 Routed to: {route} ({reasoning})")
        return dispatch[route](question)

    return ask


if __name__ == "__main__":
    vector_store = load_vector_store()
    graph_session = load_graph()
    sql_conn = load_sql()
    ask = build_adaptive_hybrid_chain(vector_store, graph_session, sql_conn)

    print("\n🤖 Ready (Adaptive Hybrid). Type your question (or 'exit' to quit)\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue

        print("\nAssistant:", ask(question))
        print()
