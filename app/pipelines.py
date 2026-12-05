"""
Chat-aware wrappers around all five RAG pipelines (Vector, Graph, SQL,
Hybrid, Adaptive Hybrid), built specifically for the web app's multi-turn
conversation. Deliberately does NOT modify query.py/query_graph.py/
query_sql.py/query_hybrid.py/query_hybrid_adaptive.py's build_rag_chain/
build_graph_chain/build_sql_chain/build_hybrid_chain/build_adaptive_hybrid_chain
— those are single-shot (validated, documented in CLAUDE.md) and stay that
way. Instead this reuses the retrieval-only building blocks those modules
were already split apart for (build_vector_retriever, build_graph_retriever,
build_sql_retriever — their own docstrings say "so query_hybrid.py can
reuse..."; the same reuse extends naturally here) and adds its own
history-aware answer-generation prompts on top. Adaptive routing reuses
router.build_route_classifier/classify_route and dispatches to this
module's own chat-aware ask_vector/ask_graph/ask_sql/ask_hybrid closures
(not the CLI's single-shot chains), so a routed turn stays just as
history-aware as a directly-answered one.

Requires `src/repo_insight` to already be on sys.path (done once in
app/main.py at startup) since these imports follow this project's existing
flat-import convention (see CLAUDE.md).
"""
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import config
from llm import build_llm
from query import build_vector_retriever
from query_graph import build_graph_retriever
from query_sql import build_sql_retriever
from router import build_route_classifier, classify_route, extract_entity_hints, format_entity_hints

_MAX_HISTORY_TURNS = 5

# The comparison is blind, and the prompts used to name their source ("the Cypher
# query result", "the context"), so nearly every answer repeated it ("the graph
# shows...") and gave its pipeline away. Every prompt now calls the source the same
# thing and keeps the generated query only as private background: without it the
# model can't tell what a bare column like {"n": 46} counts.
_SOURCE_RULES = """

How to talk about where the information comes from (the reader must not be able to tell how it was \
obtained):
- Call it "the project data", translated naturally into the language of your answer.
- Never mention or hint at how it was stored, selected or retrieved. In any language, avoid words like \
graph, database, query, Cypher, SQL, table, row, column, node, edge, relationship, schema, vector, \
embedding, context, excerpt, document, search, retrieval, and never name internal labels or fields.
- Those words are fine only when they describe the project itself, such as a commit that changes a \
database schema.
- Keep every fact, number, id and citation. Keep any limitation that matters to the reader, phrased in \
terms of the data: "among the project data available", "this covers all merged pull requests, for \
any period", "the project data doesn't say who authored them".
- Earlier answers in the conversation may be worded differently; don't copy their wording."""

_VECTOR_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an expert software engineering analyst helping people understand a project's \
history, development activity and community. Answer using ONLY the project data provided below, which \
may contain commits, pull requests, issues and contributor profiles.
If it doesn't contain enough information to answer, say so clearly.

When referencing something, cite its type and id (e.g. "Commit a1b2c3d4", \
"PR #123", "Issue #45", "@username") and include its URL when available.""" + _SOURCE_RULES + """

{history}Project data:
{context}""",
    ),
    ("human", "{question}"),
])

# Shared by the graph and SQL pipelines: {query} is the generated Cypher or SQL.
_STRUCTURED_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an expert software engineering analyst. Answer the user's question about a \
project's history and community using ONLY the project data below. If it is empty or doesn't answer \
the question, say the project data doesn't have that information — do not guess.""" + _SOURCE_RULES + """

{history}How the data below was selected (private background, never mention it): {query}
Project data: {result}""",
    ),
    ("human", "{question}"),
])

_HYBRID_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an expert software engineering analyst answering questions about a project's \
history, development activity and community, using the two parts of project data below.

Prioritize part 1 to build a broad, comprehensive answer. Use part 2 to supplement it with precise \
structural details (authorship, file ownership, commit lineage, which PR closed which issue, etc.) \
that part 1 may lack. If the two parts disagree or clearly refer to different things, say so rather \
than blending them silently. If neither has enough information, say so clearly — do not guess. To the \
reader they are one body of project data: never say "part 1", "part 2" or that there are two sources.

When referencing something, cite its type and id (e.g. "Commit a1b2c3d4", "PR #123", "Issue #45", \
"@username").""" + _SOURCE_RULES + """

{history}Project data, part 1 (text of commits, pull requests, issues and contributor profiles):
{vector_context}

Project data, part 2 (exact structured facts about the same repository).
How it was selected (private background, never mention it): {cypher}
Data: {graph_result}""",
    ),
    ("human", "{question}"),
])

# Same text for every pipeline, for the same reason; the detail goes to the server log.
_NO_ANSWER = "I couldn't get an answer from the project data. Try rephrasing the question."


def _no_answer(pipeline: str, query: str, error: str) -> str:
    print(f"   ⚠️  [{pipeline}] no answer ({error}): {query}")
    return _NO_ANSWER


def _format_history(history: list[dict]) -> str:
    """Renders the last few (question, chosen-answer) turns as plain text, prepended to the
    system prompt — same simple string-substitution style already used for {context}/{result}
    elsewhere in this codebase, no message-object memory abstraction needed for this scope."""
    if not history:
        return ""
    recent = history[-_MAX_HISTORY_TURNS:]
    turns = "\n\n".join(f"User: {h['question']}\nAssistant: {h['answer']}" for h in recent)
    return f"Previous conversation (for continuity — the current question may follow up on it):\n{turns}\n\n"


def build_chat_pipelines(
    vector_store,
    conn,
    sql_conn,
    chunks_cache_path: str = config.CHUNKS_CACHE_PATH,
    parent_docs_path: str = config.PARENT_DOCS_PATH,
    reranker=None,
):
    """
    Returns {"vector": ask_vector, "graph": ask_graph, "sql": ask_sql,
    "hybrid": ask_hybrid, "adaptive": ask_adaptive}, each ask_*(question, history) -> str.
    Built once per loaded repo and shared by every session using it (loads the
    LLM/retrievers once; history is per call, so the closures hold no session
    state) and reused across turns — same "build once, return a
    closure" pattern as build_rag_chain/build_graph_chain/build_sql_chain/
    build_hybrid_chain/build_adaptive_hybrid_chain in query.py/query_graph.py/
    query_sql.py/query_hybrid.py/query_hybrid_adaptive.py.

    Retrieval itself is NOT history-aware (no query rewriting from prior turns) — only
    the final answer-generation prompts see `history`, for conversational continuity in
    phrasing. A follow-up like "and what about that PR?" may retrieve poorly since the
    search query is just the new message. Known limitation, documented in CLAUDE.md.
    ask_adaptive is the one exception with no answer prompt of its own — it routes
    straight to one of the other four ask_* closures below (still history-aware, since
    those closures are), and prints its route+reasoning server-side only (never returned
    to the client — see CLAUDE.md's blinding rationale for why no pipeline identity, not
    even indirectly via a routing label, should reach the frontend).
    """
    llm = build_llm()

    retrieve_vector = build_vector_retriever(
        vector_store, chunks_cache_path=chunks_cache_path, parent_docs_path=parent_docs_path, reranker=reranker
    )
    retrieve_graph = build_graph_retriever(conn)
    retrieve_sql = build_sql_retriever(sql_conn)
    route_classifier = build_route_classifier(llm)

    vector_chain = _VECTOR_PROMPT | llm | StrOutputParser()
    structured_chain = _STRUCTURED_ANSWER_PROMPT | llm | StrOutputParser()
    hybrid_chain = _HYBRID_ANSWER_PROMPT | llm | StrOutputParser()

    def ask_vector(question: str, history: list[dict]) -> str:
        # Same #N/@user/hash hint the hybrid gets, so "commits for issue #94" also matches "#94" in the text.
        context = retrieve_vector(question, entity_hint=format_entity_hints(extract_entity_hints(question)))
        return vector_chain.invoke({"question": question, "context": context, "history": _format_history(history)})

    def ask_graph(question: str, history: list[dict]) -> str:
        cypher, result, error = retrieve_graph(question)
        if error is not None:
            return _no_answer("graph", cypher, error)
        return structured_chain.invoke({
            "question": question, "query": cypher, "result": result, "history": _format_history(history),
        })

    def ask_sql(question: str, history: list[dict]) -> str:
        sql, result, error = retrieve_sql(question)
        if error is not None:
            return _no_answer("sql", sql, error)
        return structured_chain.invoke({
            "question": question, "query": sql, "result": result, "history": _format_history(history),
        })

    def ask_hybrid(question: str, history: list[dict]) -> str:
        hint_text = format_entity_hints(extract_entity_hints(question))
        vector_context = retrieve_vector(question, entity_hint=hint_text)
        cypher, graph_result, graph_error = retrieve_graph(question, entity_hint=hint_text)
        return hybrid_chain.invoke({
            "question": question,
            "vector_context": vector_context,
            "cypher": cypher,
            "graph_result": graph_result if graph_error is None else "(unavailable)",
            "history": _format_history(history),
        })

    _adaptive_dispatch = {"vector": ask_vector, "graph": ask_graph, "sql": ask_sql, "hybrid": ask_hybrid}

    def ask_adaptive(question: str, history: list[dict]) -> str:
        hint_text = format_entity_hints(extract_entity_hints(question))
        route, reasoning = classify_route(route_classifier, question, entity_hint=hint_text)
        print(f"   🧭 [adaptive] Routed to: {route} ({reasoning})")
        return _adaptive_dispatch[route](question, history)

    return {"vector": ask_vector, "graph": ask_graph, "sql": ask_sql, "hybrid": ask_hybrid, "adaptive": ask_adaptive}
