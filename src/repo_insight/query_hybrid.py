"""
Hybrid GraphRAG: runs the vector and graph retrievals independently (both seeded
from the same question, neither depends on the other's output), concatenates
vector context first / graph context second, and asks the LLM to prioritize the
vector context for a broad answer while using the graph context to supplement
structural/relational detail. See CLAUDE.md for why this was chosen over an
entity-anchored design (graph traversal scoped to the vector hits) — this
version keeps each retrieval's independent strength (vector = broad semantic
recall, graph = structural/relational precision) instead of subordinating one
to the other.

router.extract_entity_hints() softly mitigates the two retrievals drifting
toward different entities: any #number/@user/hash named explicitly in the
question is extracted for free (regex, no LLM call) and passed to both sides
as a hint, without hard-constraining either.
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_postgres import PGVector
from neo4j import Session

import config
from llm import build_llm
from query import build_vector_retriever, load_vector_store
from query_graph import build_graph_retriever, load_graph
from router import extract_entity_hints, format_entity_hints

HYBRID_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an expert software engineering analyst answering questions about a project's \
history, development activity and community, using two complementary sources of context below.

Vector context (broad, textual — commit/PR/issue/contributor content):
{vector_context}

Graph context (structured, relationship-rich — result of a Cypher query over a property graph of \
the same repository):
Cypher query: {cypher}
Result: {graph_result}

Prioritize the vector context to build a broad, comprehensive answer. Use the graph context to \
supplement it with precise structural details and relationships (authorship, file ownership, commit \
lineage, which PR closed which issue, etc.) that the vector context may lack. If the two sources \
disagree or clearly refer to different things, say so rather than blending them silently. If neither \
source has enough information, say so clearly — do not guess.

When referencing something, cite its type and id (e.g. "Commit a1b2c3d4", "PR #123", "Issue #45", \
"@username").""",
    ),
    ("human", "{question}"),
])


def build_hybrid_chain(vector_store: PGVector, conn: Session):
    llm = build_llm()
    retrieve_vector = build_vector_retriever(vector_store)
    retrieve_graph = build_graph_retriever(conn)
    answer_chain = HYBRID_ANSWER_PROMPT | llm | StrOutputParser()

    def ask(question: str) -> str:
        hint_text = format_entity_hints(extract_entity_hints(question))
        if hint_text:
            print(f"   🏷️  Entity hints: {hint_text}")

        vector_context = retrieve_vector(question, entity_hint=hint_text)
        cypher, graph_result, graph_error = retrieve_graph(question, entity_hint=hint_text)

        return answer_chain.invoke({
            "question": question,
            "vector_context": vector_context,
            "cypher": cypher,
            "graph_result": graph_result if graph_error is None else f"(unavailable: {graph_error})",
        })

    return ask


if __name__ == "__main__":
    vector_store = load_vector_store()
    conn = load_graph()
    ask = build_hybrid_chain(vector_store, conn)

    print("\n🤖 Ready (Hybrid GraphRAG). Type your question (or 'exit' to quit)\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue

        print("\nAssistant:", ask(question))
        print()
