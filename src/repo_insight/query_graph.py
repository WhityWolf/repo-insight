import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from neo4j import GraphDatabase, Session

import config
from graph_model import get_schema_text
from llm import build_llm

# LLM-generated Cypher is untrusted input: reject anything that isn't a pure
# read before it ever reaches the database. This is the actual safety
# boundary for this pipeline (not a library flag) — see CLAUDE.md. REMOVE and
# FOREACH are Neo4j write clauses that didn't exist in Kùzu's dialect. CALL is
# blocked for procedures only: a `CALL { ... }` subquery is how the model combines
# commits/PRs/issues for broad questions, and the whole text is still scanned, so
# a write inside one is caught by the other keywords.
_WRITE_KEYWORDS = re.compile(
    r"\b(CREATE|MERGE|SET|DELETE|DETACH|DROP|ALTER|COPY|LOAD|CALL(?!\s*(?:\([^)]*\)\s*)?\{)|INSTALL|REMOVE|FOREACH)\b",
    re.IGNORECASE,
)


def is_read_only_cypher(query: str) -> bool:
    return bool(query) and not _WRITE_KEYWORDS.search(query)


def _strip_code_fence(text: str) -> str:
    match = re.search(r"```(?:cypher)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return (match.group(1) if match else text).strip()


# Few-shot chain-of-thought: Abedu et al. found this raised Cypher-generation
# accuracy from 65% to 84% (50% to 90% on their hardest multi-relationship
# tier), because most failures came from the LLM inferring a relationship
# that isn't actually in the schema, not from misunderstanding the question.
# The model is asked to reason about which schema relationships connect the
# entities first — only the fenced ```cypher block is ever extracted
# (_strip_code_fence above), so the reasoning text is free-form and never
# reaches the database.
CYPHER_GENERATION_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You translate questions about a software repository into a single Cypher query for a Neo4j \
property graph. The graph schema is:

{schema}

Rules:
- First, reason step by step: identify the entities the question refers to, then find the exact \
relationship(s) in the schema above that connect them. Never invent a relationship, property or path \
that isn't explicitly listed in the schema — if no path connects the entities, say so in your \
reasoning and write the closest read-only query that reflects what the schema actually supports.
- Read-only: never use CREATE, MERGE, SET, DELETE, DROP, REMOVE, FOREACH or any other write clause.
- Use the exact node/relationship labels and property names from the schema above.
- Always respect the relationship directions shown in the schema.
- Add a reasonable LIMIT (e.g. 25) to queries that could return many rows.
- After your reasoning, output the final query in a ```cypher fenced code block — only that block is \
used, so nothing else needs to be machine-parseable.

Examples:

Question: Who authored the most commits?
Reasoning: "Authored" a commit maps directly to Contributor-[:AUTHORED_COMMIT]->Commit. Count commits \
per contributor and take the top one.
```cypher
MATCH (c:Contributor)-[:AUTHORED_COMMIT]->(k:Commit)
RETURN c.github_login AS contributor, count(k) AS commit_count
ORDER BY commit_count DESC
LIMIT 1
```

Question: Which pull request closed issue #42?
Reasoning: PullRequest-[:CLOSES]->Issue is a direct edge, so filter the Issue side by number.
```cypher
MATCH (p:PullRequest)-[:CLOSES]->(i:Issue {{number: 42}})
RETURN p.number AS pr_number, p.title AS title
LIMIT 25
```

Question: Which commit introduced the bug that pull request #10 fixed?
Reasoning: The bug is the issue the PR closed, PullRequest-[:CLOSES]->Issue, and the commit that \
introduced it has Commit-[:INTRODUCED]->Issue (reversed relative to how the question is phrased). \
Chain through the shared Issue. (Commit-[:PART_OF]->PullRequest would give the PR's own commits, \
which fixed the bug rather than introduced it.)
```cypher
MATCH (p:PullRequest {{number: 10}})-[:CLOSES]->(i:Issue)<-[:INTRODUCED]-(c:Commit)
RETURN c.short_hash AS introducing_commit, i.number AS issue_number
LIMIT 25
```

Question: Which commits are related to issue #12?
Reasoning: A commit whose message cites the issue has Commit-[:REFERENCES]->Issue (FIXED is only the \
subset written as "fixes #N"). Work merged through a pull request reaches the issue as \
Commit-[:PART_OF]->PullRequest-[:CLOSES]->Issue. Take both paths and merge them with UNION.
```cypher
MATCH (c:Commit)-[:REFERENCES]->(i:Issue {{number: 12}})
RETURN c.short_hash AS commit_hash, c.msg AS message, c.date AS date
UNION
MATCH (c:Commit)-[:PART_OF]->(:PullRequest)-[:CLOSES]->(i:Issue {{number: 12}})
RETURN c.short_hash AS commit_hash, c.msg AS message, c.date AS date
```""",
    ),
    ("human", "{question}"),
])

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an expert software engineering analyst. Answer the user's question about a \
project's history and community using ONLY the Cypher query result below. If the result is empty \
or doesn't answer the question, say the graph doesn't have that information — do not guess.

Cypher query: {cypher}
Result: {result}""",
    ),
    ("human", "{question}"),
])


def load_graph() -> Session:
    driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USERNAME, config.NEO4J_PASSWORD))
    return driver.session()


def run_cypher(session: Session, query: str) -> list[dict]:
    result = session.run(query)
    return [record.data() for record in result]


def build_graph_retriever(session: Session):
    """
    Returns retrieve(question, entity_hint="") -> (cypher, result_rows, error).
    Standalone (no answer-generation LLM call) so query_hybrid.py can reuse the
    same generate-then-validate-then-execute logic without also paying for the
    answer-synthesis call that build_graph_chain() adds on top for the
    graph-only REPL. error is None on success (including a legitimate empty
    result set), or a short string identifying why result_rows is [] ("blocked"
    if is_read_only_cypher() rejected the query, or the execution exception)
    so callers can tell "ran fine, found nothing" apart from "didn't run".
    """
    llm = build_llm()
    cypher_chain = CYPHER_GENERATION_PROMPT | llm | StrOutputParser()
    schema = get_schema_text()

    def retrieve(question: str, entity_hint: str = "") -> tuple[str, list[dict], str | None]:
        prompt_question = f"{question}\n\nEntities explicitly mentioned in the question: {entity_hint}" if entity_hint else question
        raw_cypher = cypher_chain.invoke({"schema": schema, "question": prompt_question})
        cypher = _strip_code_fence(raw_cypher)

        if not is_read_only_cypher(cypher):
            return cypher, [], "blocked: generated query was not read-only"

        print(f"   🔎 Cypher: {cypher}")
        try:
            result = run_cypher(session, cypher)
        except Exception as e:
            print(f"   ⚠️  Cypher execution failed: {e}")
            return cypher, [], f"execution failed: {e}"

        return cypher, result, None

    return retrieve


def build_graph_chain(session: Session):
    llm = build_llm()
    answer_chain = ANSWER_PROMPT | llm | StrOutputParser()
    retrieve = build_graph_retriever(session)

    def ask(question: str) -> str:
        cypher, result, error = retrieve(question)

        if error is not None:
            return f"I couldn't get an answer from the graph ({error}). Try rephrasing the question."

        return answer_chain.invoke({"cypher": cypher, "result": result, "question": question})

    return ask


if __name__ == "__main__":
    session = load_graph()
    ask = build_graph_chain(session)

    print("\n🤖 Ready (GraphRAG). Type your question (or 'exit' to quit)\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue

        print("\nAssistant:", ask(question))
        print()
