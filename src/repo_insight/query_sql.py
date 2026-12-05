import re

import psycopg
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from psycopg.rows import dict_row

import config
from llm import build_llm
from sql_model import get_schema_text

# Same "the regex is the actual safety boundary, not a library flag" approach
# as query_graph.py's is_read_only_cypher — LLM-generated SQL is untrusted
# input, rejected before it ever reaches the database.
_WRITE_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|GRANT|REVOKE|COPY|MERGE|CALL)\b",
    re.IGNORECASE,
)


def is_read_only_sql(query: str) -> bool:
    return bool(query) and not _WRITE_KEYWORDS.search(query)


def _strip_code_fence(text: str) -> str:
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return (match.group(1) if match else text).strip()


# Same few-shot chain-of-thought approach as query_graph.py's
# CYPHER_GENERATION_PROMPT (see that module for the Abedu et al. rationale),
# adapted to SQL JOINs instead of Cypher relationship traversal — the failure
# mode this targets (inventing a join path that isn't actually in the schema)
# is the relational-database equivalent of inventing an unmodeled relationship.
SQL_GENERATION_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You translate questions about a software repository into a single read-only SQL query for \
a Postgres database. The schema is:

{schema}

Rules:
- First, reason step by step: identify the entities the question refers to, then find the exact \
table(s) and foreign key(s) in the schema above that connect them. Never invent a column or join \
path that isn't explicitly listed in the schema — if no join connects the entities, say so in your \
reasoning and write the closest read-only query that reflects what the schema actually supports.
- Read-only: never use INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, TRUNCATE or any other write statement.
- Use the exact table and column names from the schema above.
- Add a reasonable LIMIT (e.g. 25) to queries that could return many rows.
- After your reasoning, output the final query in a ```sql fenced code block — only that block is \
used, so nothing else needs to be machine-parseable.

Examples:

Question: Who authored the most commits?
Reasoning: commits.author_contributor_id foreign-keys to contributors.id. Count commits per
contributor and take the top one.
```sql
SELECT ct.github_login AS contributor, COUNT(*) AS commit_count
FROM commits c JOIN contributors ct ON c.author_contributor_id = ct.id
GROUP BY ct.github_login
ORDER BY commit_count DESC
LIMIT 1
```

Question: Which pull request closed issue #42?
Reasoning: pr_closes_issues is the many-to-many join table between pull_requests and issues.
```sql
SELECT p.number AS pr_number, p.title
FROM pr_closes_issues pci
JOIN pull_requests p ON pci.pr_id = p.id
JOIN issues i ON pci.issue_id = i.id
WHERE i.number = 42
LIMIT 25
```

Question: Which commit introduced the bug that pull request #10 fixed?
Reasoning: The bug is the issue the PR closed (pr_closes_issues), and commit_issue_links filtered to \
link_type = 'introduced' gives the commit that introduced it. Join both through the shared issue. \
(commit_pull_requests would give the PR's own commits, which fixed the bug rather than introduced it.)
```sql
SELECT c.short_hash AS introducing_commit, i.number AS issue_number
FROM pull_requests p
JOIN pr_closes_issues pci ON pci.pr_id = p.id
JOIN issues i ON pci.issue_id = i.id
JOIN commit_issue_links cil ON cil.issue_id = i.id AND cil.link_type = 'introduced'
JOIN commits c ON cil.commit_id = c.id
WHERE p.number = 10
LIMIT 25
```

Question: Which commits are related to issue #12?
Reasoning: commit_issue_links with link_type = 'referenced' holds every commit whose message cites \
the issue ('fixed' is only the subset written as "fixes #N"). Work merged through a pull request \
reaches the issue through commit_pull_requests and pr_closes_issues. Take both paths with UNION.
```sql
SELECT c.short_hash AS commit_hash, c.msg AS message, c.date
FROM commit_issue_links cil
JOIN commits c ON cil.commit_id = c.id
JOIN issues i ON cil.issue_id = i.id
WHERE i.number = 12 AND cil.link_type = 'referenced'
UNION
SELECT c.short_hash, c.msg, c.date
FROM commit_pull_requests cp
JOIN commits c ON cp.commit_id = c.id
JOIN pr_closes_issues pci ON pci.pr_id = cp.pr_id
JOIN issues i ON pci.issue_id = i.id
WHERE i.number = 12
LIMIT 25
```""",
    ),
    ("human", "{question}"),
])

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an expert software engineering analyst. Answer the user's question about a \
project's history and community using ONLY the SQL query result below. If the result is empty or \
doesn't answer the question, say the database doesn't have that information — do not guess.

SQL query: {sql}
Result: {result}""",
    ),
    ("human", "{question}"),
])


def load_sql() -> psycopg.Connection:
    return psycopg.connect(config.DATABASE_URL, autocommit=True)


def run_sql(conn: psycopg.Connection, query: str) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(query)
        return cur.fetchall()


def build_sql_retriever(conn: psycopg.Connection):
    """
    Returns retrieve(question, entity_hint="") -> (sql, result_rows, error).
    Standalone (no answer-generation LLM call), same generate -> validate ->
    execute split as query_graph.py's build_graph_retriever, so a future
    query_hybrid_adaptive.py can dispatch straight to this branch instead of
    duplicating the generation/validation logic.
    """
    llm = build_llm()
    sql_chain = SQL_GENERATION_PROMPT | llm | StrOutputParser()
    with conn.cursor() as cur:
        schema = get_schema_text(cur)

    def retrieve(question: str, entity_hint: str = "") -> tuple[str, list[dict], str | None]:
        prompt_question = f"{question}\n\nEntities explicitly mentioned in the question: {entity_hint}" if entity_hint else question
        raw_sql = sql_chain.invoke({"schema": schema, "question": prompt_question})
        sql = _strip_code_fence(raw_sql)

        if not is_read_only_sql(sql):
            return sql, [], "blocked: generated query was not read-only"

        print(f"   🔎 SQL: {sql}")
        try:
            result = run_sql(conn, sql)
        except Exception as e:
            print(f"   ⚠️  SQL execution failed: {e}")
            return sql, [], f"execution failed: {e}"

        return sql, result, None

    return retrieve


def build_sql_chain(conn: psycopg.Connection):
    llm = build_llm()
    answer_chain = ANSWER_PROMPT | llm | StrOutputParser()
    retrieve = build_sql_retriever(conn)

    def ask(question: str) -> str:
        sql, result, error = retrieve(question)

        if error is not None:
            return f"I couldn't get an answer from the database ({error}). Try rephrasing the question."

        return answer_chain.invoke({"sql": sql, "result": result, "question": question})

    return ask


if __name__ == "__main__":
    conn = load_sql()
    ask = build_sql_chain(conn)

    print("\n🤖 Ready (Text-to-SQL). Type your question (or 'exit' to quit)\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue

        print("\nAssistant:", ask(question))
        print()
