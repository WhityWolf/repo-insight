import re
from typing import Literal, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from llm import with_structured_output

DOC_TYPES = ["commit", "pull_request", "issue", "contributor"]

# Cheap, free, deterministic pre-filter applied before ever calling the LLM
# router. Each question is checked against every type's patterns; if exactly
# one type matches, we skip the LLM call entirely and route to it directly.
# If zero types match (no signal) or more than one does (genuine ambiguity —
# e.g. "what issues were raised in recent pull requests?"), we defer to the
# LLM, since that's exactly the judgment call a keyword match can't make
# reliably. Validated against a probe set before relying on it: removing the
# LLM router entirely (always search unscoped) measurably hurt precision on
# "who are the main contributors?" and "open issues about bugs" — so this
# stays a *pre-filter* for the unambiguous majority, not a full replacement.
_TYPE_PATTERNS: dict[str, list[re.Pattern]] = {
    "pull_request": [
        re.compile(r"\bpull[\s_-]?requests?\b", re.I),
        re.compile(r"\bpr\s*#?\d+", re.I),
        re.compile(r"\bmerged?\b", re.I),
    ],
    "issue": [
        re.compile(r"\bissues?\b", re.I),
        re.compile(r"\bbugs?\b", re.I),
    ],
    "commit": [
        re.compile(r"\bcommits?\b", re.I),
        re.compile(r"\bdiffs?\b", re.I),
        re.compile(r"\b[0-9a-f]{7,40}\b"),  # commit hash
    ],
    "contributor": [
        re.compile(r"\bcontributors?\b", re.I),
        re.compile(r"\bmaintain(?:s|er|ers)?\b", re.I),
        re.compile(r"\bauthors?\b", re.I),
    ],
}


def keyword_classify(question: str) -> Optional[list[str]]:
    matched = {
        doc_type
        for doc_type, patterns in _TYPE_PATTERNS.items()
        if any(pattern.search(question) for pattern in patterns)
    }
    if len(matched) == 1:
        return list(matched)
    return None

ROUTER_SYSTEM_PROMPT = """You classify which kind(s) of repository data are needed to answer a \
question about a software project. The vector store holds four document types:
- commit: code changes — what changed in the codebase, diffs, commit messages
- pull_request: PR discussions, reviews, merges
- issue: bug reports, feature requests, issue discussions
- contributor: who works on the project, contributor activity/stats

Pick every type that is relevant. If the question is general or could touch more than one type, \
include all of them rather than guessing narrowly."""


class TypeFilter(BaseModel):
    types: list[Literal["commit", "pull_request", "issue", "contributor"]] = Field(
        description="Document type(s) relevant to answering the question.",
    )


def build_type_router(llm: BaseChatModel):
    """
    Returns a runnable that maps {"question": str} -> TypeFilter, used to scope
    retrieval to the relevant document type(s) instead of searching all four
    (commit/pull_request/issue/contributor) indiscriminately.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", ROUTER_SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    return prompt | with_structured_output(llm, TypeFilter)


def classify_types(router, question: str) -> list[str]:
    """
    Tries the free keyword pre-filter first; only calls the LLM router when the
    question doesn't unambiguously name a single type. Falls back to searching
    all types if the LLM call itself fails.
    """
    fast_match = keyword_classify(question)
    if fast_match is not None:
        print(f"   ⚡ Keyword pre-filter matched (no LLM call): {fast_match}")
        return fast_match

    try:
        result: TypeFilter = router.invoke({"question": question})
        return result.types or DOC_TYPES
    except Exception as e:
        print(f"   ⚠️  Type router failed ({e}), searching all document types")
        return DOC_TYPES


def to_metadata_filter(types: list[str]) -> Optional[dict]:
    """No filter when every type is selected — equivalent to unscoped search.
    Same $in/$eq-style operator dict shape works for both Chroma (predecessor)
    and langchain-postgres's PGVector (current), so this needed no change
    beyond the name when the vector store backend changed."""
    if set(types) >= set(DOC_TYPES):
        return None
    if len(types) == 1:
        return {"type": types[0]}
    return {"type": {"$in": types}}


# Free, regex-only extraction of explicit entity references (issue/PR numbers,
# @usernames, commit hashes) from a question. Used by query_hybrid.py to softly
# steer the independent vector and graph retrievals toward the same entities
# without making either depend on the other's output — see CLAUDE.md.
_NUMBER_RE = re.compile(r"#(\d+)")
_USERNAME_RE = re.compile(r"@([A-Za-z0-9][A-Za-z0-9-]{0,38})")
_HASH_RE = re.compile(r"\b[0-9a-f]{7,40}\b")


def extract_entity_hints(question: str) -> dict[str, list]:
    return {
        "numbers": sorted({int(n) for n in _NUMBER_RE.findall(question)}),
        "usernames": sorted(set(_USERNAME_RE.findall(question))),
        "hashes": sorted(set(_HASH_RE.findall(question))),
    }


def format_entity_hints(hints: dict[str, list]) -> str:
    """Renders extracted hints as a short string to append/inject into a search
    query or prompt. Empty string when nothing was found — callers should treat
    that as "no hint available", not as a signal to omit results."""
    parts = []
    if hints["numbers"]:
        parts.append("references: " + ", ".join(f"#{n}" for n in hints["numbers"]))
    if hints["usernames"]:
        parts.append("users: " + ", ".join(f"@{u}" for u in hints["usernames"]))
    if hints["hashes"]:
        parts.append("hashes: " + ", ".join(hints["hashes"]))
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# Adaptive Hybrid routing (query_hybrid_adaptive.py) — decides which single
# backend (or the blind-concatenation Hybrid fallback) answers a question,
# following research.md's decision table (Abedu et al.'s relationship-count
# difficulty tiers + Sarmah et al.'s extractive/abstractive distinction).
# Kept as a second, separate variant alongside query_hybrid.py's baseline
# concatenation rather than replacing it — see query_hybrid_adaptive.py.
# ---------------------------------------------------------------------------

# Free fast-path for the one case regex can call with real confidence: a
# clearly abstractive/summarization question ("what are the main themes...")
# that names no explicit entity at all. Everything else — telling a Level 1
# (single entity, no relationship) question from a Level 2/3 (one or more
# relationships) one — needs actual language understanding, not just an
# entity-mention regex, so it's left to the LLM classifier below rather than
# guessed at with more regexes (same caution as keyword_classify's docstring:
# only pre-filter what's genuinely unambiguous).
_ABSTRACTIVE_RE = re.compile(
    r"\b(themes?|trends?|overview|summar(?:y|i[sz]e)|main discussions?|"
    r"temas|tend[êe]ncias|principais discuss[õo]es|panorama geral)\b",
    re.I,
)

ROUTE_SYSTEM_PROMPT = """You route questions about a software repository's history (commits, pull \
requests, issues, contributors) to the retrieval backend best suited to answer them.

Routes:
- sql: a factual question about a single, specific entity, answerable with a simple lookup/filter \
(no relationship traversal needed) — e.g. "what is the state of issue #42?", "when was PR #10 merged?"
- graph: the question requires traversing one or more relationships between entities — e.g. "who \
reviewed the most pull requests?", "which commit introduced the bug that PR #10 fixed?"
- vector: an abstractive or summarization question with no single explicit entity — e.g. "what are \
the main themes in recent issues?", "how has development activity evolved?"
- hybrid: genuinely ambiguous, or could benefit from both broad textual context and precise \
relationship data — pick this when you're not confident in one of the three above

Classify the question's difficulty tier (Level 1: single entity, no relationship; Level 2/3: one or \
more relationships; Abstractive: no single entity) before picking a route, and explain your choice in \
one short sentence."""


class RouteDecision(BaseModel):
    route: Literal["sql", "graph", "vector", "hybrid"] = Field(
        description="Which backend should answer this question.",
    )
    reasoning: str = Field(description="One-sentence justification, for later qualitative failure analysis.")


def build_route_classifier(llm: BaseChatModel):
    prompt = ChatPromptTemplate.from_messages([
        ("system", ROUTE_SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    return prompt | with_structured_output(llm, RouteDecision)


def classify_route(classifier, question: str, entity_hint: str = "") -> tuple[str, str]:
    """
    Tries the free abstractive-keyword fast path first; only calls the LLM
    router otherwise. Falls back to "hybrid" (the safe, information-preserving
    option — see query_hybrid.py) if the LLM call itself fails, mirroring
    classify_types()'s fallback-to-broadest-option philosophy.
    """
    if not entity_hint and _ABSTRACTIVE_RE.search(question):
        return "vector", "keyword pre-filter matched (no LLM call): abstractive/summarization phrasing, no named entity"

    try:
        prompt_question = f"{question}\n\nEntities explicitly mentioned in the question: {entity_hint}" if entity_hint else question
        result: RouteDecision = classifier.invoke({"question": prompt_question})
        return result.route, result.reasoning
    except Exception as e:
        return "hybrid", f"route classifier failed ({e}), defaulting to hybrid concatenation"
