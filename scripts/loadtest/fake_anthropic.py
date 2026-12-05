"""
Stand-in for the Anthropic API, for load-testing the web app without spending
on the LLM. Run it inside the app container and start the app with
ANTHROPIC_BASE_URL=http://127.0.0.1:9999. Each call waits FAKE_LATENCY seconds
("min,max", default "5,15") and returns the shape its caller expects: route,
document types, real read-only Cypher/SQL (so Neo4j and Postgres are really
queried) or an answer marked [TESTE].

NEVER leave this on while participants use the site: every answer is fake.

    python scripts/loadtest/fake_anthropic.py [port]
"""
import asyncio
import json
import os
import random
import sys
import uuid
from collections import Counter

import uvicorn
from fastapi import FastAPI, Request

_low, _high = (float(x) for x in os.getenv("FAKE_LATENCY", "5,15").split(","))

_CYPHER = """```cypher
MATCH (c:Contributor)-[:AUTHORED_COMMIT]->(k:Commit)
RETURN c.id AS contributor, count(k) AS commits ORDER BY commits DESC LIMIT 10
```"""
_SQL = """```sql
SELECT c.github_login, count(*) AS commits FROM commits k
JOIN contributors c ON k.author_contributor_id = c.id
GROUP BY c.github_login ORDER BY commits DESC LIMIT 10
```"""
_ROUTES = ["graph"] * 4 + ["vector"] * 3 + ["sql"] * 2 + ["hybrid"]
_ANSWER = "[TESTE] Resposta simulada pelo servidor de carga; não vem de um modelo. " + "Lorem ipsum dolor sit amet. " * 50

app = FastAPI()
_calls: Counter = Counter()


def _classify(body: dict) -> tuple[str, str]:
    props = ((body.get("output_config") or {}).get("format") or {}).get("schema", {}).get("properties", {})
    if "route" in props:
        return "route", json.dumps({"route": random.choice(_ROUTES), "reasoning": "[TESTE] rota simulada"})
    if "types" in props:
        return "types", json.dumps({"types": ["commit", "pull_request"]})
    prompt = json.dumps([body.get("system", ""), body.get("messages", [])])
    if "```cypher" in prompt:
        return "cypher", _CYPHER
    if "```sql" in prompt:
        return "sql", _SQL
    return "answer", _ANSWER


@app.post("/v1/messages")
async def messages(request: Request):
    body = await request.json()
    kind, text = _classify(body)
    _calls[kind] += 1
    await asyncio.sleep(random.uniform(_low, _high))
    return {
        "id": f"msg_{uuid.uuid4().hex}",
        "type": "message",
        "role": "assistant",
        "model": body.get("model", "fake"),
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


@app.get("/stats")
def stats():
    return dict(_calls)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9999
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
