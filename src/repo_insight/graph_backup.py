"""
Dump / restore the whole Neo4j graph (config.NEO4J_URI) to / from a JSON file.

Exists because the web app's ingest wipes the shared Aura instance
(ingest_graph.build_graph_store()), which also holds the frozen corpus the
RAGAS evaluation was generated from — a dump taken first lets that exact graph
be restored later without re-extracting (re-extraction would not reproduce it:
the LOOKBACK_DAYS window and GitHub data both move).

    python src/repo_insight/graph_backup.py dump data/backups/graph_YYYYMMDD.json
    python src/repo_insight/graph_backup.py restore data/backups/graph_YYYYMMDD.json

`restore` wipes the target graph first, recreates graph_model's constraints and
then every node and relationship, batched like graph_model's loaders. Property
values are the plain types graph_model writes (str/int/float/bool/lists); any
Neo4j temporal value would be stored as its ISO string.
"""
import argparse
import json
from pathlib import Path

from neo4j import GraphDatabase

import config
from graph_model import create_schema

_BATCH_SIZE = 500
_TMP_KEY = "__backup_id"


def _json_default(value):
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def dump(path: Path) -> None:
    driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USERNAME, config.NEO4J_PASSWORD))
    with driver.session() as session:
        nodes = [
            {"id": r["id"], "labels": r["labels"], "props": r["props"]}
            for r in session.run("MATCH (n) RETURN elementId(n) AS id, labels(n) AS labels, properties(n) AS props")
        ]
        rels = [
            {"start": r["start"], "end": r["end"], "type": r["type"], "props": r["props"]}
            for r in session.run(
                "MATCH (a)-[r]->(b) RETURN elementId(a) AS start, elementId(b) AS end, "
                "type(r) AS type, properties(r) AS props"
            )
        ]
    driver.close()

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"nodes": nodes, "relationships": rels}, f, ensure_ascii=False, default=_json_default)
    print(f"✅ Dumped {len(nodes)} nodes and {len(rels)} relationships to {path}")


def _batches(rows: list) -> list:
    return [rows[i : i + _BATCH_SIZE] for i in range(0, len(rows), _BATCH_SIZE)]


def restore(path: Path) -> None:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USERNAME, config.NEO4J_PASSWORD))
    with driver.session() as session:
        print("🧹 Clearing target graph before restore...")
        session.run("MATCH (n) DETACH DELETE n")
        create_schema(session)

        # Labels/relationship types can't be query parameters, so group by them.
        by_labels: dict[tuple, list] = {}
        for n in data["nodes"]:
            by_labels.setdefault(tuple(n["labels"]), []).append({"id": n["id"], "props": n["props"]})
        for labels, rows in by_labels.items():
            label_str = "".join(f":`{label}`" for label in labels)
            for batch in _batches(rows):
                session.run(
                    f"UNWIND $rows AS row CREATE (n{label_str}) SET n = row.props, n.{_TMP_KEY} = row.id",
                    rows=batch,
                )

        session.run(f"CREATE INDEX backup_tmp IF NOT EXISTS FOR (n:`{_TMP_KEY}`) ON (n.{_TMP_KEY})")
        session.run(f"MATCH (n) SET n:`{_TMP_KEY}`")
        by_type: dict[str, list] = {}
        for r in data["relationships"]:
            by_type.setdefault(r["type"], []).append(r)
        for rel_type, rows in by_type.items():
            for batch in _batches(rows):
                session.run(
                    f"UNWIND $rows AS row "
                    f"MATCH (a:`{_TMP_KEY}` {{{_TMP_KEY}: row.start}}), (b:`{_TMP_KEY}` {{{_TMP_KEY}: row.end}}) "
                    f"CREATE (a)-[r:`{rel_type}`]->(b) SET r = row.props",
                    rows=batch,
                )

        session.run(f"MATCH (n:`{_TMP_KEY}`) REMOVE n:`{_TMP_KEY}`, n.{_TMP_KEY}")
        session.run("DROP INDEX backup_tmp IF EXISTS")
        counts = session.run(
            "MATCH (n) WITH count(n) AS nodes OPTIONAL MATCH ()-[r]->() RETURN nodes, count(r) AS rels"
        ).single()
    driver.close()
    print(f"✅ Restored {counts['nodes']} nodes and {counts['rels']} relationships from {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dump/restore the Neo4j graph to/from JSON.")
    parser.add_argument("command", choices=["dump", "restore"])
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    dump(args.path) if args.command == "dump" else restore(args.path)
