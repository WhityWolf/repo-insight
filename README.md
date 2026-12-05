# Repo Insight — replication package

> **Português:** pacote de replicação do Trabalho de Conclusão de Curso *"Avaliação Comparativa de
> Pipelines RAG sobre Repositórios do GitHub: Métricas Automáticas e Estudo com Usuários"*
> (Departamento de Computação, Universidade Federal do Piauí, 2026). O texto do trabalho está em
> português; este repositório está em inglês. A interface da ferramenta Repo Insight está em
> português, a língua usada no estudo com participantes.

Code, data and results of the undergraduate thesis **"Comparative Evaluation of RAG Pipelines over
GitHub Repositories: Automatic Metrics and a User Study"** (Department of Computing, Federal
University of Piauí, Brazil, 2026; written in Portuguese).

The thesis compares five ways of answering questions about a GitHub repository's **history**
(commits, pull requests, issues and contributors, not its source code), all built from the **same
data extraction**:

| Pipeline | Retrieval |
|---|---|
| Vector | dense search (BGE-M3, pgvector) + BM25, RRF fusion, cross-encoder reranking |
| Graph | an LLM writes Cypher over a knowledge graph (Neo4j, 11 node types, 24 relationship types) |
| Text-to-SQL | an LLM writes SQL over the same model stored as relational tables (PostgreSQL) |
| Hybrid | runs vector and graph retrieval and concatenates both contexts |
| Adaptive | a router picks a single route (`sql`, `graph`, `vector` or `hybrid`) per question |

The evaluation has two parts: an automatic one, with RAGAS over 41 questions with reference answers,
and a human one, a blind pairwise comparison by students in the **Repo Insight** web tool (`app/`).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24853493.svg)](https://doi.org/10.5281/zenodo.24853493)

## How to cite

If you use this code or data, please cite the thesis and this replication package:

> Carvalho, F. H. A.; Avelino, G. A. *Comparative Evaluation of RAG Pipelines over GitHub
> Repositories: Automatic Metrics and a User Study* (in Portuguese: *Avaliação Comparativa de
> Pipelines RAG sobre Repositórios do GitHub: Métricas Automáticas e Estudo com Usuários*).
> Undergraduate thesis, Department of Computing, Federal University of Piauí, Teresina, Brazil, 2026.

> Carvalho, F. H. A.; Avelino, G. A. *Repo Insight — replication package*. Zenodo, 2026.
> https://doi.org/10.5281/zenodo.24853493

```bibtex
@misc{carvalho2026repoinsight,
  author    = {Carvalho, Felipe Holanda Aguiar de and Avelino, Guilherme Amaral},
  title     = {Repo Insight -- replication package},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24853493},
  url       = {https://doi.org/10.5281/zenodo.24853493}
}
```

## Contents

```
.
├── src/repo_insight/        # extraction, ingestion (vector + graph + relational) and the five pipelines
│   ├── extract/             #   commits (PyDriller), PRs/issues (GraphQL), simplified SZZ, commit links
│   ├── graph_model.py       #   graph schema and loader (Neo4j)
│   ├── sql_model.py         #   relational schema and loader (PostgreSQL)
│   ├── query*.py            #   the pipelines; router.py = the adaptive router
│   └── eval_ragas.py        #   RAGAS evaluation (references / generate / score)
├── app/                     # Repo Insight: web application (FastAPI + HTML/CSS/JS, UI in Portuguese)
├── eval/golden.jsonl        # the 41 questions, reference answers and reference queries
├── eval/abstractive_raw_*   # raw corpus rows used to write the abstractive reference answers
├── results/ragas/           # RAGAS answers and scores (the run used in the thesis is 20261026-052140-refs-v2)
├── results/cost/            # token usage and cost per question (cost table in the thesis)
├── analysis/                # analysis scripts (votes, cost, commit-link counts)
├── human_data/              # human evaluation data (see "Participant data")
├── scripts/loadtest/        # web app load test (simulated users, simulated LLM)
├── Dockerfile               # web app image
├── requirements.txt
└── .env.example             # required environment variables
```

Files behind each result in the thesis:

| Thesis | File |
|---|---|
| RAGAS means per pipeline and per category | `results/ragas/20261026-052140-refs-v2_summary.json` and `_scores.jsonl` |
| Evaluated answers (with contexts) | `results/ragas/20261026-052140-refs-v2_responses.jsonl` |
| First scoring (abstractive references v1) | `results/ragas/20261026-052140_*` |
| Executed reference queries | `results/ragas/references_2026-10-24.txt` |
| Cost per question | `results/cost/*.jsonl` (produced by `analysis/measure_cost.py`) |
| Votes per pipeline and per pair, Bradley-Terry | `analysis/analyze_votes.py` over `human_data/votes.csv` |
| Questionnaire (SUS, statements, problem situations) | `human_data/aggregate_results.md` |

## Requirements

- Python 3.11 or newer;
- PostgreSQL with the pgvector extension (holds the vector index **and** the Text-to-SQL tables);
- Neo4j 5 (a free Neo4j Aura instance works for the command-line scripts; the web app starts a
  local Neo4j Community server per repository and needs Java);
- a GitHub token (`GITHUB_TOKEN`) and an Anthropic API key (`ANTHROPIC_API_KEY`). Embeddings and
  reranking run locally; only querying uses the LLM.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # fill in the keys and connections

# local PostgreSQL + pgvector:
docker run -p 5432:5432 -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=repo_insight pgvector/pgvector:pg16
```

Run every command from the package root.

## Reproducing the automatic evaluation

```bash
# 1. Single extraction -> pgvector + Neo4j + PostgreSQL (repository and limits in src/repo_insight/config.py)
python src/repo_insight/ingest_all.py

# 2. Run the reference queries of the golden set (no LLM)
python src/repo_insight/eval_ragas.py references

# 3. Generate the five pipelines' answers and score them with RAGAS
python src/repo_insight/eval_ragas.py generate
python src/repo_insight/eval_ragas.py score results/ragas/<run>_responses.jsonl
```

The RAGAS judge is set by `EVAL_JUDGE_MODEL` (in the thesis, `claude-sonnet-4-5`, which accepts
temperature 0). The generator is Claude Opus 5.5 (`ANTHROPIC_MODEL=claude-opus-5-5`).

**Limits of reproduction.** The thesis corpus (`tiangolo/fastapi`: 500 commits, 500 PRs and 54
issues) was extracted and frozen on 2026-10-24, with a 180-day window counted back from that date. A
new extraction today covers a different window, so the reference answers in `eval/golden.jsonl` no
longer apply to it. To reproduce the **scores** without re-extracting, run `score` on the published
responses file. Also, the thesis RAGAS run used the 22-relationship schema, before the `REFERENCES`
and `PART_OF` relationships were added during the main period of the human evaluation, and the
current prompts already include examples with those relationships.

## Running Repo Insight (web application)

```bash
uvicorn app.main:app --reload --reload-dir app --reload-dir src
```

The `--reload-dir` flags are required: without them, the clone of each analysed repository, made
inside the project folder, restarts the server in the middle of ingestion. To deploy on a virtual
machine, use the `Dockerfile`. Accounts are created from the command line:

```bash
python -m app.users add admin --name "Administrator" --admin   # prints a temporary password
python -m app.users --help
```

The administrator analyses public repositories from the interface, follows the votes on the
"Votos" page and can switch on "Modo de teste" (test mode), which shows the pipeline behind each
answer and marks votes so they are left out of the analysis. The pipelines compared in the arena
are set by `ARENA_PIPELINES` (default: `vector,graph,adaptive`).

## Participant data

The human evaluation was carried out with students of a UFPI course. The questionnaire told
participants that their answers would be used **only in aggregate**, and the questions asked in the
chat name team members. Therefore:

- `human_data/aggregate_results.md` contains only the aggregate results reported in the thesis
  (votes per pipeline, question categories, SUS, statements and problem situations);
- `human_data/votes.csv` (produced by `analysis/export_votes.py`) has one vote per row **without
  any text**: period, sequential participant, conversation and repository codes, the two pipelines
  compared and the verdict (`a`, `b`, `tie` or `both_bad`). This is enough to reproduce the vote
  analysis;
- **not** published: the questions, answers and vote reasons, the individual questionnaire
  answers, the participant list and the team repositories.

## License

- **Code** (`src/`, `app/`, `analysis/`, `scripts/`, `Dockerfile`): [BSD 3-Clause](LICENSE).
- **Data and results** (`eval/`, `results/`, `human_data/`):
  [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
  They may be reused with attribution to this work.

The automatic evaluation corpus comes from the public repository
[`fastapi/fastapi`](https://github.com/fastapi/fastapi), distributed under the MIT license. Excerpts
from it (commit messages, PR and issue titles and descriptions) that appear in `eval/` and
`results/` remain under the original terms of the project and its authors.