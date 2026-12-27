# Multiple RAG Architectures

**Nine retrieval-augmented generation architectures behind one Django API.** Naive, Advanced, Modular, Agentic, Graph, Corrective, Self, Adaptive and Multimodal RAG, each built as its own LangGraph graph and all sharing the same documents, tools and tests.

![Python 3.12+](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![Django 6.1](https://img.shields.io/badge/Django-6.1-0C4B33?logo=django&logoColor=white)
![django-bolt 0.14](https://img.shields.io/badge/django--bolt-0.14-B7410E)
![LangGraph 1.3](https://img.shields.io/badge/LangGraph-1.3-1C3C3C)
![LangChain 1.7](https://img.shields.io/badge/LangChain-1.7-1C3C3C)

![System overview: files are ingested into a vector index, a keyword index, a knowledge graph and a business database. Nine LangGraph graphs use them together with a reasoner and answer through a django-bolt API.](docs/images/overview.png)

- **Nine real architectures.** Every one is a separate graph with its own decisions, loops and fallbacks.
- **31 use cases, all tested.** From PDF chatbots and legal search to fraud investigation and scanned documents.
- **Runs without an API key.** Small local models do the reasoning by default. One setting switches the same graphs to Claude or any other LangChain chat model.
- **Reads seven kinds of content.** Text, tables, charts, diagrams, scans, audio and video.
- **Shows its work.** Answers cite the page, timestamp or SQL query they come from, and list every step that led there.

## Not every RAG solves the same problem

All nine architectures answered the same 48 questions. None of the questions had been used during development.

![Heatmap of questions solved per architecture and kind of question. Modular, Agentic and Adaptive RAG solve 44 of 48, Naive RAG solves 32.](docs/images/benchmark.png)

- **Plain facts need nothing fancy.** Naive RAG solves all of them.
- **Counts and totals need a database.** Only the architectures that can query one get past 1 of 6.
- **Relationships need a graph.** Graph RAG solves 6 of 6, text search alone at most 2.
- **Choosing a strategy per question pays off.** Adaptive RAG ties for first place with Modular and Agentic RAG.

The numbers compare architectures, not products: the corpus is small and fictional, there are six questions of each kind, and the reasoning is done by the offline models. Reproduce them with `python manage.py evaluate`. Every single answer is in [`docs/results/benchmark.json`](docs/results/benchmark.json).

## The nine architectures

![Flow diagrams of the nine LangGraph graphs](docs/images/architectures.png)

| Architecture | What it adds | Tested use cases |
|---|---|---|
| **Naive** | Chunks, embeddings, vector search, answer | PDF chatbot, company knowledge assistant, documentation Q&A |
| **Advanced** | Query rewriting, metadata filters, hybrid search, reranking, context compression | Enterprise knowledge base, legal document search, banking policy assistant |
| **Modular** | A planner that combines vector, keyword, SQL and graph modules in parallel | Multi-domain platform, enterprise assistant, SQL + vectors + graph combined |
| **Agentic** | A loop that decides what to look up next, where, and when to stop | Research assistant, financial analysis, document comparison, investigation |
| **Graph** | Multi-hop traversal of entities and relationships | Ownership analysis, fraud investigation, supply chain, organizational knowledge |
| **Corrective** | Grades the evidence, repairs weak retrieval, declines if nothing holds up | Legal AI, regulatory research, enterprise knowledge, reliable evidence |
| **Self-RAG** | Checks if retrieval is needed, if passages are relevant, if the answer is supported | Knowledge assistant, research, evidence-based answers |
| **Adaptive** | Routes to a direct answer, vector, keyword, agentic or graph retrieval | AI platform, multi-domain assistant, customer support |
| **Multimodal** | Searches each kind of content separately and cites pages and timestamps | Financial reports, research papers, technical manuals, scans |

[**docs/architectures.md**](docs/architectures.md) explains each one with its graph and a real run.

### Questions that need more than one step

The second half of this question can only be looked up once the first half is answered. Agentic RAG finds the supplier in the database, then searches that supplier's contract.

![Terminal output of an agentic run: it queries the database, finds Nordwind Components, then searches its supply agreement for the penalty](docs/images/trace.png)

### Questions about any format

![Six example questions about a chart, a scan, a diagram, a table, an audio recording and a video, with the answers the system gave](docs/images/formats.png)

## Quick start

You need [uv](https://docs.astral.sh/uv/) and [Tesseract](https://tesseract-ocr.github.io/) (`brew install tesseract` or `apt install tesseract-ocr`).

```bash
git clone https://github.com/mehedihasan555552/Multiple-RAG-architecture.git
cd Multiple-RAG-architecture
uv sync
uv run python manage.py seed_demo      # creates the databases and loads 31 sample files
uv run python manage.py runbolt --dev  # http://localhost:8000/docs
```

`seed_demo` downloads about 290 MB of local models the first time. No API key is needed.

Ask from the command line:

```bash
uv run python manage.py ask adaptive "Which products are affected if Kestrel Mining stops deliveries?"
```

Or over HTTP:

```bash
curl localhost:8000/api/rag/corrective/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What does clause 11.2 say?"}'
```

```jsonc
{
  "answer": "Confidential information must be protected for five years after the agreement ends. [1] ...",
  "answered": true,
  "citations": [
    {"number": 1, "title": "Master Services Agreement with ...", "section": "11.2 Confidentiality", ...}
  ],
  "trace": [
    {"step": "retrieve", "summary": "Vector search found 4 passages from ...", ...},
    {"step": "grade", "summary": "0 correct, 0 ambiguous, 4 incorrect. Verdict: incorrect.", ...},
    {"step": "correct", "summary": "Searched again and kept 4 passages from ...", ...},
    ...
  ]
}
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/rag/{architecture}/query` | Answer a question, with citations and trace |
| `POST /api/rag/{architecture}/stream` | The same, sending each step as a server-sent event while the graph runs |
| `POST /api/compare` | Ask several architectures the same question |
| `GET /api/architectures` | All architectures, with their graphs as Mermaid diagrams |
| `GET /api/runs` | Past runs |
| `GET` or `POST /api/collections` | List collections or create one |
| `DELETE /api/collections/{slug}` | Delete a collection with all its documents |
| `GET /api/collections/{slug}/documents` | List the documents of a collection |
| `POST /api/collections/{slug}/documents` | Upload a PDF, Markdown, text, CSV, image, audio or video file |
| `DELETE /api/documents/{id}` | Delete a document |
| `GET /api/collections/{slug}/graph` | Explore the knowledge graph around an entity |

Interactive documentation is at `/docs`. The Django admin at `/admin` lists documents, graph entities and runs; create a login for it with `uv run python manage.py createsuperuser`.

<details>
<summary>Screenshot of the API documentation</summary>

![Swagger UI with the RAG and knowledge base endpoints](docs/images/api_docs.png)

</details>

## Use a language model

Copy `.env.example` to `.env` and name any [LangChain chat model](https://docs.langchain.com/oss/python/integrations/chat):

```bash
RAG_LLM=anthropic:claude-opus-5-6
```

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

The graphs stay the same. The model then writes fluent answers, handles free wording, extracts relationships from any prose, writes its own SQL and looks at the original pictures. For other providers, add their package, for example `uv add langchain-openai`. Claude Opus 5.6 requires 30-day data retention; with zero data retention, use `claude-opus-5-5`.

## How it is built

```
config/            Django settings, URLs and the API
apps/
  core/            Errors, API keys, text utilities
  reasoning/       One Reasoner interface: LocalReasoner (offline) and LLMReasoner (LangChain)
  knowledge/       Documents, loaders for every format, vector, keyword and graph indexes
  analytics/       The business database and the checks for generated SQL
  rag/             The nine graphs, the engine that runs them, run history, API
  evaluation/      Use cases, benchmark questions and the evaluate command
sample_data/       31 fictional documents and the business data
tests/             299 tests
```

Decisions worth knowing about:

- **Graphs never touch the ORM.** LangGraph runs nodes on worker threads, so each run gets a read-only snapshot of the knowledge base. An answer cannot mix two versions of a collection.
- **Generated SQL passes three independent checks.** It is parsed and must be a single `SELECT` on known tables, the connection is read-only, and rows and run time are limited. The data lives in a separate database, away from user accounts.
- **Several processes stay in step.** An embedded Chroma index does not notice what other processes write. Every change replaces a revision in the database, which tells each process to reopen the index.
- **Reindexing causes no downtime.** The new index is built next to the old one and then takes its place.
- **Documents are untrusted.** Their text is escaped before it reaches a prompt, and invented citation numbers are removed from answers.

## Tests

```bash
uv run pytest                       # 299 tests, about a minute and a half
uv run python manage.py evaluate    # use cases and benchmark
```

The tests run offline with the real embedding, reranking, text recognition and speech models. The language model path is tested over HTTP against a local stand-in for the Anthropic API that rejects requests the documentation does not allow. It has not been run against a live model yet. To do that with your own key:

```bash
RAG_LIVE_LLM=anthropic:claude-opus-5-6 uv run pytest -m live
```

## Limits

- **Offline answers are quotes.** They are accurate but not fluent, and very indirect wording can miss. "How big can a bank transfer be today before extra checks kick in at Verden?" does not find the due diligence threshold.
- **Offline, a passage on the right subject can pass for an answer.** Asked how many employees a bank has, most architectures quote a policy sentence about people who own 50 percent of a customer. A language model should judge this better.
- **Graph RAG answers from relationships even when the question is about something else.** Use it through Adaptive RAG, which sends it only the questions it is good at.
- **Offline relationship extraction knows 18 sentence patterns,** such as "X supplies Y to Z". Offline chart reading needs values printed on the chart.
- **One machine.** SQLite, uploads and the embedded vector index live in `var/`, where several server processes can share them. Several machines would need a shared database and file storage, which is not set up here.

## Production settings

Set these in `.env`. With debug mode off, the server refuses to start without a secret key and API keys.

```bash
DJANGO_DEBUG=false
DJANGO_SECRET_KEY=...
DJANGO_ALLOWED_HOSTS=rag.example.com
RAG_API_KEYS=first-key,second-key
```

Clients then send a key in the `X-API-Key` header. Run `python manage.py collectstatic` once for the admin's styles, and serve everything over HTTPS. To keep the vectors in a separate Chroma server, set `CHROMA_URL` and run `python manage.py reindex`.
