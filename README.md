# Insurance AI Assistant – Hybrid RAG – On-Premise Retrieval & Cloud LLM Inference

Production-oriented prototype, containerized Retrieval-Augmented Generation (RAG) service for querying multilingual insurance policy documents (`DE` / `EN`) with strict grounding, source citations, and automatic refusal on out-of-scope questions.

---

## Architecture & Tech Stack

- **API & RAG Pipeline:** FastAPI + SQLAlchemy (`Python 3.11+`)
- **Vector Database:** PostgreSQL with `pgvector` (`cosine_distance` similarity search)
- **Embeddings (Local / On-Premise):** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **LLM Reasoning:** Anthropic Claude API (`claude-haiku-4-5` / `claude-sonnet-4-6`)
- **Reverse Proxy & Internal TLS:** Caddy (`https://insurance.home.arpa`)
- **Containerization:** Docker & Docker Compose

```text
Client ──▶ Caddy (TLS) ──▶ FastAPI (:8001) ──┬──▶ Local MiniLM Embeddings ──▶ PostgreSQL + pgvector
                                             └──▶ Anthropic Claude API (Grounded Generation)
```

---

## Key Features

- **Multilingual Semantic Search:** Queries in German or English retrieve relevant policy sections across both German (`hausrat_bedingungen_de.md`) and English (`home_insurance_terms_en.md`) documents.
- **Strict Grounding & Refusal Logic:** Returns `"answered": false` when no chunks pass the similarity threshold or when the model detects insufficient policy coverage (`REFUSAL:` prefix), preventing hallucinated coverage claims.
- **Transparent Citations & Metrics:** Every `/query` response includes matched excerpts, document names, section titles, cosine similarity scores, and step-by-step latency (`retrieval_ms`, `generation_ms`, `total_ms`).
- **Model Benchmarking:** Built-in CLI benchmark (`scripts/benchmark.py`) comparing latency, token consumption, keyword coverage, and refusal accuracy across Claude models.

---

## Project Structure

```text
insurance-ai-assistant/
├── app/
│   ├── config.py          # Environment & RAG threshold settings
│   ├── database.py        # SQLAlchemy engine & session management
│   ├── embeddings.py      # Local SentenceTransformer embedding model
│   ├── llm_client.py      # Anthropic Claude API integration
│   ├── main.py            # FastAPI endpoints (/health, /query)
│   ├── models.py          # pgvector PolicyChunk ORM model
│   ├── rag.py             # Retrieval, grounding & refusal pipeline
│   └── schemas.py         # Pydantic request/response models
├── data/
│   └── sample_policies/   # Sample DE & EN household insurance policies
├── scripts/
│   ├── ingest.py          # Markdown chunking, embedding & upsert script
│   └── benchmark.py       # Multi-model latency, token & accuracy benchmark
├── tests/                 # Automated pytest suite
├── docker-compose.yml
├── Dockerfile
├── .env.example
└── README.md
```

---

## Quick Start

### 1. Configure Environment

Copy the example environment file and set your Anthropic API key and database credentials:

```bash
cp .env.example .env
```

Key variables in `.env`:

```env
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-haiku-4-5
TOP_K_CHUNKS=4
MAX_COSINE_DISTANCE=0.65
```

### 2. Build and Start Containers

```bash
docker compose up -d --build
```

Verify service health:

```bash
curl -s http://127.0.0.1:8001/health
```

### 3. Ingest Policy Documents

Load and embed the sample Markdown policies into `pgvector`:

```bash
docker compose exec api python -m scripts.ingest --data-dir data/sample_policies
```

Expected output:

```text
Ingestion complete using 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'. Upserted 7 chunks.
```

---

## API Usage

### `GET /health`

Returns database connectivity, embedding model name, and indexed chunk count.

```json
{
  "status": "ok",
  "database": "ok",
  "llm_provider": "configured",
  "embedding_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
  "chunk_count": 7
}
```

### `POST /query`

**In-scope policy question:**

```bash
curl -s -X POST "http://127.0.0.1:8001/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "Ist ein Wasserschaden durch eine defekte Waschmaschine versichert?"}'
```

**Out-of-scope question (triggers refusal):**

```bash
curl -s -X POST "http://127.0.0.1:8001/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "Deckt die Versicherung Schäden durch einen Absturz meiner Kameradrohne im Ausland?"}'
```

---

## Reverse Proxy & TLS (Caddy)

When exposing the FastAPI service (`:8001`) on an external Docker network (`lan_proxy`) behind Caddy:

```caddyfile
insurance.home.arpa {
    tls internal
    reverse_proxy insurance_rag_api:8001
}
```

Reload Caddy after updating the `Caddyfile`:

```bash
docker compose exec caddy caddy reload --config /etc/caddy/Caddyfile
```

---

## Testing & Model Benchmark

### Run Unit & Integration Tests

```bash
docker compose exec api pytest -v
```

### Run Claude Model Benchmark

Compare speed, token usage, and answer quality between `claude-haiku-4-5` and `claude-sonnet-4-6`:

```bash
docker compose exec api python -m scripts.benchmark \
  --model-a claude-haiku-4-5 \
  --model-b claude-sonnet-4-6
```

### Measured Benchmark Results (On-Premise CPU Retrieval + Anthropic API)

- **Warm Retrieval Latency (`pgvector` + local MiniLM):** ~`93 – 108 ms` *(cold first-query model load: ~`4051 ms`)*

| Metric (4-Case Eval Suite) | `claude-haiku-4-5` | `claude-sonnet-4-6` | Takeaway |
| :--- | :---: | :---: | :--- |
| **Avg. Generation Latency** | `2651.7 ms` | `5419.8 ms` | Haiku is **~2.04× faster** |
| **Total Input Tokens** | `3,786` | `3,790` | Identical context footprint |
| **Total Output Tokens** | `897` | `1,265` | Haiku is **~29% more concise** |
| **Total Tokens Used** | `4,683` | `5,055` | Lower cost per query with Haiku |
| **Exclusion Edge Case (`EN_APPLIANCE_REPAIR`)** | Conservative (`REFUSAL:`) | Direct exclusion (`3/3` keywords) | Sonnet handles nuanced exclusions better |
| **Out-of-Scope Refusal (`DE_REFUSAL_DRONE`)** | Pass (`answered: false`) | Pass (`answered: false`) | Both reliably refuse unsupported claims |

**Recommendation:** Use `claude-haiku-4-5` as the default production model for fast turnaround (~2.7 s) and lower token cost, and route complex multi-clause exclusion queries to `claude-sonnet-4-6`.

---

## Security & Git Hygiene

- `.env` is excluded via `.gitignore` — never commit real API keys or database passwords.
- Only `.env.example` and sanitized sample policy files are tracked in version control.
