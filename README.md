# RAG AI Agent

A Retrieval-Augmented Generation (RAG) application that lets users upload PDF documents, indexes them into a vector database, and answers natural language questions by retrieving relevant document sections and generating responses using a local LLM.

## Architecture

```
PDF Upload --> PDFReader --> SentenceSplitter --> SentenceTransformer (embed)
          --> Qdrant (store vectors + metadata)

Question --> SentenceTransformer (embed query) --> Qdrant (cosine search, top-k)
         --> Retrieved chunks + question --> Qwen2.5-1.5B-Instruct (generate answer)
         --> Answer + source references --> Frontend
```

### Project Structure

```
.
├── main.py             # FastAPI server, REST endpoints, Inngest orchestration
├── data_loader.py      # PDF reading, text chunking, embedding generation
├── vector_db.py        # Qdrant vector database wrapper
├── custom_types.py     # Pydantic models for pipeline type safety
├── static/
│   └── index.html      # Single-page frontend (dark-themed UI)
├── pyproject.toml      # Project dependencies
└── .env                # Environment variables
```

### Component Overview

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Web Framework** | FastAPI | REST API + static file serving |
| **Orchestration** | Inngest | Event-driven pipeline execution with retries and observability |
| **PDF Parsing** | LlamaIndex PDFReader | Extract text content from uploaded PDFs |
| **Text Chunking** | LlamaIndex SentenceSplitter | Split documents into overlapping chunks (1000 chars, 200 overlap) |
| **Embeddings** | `all-MiniLM-L6-v2` (SentenceTransformers) | Generate 384-dim vector embeddings locally |
| **Vector Database** | Qdrant | Store and search document vectors using cosine similarity |
| **LLM** | `Qwen/Qwen2.5-1.5B-Instruct` | Generate answers from retrieved context, runs locally on GPU (MPS/CUDA) |
| **Frontend** | Vanilla HTML/CSS/JS | Drag-and-drop PDF upload, chat-style Q&A interface |

## Getting Started

### Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (package manager)
- [Docker](https://www.docker.com/) (for Qdrant)
- Node.js (for Inngest CLI)

### 1. Start Qdrant

```bash
docker run -p 6333:6333 qdrant/qdrant
```

### 2. Start Inngest Dev Server

```bash
npx inngest-cli@latest dev
```

This opens the Inngest dashboard at `http://127.0.0.1:8288` for monitoring pipeline runs.

### 3. Install Dependencies

```bash
uv sync
```

### 4. Run the Application

```bash
uv run uvicorn main:app --reload
```

Open `http://127.0.0.1:8000` in your browser.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Serves the frontend UI |
| `POST` | `/api/upload` | Upload a PDF file (multipart form data). Chunks, embeds, and stores in Qdrant |
| `POST` | `/api/query` | Send a question (`{"question": "...", "top_k": 5}`). Returns generated answer with sources |
| `DELETE` | `/api/documents` | Clear all ingested documents from the vector database |

## How It Works

1. **Ingest**: Upload a PDF through the web UI or API. The document is parsed, split into overlapping text chunks, embedded using SentenceTransformers, and stored in Qdrant with source metadata.

2. **Query**: Ask a question through the chat interface. The question is embedded, and the top-k most similar chunks are retrieved from Qdrant via cosine similarity search.

3. **Generate**: The retrieved chunks are passed as context to the Qwen2.5-1.5B-Instruct LLM, which generates a detailed answer grounded in the document content. Source file references are returned alongside the answer.

4. **Orchestrate**: Inngest provides an event-driven layer with step functions, automatic retries, and an observability dashboard for monitoring the ingest and query pipelines.

## Future Enhancements

- **Rate Limiting** — Protect API endpoints from excessive requests using token bucket or sliding window strategies
- **Throttling** — Control request throughput to prevent resource exhaustion during heavy ingestion or query loads
- **Concurrency Control** — Manage parallel pipeline executions via Inngest's built-in concurrency primitives to ensure stable performance under high traffic

## Tech Stack

- **Backend**: Python, FastAPI, Inngest
- **ML/AI**: SentenceTransformers, Transformers (HuggingFace), PyTorch
- **Vector DB**: Qdrant
- **PDF Processing**: LlamaIndex
- **Frontend**: HTML, CSS, JavaScript
