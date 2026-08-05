# AI Document Intelligence Platform

> Enterprise-grade AI ChatPDF + Knowledge Base  
> Python + LLM + RAG + OCR

## Overview

Upload documents (PDF, Word, Excel, Markdown, Web pages) and ask questions. AI automatically reads, summarizes, searches, and extracts information with **cited source references**.

### Example Workflow

```
Upload: 100-page-contract.pdf

Ask: "What are the termination conditions?"

AI: "According to Section 8.2, either party may terminate this agreement
     by providing 30 days written notice..."

[Source 1: Page 47, Section 8.2 — 92% match]
"...8.2 Termination. This Agreement may be terminated by either Party..."
```

## Features

| Feature | Description |
|---------|-------------|
| **Multi-format Upload** | PDF (with OCR), Word (.docx), Excel (.xlsx), Markdown, HTML, CSV, TXT |
| **Web URL Import** | Crawl and ingest web pages directly |
| **AI Q&A** | Ask questions, get answers with cited source references |
| **RAG Pipeline** | Semantic retrieval + LLM generation |
| **Document Summarization** | Auto-generate summaries and key points |
| **Information Extraction** | Extract specific fields (parties, dates, amounts, etc.) |
| **Semantic Search** | Find relevant passages across all documents |
| **Keyword Locator** | **Exact, case/whole-word matching that pinpoints EVERY occurrence with its page number and highlighted snippet** |
| **Hybrid Retrieval** | BM25 lexical search fused with semantic embedding (RRF) — works reliably even fully offline |
| **OCR Support** | Extract text from scanned PDFs via Tesseract |
| **Fallback Mode** | Works without LLM API key (retrieval-only mode) |

### Keyword Locator (精确关键词定位)

The platform includes a dedicated **Keyword** tab for exactly the use case
*"find every occurrence of X and tell me where it is"*:

- **Exact** literal matching (no fuzzy/semantic guessing) — reliable for both
  English words and Chinese terms.
- Returns **every** occurrence with its **document name, page number, and a
  highlighted context snippet**.
- Options: case-sensitive matching, whole-word matching (English).

This is powered by a pure-Python **BM25** index built over all indexed chunks,
combined with the semantic embedding search via **Reciprocal Rank Fusion (RRF)**
so that both natural-language questions and raw keyword queries retrieve well —
even with no internet access (no model download required).

## Architecture

```
┌─────────────────────────────────────────────────┐
│                   Frontend (HTML/CSS/JS)          │
│  Upload │ Document List │ AI Chat │ Search │ Summary  │
└──────────────────────┬──────────────────────────┘
                       │ REST API
┌──────────────────────▼──────────────────────────┐
│              FastAPI Backend                      │
│  ┌──────────┐ ┌──────────┐ ┌──────────────────┐ │
│  │ Documents │ │   Chat   │ │  Document Mgmt   │ │
│  │  Router   │ │  Router  │ │     Router       │ │
│  └────┬─────┘ └────┬─────┘ └────────┬─────────┘ │
│       │              │                │           │
│  ┌────▼──────────────▼────────────────▼───────┐  │
│  │              RAG Service                   │  │
│  │  ┌─────────┐ ┌──────────┐ ┌────────────┐  │  │
│  │  │Document │ │ Embedding│ │ Vector Store│  │  │
│  │  │ Service │ │  Service │ │ (NumPy +   │  │  │
│  │  │ + OCR   │ │(Neural / │ │  Cosine)   │  │  │
│  │  │         │ │ Offline) │ │            │  │  │
│  │  └─────────┘ └──────────┘ └────────────┘  │  │
│  │  ┌──────────────────────────────────────┐  │  │
│  │  │  Retrieval Service (BM25 + RRF fuse)  │  │  │
│  │  │  • Hybrid search   • Keyword locator  │  │  │
│  │  └──────────────────────────────────────┘  │  │
│  │  ┌──────────────────────────────────────┐  │  │
│  │  │         LLM Service (OpenAI API)      │  │  │
│  │  └──────────────────────────────────────┘  │  │
│  └────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────┘
```

## Quick Start

### 1. Install Dependencies

```bash
cd ai-doc-intelligence
pip install -r requirements.txt
```

### 2. Configure LLM (Optional but Recommended)

```bash
cp .env.example .env
# Edit .env and set your LLM_API_KEY
# Supports: OpenAI, Azure OpenAI, Ollama, vLLM, any OpenAI-compatible API
```

> **Without an API key**, the platform runs in **fallback mode**: 
> - Q&A returns retrieved passages instead of AI-generated answers
> - Summaries use extractive summarization
> - Search works normally

### 3. Run the Platform

```bash
python run.py
```

Open http://localhost:8000 in your browser.

## Configuration

All settings via environment variables (`.env` file):

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_API_KEY` | (empty) | OpenAI-compatible API key |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | API base URL |
| `LLM_MODEL` | `gpt-4o-mini` | Model name |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers model |
| `CHUNK_SIZE` | `500` | Text chunk size (chars) |
| `CHUNK_OVERLAP` | `100` | Overlap between chunks |
| `RETRIEVAL_TOP_K` | `5` | Number of chunks to retrieve |
| `OCR_ENABLED` | `true` | Enable OCR for scanned PDFs |
| `PORT` | `8000` | Server port |

### Using with Ollama (Local LLM)

```env
LLM_API_KEY=ollama
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=llama3
```

### Using with Azure OpenAI

```env
LLM_API_KEY=your-azure-key
LLM_BASE_URL=https://your-resource.openai.azure.com/openai/deployments/your-deployment
LLM_MODEL=your-deployment-name
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/documents/upload` | Upload a document file |
| `POST` | `/api/documents/upload-url` | Import from web URL |
| `GET` | `/api/documents` | List all documents |
| `GET` | `/api/documents/{id}` | Get document details |
| `DELETE` | `/api/documents/{id}` | Delete a document |
| `GET` | `/api/documents/{id}/summary` | Generate AI summary |
| `POST` | `/api/chat/ask` | Ask a question (RAG Q&A) |
| `POST` | `/api/chat/search` | Semantic search |
| `POST` | `/api/chat/extract` | Extract specific fields |
| `GET` | `/api/documents/health` | Health check |

## Supported File Types

| Format | Extensions | Notes |
|--------|-----------|-------|
| PDF | `.pdf` | Text + OCR fallback for scanned pages |
| Word | `.docx`, `.doc` | Paragraphs + tables |
| Excel | `.xlsx`, `.xls` | Multi-sheet support |
| Markdown | `.md`, `.markdown` | Strips formatting, keeps structure |
| HTML | `.html`, `.htm` | Cleans scripts/styles |
| CSV | `.csv` | Tabular text |
| Text | `.txt` | Plain text |

## Tech Stack

- **Backend**: FastAPI (Python 3.10+)
- **Embedding**: sentence-transformers (all-MiniLM-L6-v2)
- **Vector Store**: ChromaDB (local persistent)
- **LLM**: OpenAI-compatible API
- **OCR**: Tesseract (optional)
- **PDF Processing**: PyMuPDF
- **Frontend**: Vanilla HTML/CSS/JS (no build step)

## Project Structure

```
ai-doc-intelligence/
├── app/
│   ├── main.py              # FastAPI application
│   ├── config.py            # Configuration
│   ├── models/schemas.py    # Pydantic models
│   ├── services/
│   │   ├── document_service.py  # Text extraction + chunking
│   │   ├── ocr_service.py       # OCR (Tesseract)
│   │   ├── embedding_service.py # Sentence embeddings
│   │   ├── vector_store.py      # ChromaDB vector store
│   │   ├── llm_service.py       # LLM interaction
│   │   └── rag_service.py       # RAG pipeline
│   └── routers/
│       ├── documents.py     # Document management API
│       └── chat.py          # Chat/search API
├── static/                  # Frontend (HTML/CSS/JS)
├── data/                    # Runtime data (uploads, vector DB)
├── requirements.txt
├── run.py                   # Entry point
└── .env.example
```

## License

MIT
