"""
AI Document Intelligence Platform - Main Application
Enterprise-grade AI ChatPDF + Knowledge Base
"""
import logging
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path

from app.config import settings
from app.routers import documents, chat
from app.services.embedding_service import EmbeddingService

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="""
## Enterprise AI Document Intelligence Platform

Upload documents (PDF, Word, Excel, Markdown, Web) and ask questions.
AI automatically reads, summarizes, searches, and extracts information.

### Features
- **Multi-format support**: PDF (with OCR), Word, Excel, Markdown, HTML, CSV
- **RAG pipeline**: Semantic retrieval + LLM generation with citations
- **AI Q&A**: Ask questions, get answers with source references
- **Document summarization**: Auto-generate summaries and key points
- **Information extraction**: Extract specific fields from documents
- **Semantic search**: Find relevant passages across all documents
    """,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routers
app.include_router(documents.router)
app.include_router(chat.router)

# Serve static frontend files
static_dir = Path(__file__).resolve().parent.parent / "static"
if static_dir.exists():
    app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")


@app.on_event("startup")
async def startup_event():
    logger.info("=" * 60)
    logger.info(f"  {settings.APP_NAME} v{settings.APP_VERSION}")
    logger.info("=" * 60)
    logger.info(f"  LLM: {'Configured (' + settings.LLM_MODEL + ')' if settings.LLM_API_KEY else 'Not configured (fallback mode)'}")
    # Pre-load embedding model so first request doesn't hang on network download
    embed_svc = EmbeddingService()
    embed_svc.ensure_loaded()
    logger.info(f"  Embedding: {settings.EMBEDDING_MODEL} ({embed_svc.get_mode()})")
    logger.info(f"  OCR: {'Enabled' if settings.OCR_ENABLED else 'Disabled'}")
    logger.info(f"  Chunk size: {settings.CHUNK_SIZE} chars, overlap: {settings.CHUNK_OVERLAP}")
    logger.info(f"  Data dir: {settings.DATA_DIR}")
    logger.info("=" * 60)

    if not settings.LLM_API_KEY:
        logger.warning(
            "  ⚠ LLM_API_KEY not set. Running in fallback mode.\n"
            "  Set LLM_API_KEY in .env to enable AI-powered answers.\n"
            "  Supports any OpenAI-compatible API (OpenAI, Azure, Ollama, etc.)"
        )
