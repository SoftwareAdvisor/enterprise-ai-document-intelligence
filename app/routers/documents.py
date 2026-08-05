"""
Document Management Routes - Upload, list, delete documents.
Also handles URL ingestion and document summaries.
"""
import os
import logging
from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse

from app.config import settings
from app.services.rag_service import RAGService
from app.services.document_service import DocumentService
from app.models.schemas import (
    UploadResponse, DocumentListResponse, DocumentInfo,
    DeleteResponse, SummaryResponse, HealthResponse
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/documents", tags=["documents"])

# Shared service instances
_rag = RAGService()
_doc_service = DocumentService()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    docs = _rag.list_documents()
    return HealthResponse(
        status="ok",
        version=settings.APP_VERSION,
        llm_configured=_rag.llm.is_available(),
        embedding_model=settings.EMBEDDING_MODEL,
        embedding_mode="neural" if _rag.embedder.is_neural() else "offline-fallback",
        document_count=len(docs),
    )


@router.post("/upload", response_model=UploadResponse)
async def upload_document(background_tasks: BackgroundTasks,
                          file: UploadFile = File(...)):
    """
    Upload a document file.
    Supported: PDF, Word (.docx), Excel (.xlsx), Markdown, HTML, TXT, CSV
    """
    # Validate file type
    filename = file.filename or "unknown"
    ext = os.path.splitext(filename)[1].lower()

    if ext not in DocumentService.SUPPORTED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. "
                   f"Supported: {', '.join(DocumentService.SUPPORTED_TYPES.keys())}"
        )

    # Read file content
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    # Save to disk
    file_path = _doc_service.save_upload(content, filename)

    # Process document (synchronously for small files, background for large)
    result = _doc_service.process_document(file_path, filename)

    if result["status"] == "failed":
        return UploadResponse(
            document_id=result["id"],
            filename=filename,
            status="failed",
            message=f"Processing failed: {result.get('error', 'Unknown error')}"
        )

    # Index in vector store
    success = _rag.index_document(result)

    status_msg = "ready" if success else "indexed_with_errors"
    message = f"Document processed: {result['page_count']} pages, {result['chunk_count']} chunks"
    if not _rag.llm.is_available():
        message += " (Note: Configure LLM_API_KEY for AI-powered answers)"

    return UploadResponse(
        document_id=result["id"],
        filename=filename,
        status=status_msg,
        message=message
    )


@router.post("/upload-url", response_model=UploadResponse)
async def upload_from_url(request: dict):
    """
    Ingest a web page by URL.
    Body: {"url": "https://example.com/article"}
    """
    url = request.get("url")
    if not url:
        raise HTTPException(status_code=400, detail="URL is required")

    result = _doc_service.extract_from_url(url)

    if result["status"] == "failed":
        return UploadResponse(
            document_id=result["id"],
            filename=url,
            status="failed",
            message=f"Failed to fetch URL: {result.get('error', 'Unknown error')}"
        )

    success = _rag.index_document(result)

    return UploadResponse(
        document_id=result["id"],
        filename=result["filename"],
        status="ready" if success else "indexed_with_errors",
        message=f"Web page processed: {result['chunk_count']} chunks"
    )


@router.get("", response_model=DocumentListResponse)
async def list_documents():
    """List all uploaded documents."""
    docs = _rag.list_documents()
    return DocumentListResponse(documents=docs, total=len(docs))


@router.get("/{doc_id}", response_model=DocumentInfo)
async def get_document(doc_id: str):
    """Get details about a specific document."""
    doc = _rag.get_document_info(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc


@router.delete("/{doc_id}", response_model=DeleteResponse)
async def delete_document(doc_id: str):
    """Delete a document and all its indexed chunks."""
    doc = _rag.get_document_info(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    _rag.delete_document(doc_id)
    return DeleteResponse(success=True, message=f"Deleted document '{doc.filename}'")


@router.get("/{doc_id}/summary", response_model=SummaryResponse)
async def get_summary(doc_id: str):
    """Generate an AI summary of a document."""
    doc = _rag.get_document_info(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    return _rag.summarize_document(doc_id)
