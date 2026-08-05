"""
Chat & Search Routes - Q&A, semantic search, and information extraction.
"""
import logging
from fastapi import APIRouter, HTTPException

from app.services.rag_service import RAGService
from app.models.schemas import (
    ChatRequest, ChatResponse,
    SearchRequest, SearchResponse,
    KeywordSearchRequest, KeywordSearchResponse,
    SummaryRequest, SummaryResponse,
    ExtractRequest, ExtractResponse
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/chat", tags=["chat"])

_rag = RAGService()


@router.post("/ask", response_model=ChatResponse)
async def ask_question(request: ChatRequest):
    """
    Ask a question about uploaded documents.
    AI retrieves relevant passages and generates an answer with citations.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    # Check if any documents exist
    docs = _rag.list_documents()
    if not docs:
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded. Please upload a document first."
        )

    response = _rag.answer_question(
        question=request.question,
        doc_id=request.document_id,
        top_k=request.top_k,
    )
    return response


@router.post("/search", response_model=SearchResponse)
async def search_documents(request: SearchRequest):
    """
    Semantic search across documents.
    Returns relevant passages with relevance scores.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Search query cannot be empty")

    docs = _rag.list_documents()
    if not docs:
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded."
        )

    response = _rag.search_documents(
        query=request.query,
        doc_id=request.document_id,
        top_k=request.top_k,
    )
    return response


@router.post("/keyword", response_model=KeywordSearchResponse)
async def keyword_search(request: KeywordSearchRequest):
    """
    Exact keyword locator. Finds EVERY literal occurrence of a term across the
    corpus and returns precise locations (page, chunk) with highlighted snippets.
    Use this to "find all occurrences of X" or to pinpoint where a term appears.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    docs = _rag.list_documents()
    if not docs:
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded."
        )

    return _rag.keyword_search(
        query=request.query,
        doc_id=request.document_id,
        case_sensitive=request.case_sensitive,
        whole_word=request.whole_word,
    )


@router.post("/extract", response_model=ExtractResponse)
async def extract_info(request: ExtractRequest):
    """
    Extract specific fields from a document.
    Example: {"document_id": "xxx", "fields": ["parties", "date", "amount"]}
    """
    doc = _rag.get_document_info(request.document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    return _rag.extract_info(
        doc_id=request.document_id,
        fields=request.fields,
    )
