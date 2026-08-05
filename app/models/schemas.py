"""
Pydantic models for API request/response validation.
"""
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime


# === Request Models ===

class ChatRequest(BaseModel):
    question: str = Field(..., description="User's question")
    document_id: Optional[str] = Field(None, description="Specific document to query (None = search all)")
    top_k: Optional[int] = Field(None, description="Number of chunks to retrieve")


class SearchRequest(BaseModel):
    query: str = Field(..., description="Search query")
    document_id: Optional[str] = Field(None, description="Restrict to specific document")
    top_k: int = Field(5, description="Number of results")


class KeywordSearchRequest(BaseModel):
    query: str = Field(..., description="Exact keyword/phrase to locate")
    document_id: Optional[str] = Field(None, description="Restrict to specific document")
    case_sensitive: bool = Field(False, description="Case-sensitive matching")
    whole_word: bool = Field(False, description="Match whole words only (ASCII)")
    limit: int = Field(200, description="Max number of hits to return")


class SummaryRequest(BaseModel):
    document_id: str = Field(..., description="Document ID to summarize")
    max_length: int = Field(500, description="Max summary length in words")


class ExtractRequest(BaseModel):
    document_id: str = Field(..., description="Document ID")
    fields: List[str] = Field(..., description="Fields to extract, e.g. ['parties', 'date', 'amount']")


# === Response Models ===

class CitationSource(BaseModel):
    document_id: str
    document_name: str
    page: Optional[int] = None
    chunk_index: int
    text: str
    score: float
    section: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    citations: List[CitationSource] = []
    has_llm: bool = Field(..., description="Whether LLM was used for generation")
    document_id: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class SearchResponse(BaseModel):
    results: List[CitationSource]
    total: int


class KeywordHit(BaseModel):
    document_id: str
    document_name: str
    page: Optional[int] = None
    chunk_index: int
    occurrence: int = Field(..., description="Nth occurrence within the document")
    snippet: str = Field(..., description="Context window with the match wrapped in markers")
    char_start: int
    char_end: int


class KeywordSearchResponse(BaseModel):
    query: str
    total_matches: int
    documents_searched: int
    hits: List[KeywordHit]


class SummaryResponse(BaseModel):
    document_id: str
    document_name: str
    summary: str
    key_points: List[str] = []
    has_llm: bool
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class ExtractResponse(BaseModel):
    document_id: str
    document_name: str
    extracted_fields: Dict[str, str]
    has_llm: bool
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class DocumentInfo(BaseModel):
    id: str
    filename: str
    file_type: str
    file_size: int
    page_count: Optional[int] = None
    chunk_count: int = 0
    status: str  # "processing", "ready", "failed"
    uploaded_at: str
    processed_at: Optional[str] = None
    error: Optional[str] = None


class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo]
    total: int


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    status: str
    message: str


class DeleteResponse(BaseModel):
    success: bool
    message: str


class HealthResponse(BaseModel):
    status: str
    version: str
    llm_configured: bool
    embedding_model: str
    embedding_mode: str
    document_count: int
