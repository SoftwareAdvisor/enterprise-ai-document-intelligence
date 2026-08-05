"""
RAG Service - Core Retrieval-Augmented Generation pipeline.
Coordinates: query embedding -> vector retrieval -> LLM generation.
Also manages document metadata persistence.
"""
import json
import logging
from typing import List, Dict, Optional

from app.config import settings
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.llm_service import LLMService
from app.services.retrieval_service import RetrievalService
from app.models.schemas import (
    ChatResponse, CitationSource, SearchResponse, SummaryResponse,
    ExtractResponse, DocumentInfo
)

logger = logging.getLogger(__name__)


class RAGService:
    """Main RAG pipeline service."""

    def __init__(self):
        self.embedder = EmbeddingService()
        self.vector_store = VectorStore()
        self.llm = LLMService()
        self.retrieval = RetrievalService()

    # === Document Ingestion ===

    def index_document(self, doc_info: Dict) -> bool:
        """
        Index a processed document: generate embeddings and store in vector DB.
        Returns True on success.
        """
        doc_id = doc_info["id"]
        chunks = doc_info.get("chunks", [])

        if not chunks:
            logger.warning(f"No chunks to index for doc {doc_id}")
            return False

        try:
            # Generate embeddings for all chunks
            texts = [c["text"] for c in chunks]
            logger.info(f"Embedding {len(texts)} chunks for doc '{doc_info['filename']}'")
            embeddings = self.embedder.embed_texts(texts)

            # Store in vector DB
            count = self.vector_store.add_chunks(
                doc_id=doc_id,
                doc_name=doc_info["filename"],
                chunks=chunks,
                embeddings=embeddings,
            )

            # Update metadata
            self._save_metadata(doc_info)
            logger.info(f"Indexed {count} chunks for doc '{doc_info['filename']}'")
            return True

        except Exception as e:
            logger.error(f"Failed to index doc {doc_id}: {e}", exc_info=True)
            return False

    # === Q&A ===

    def answer_question(self, question: str,
                        doc_id: Optional[str] = None,
                        top_k: int = None) -> ChatResponse:
        """
        Answer a question using RAG pipeline.
        """
        top_k = top_k or settings.RETRIEVAL_TOP_K

        # 1. Retrieve relevant chunks (hybrid: BM25 lexical + semantic embedding)
        retrieved = self.retrieval.hybrid_search(
            query=question, top_k=top_k, doc_id=doc_id
        )

        if not retrieved:
            return ChatResponse(
                answer="No relevant documents found. Please upload a document first.",
                citations=[],
                has_llm=self.llm.is_available(),
                document_id=doc_id,
            )

        # 3. Generate answer using LLM (or fallback)
        result = self.llm.generate_answer(question, retrieved)

        # 4. Build citations
        citations = [
            CitationSource(
                document_id=c["doc_id"],
                document_name=c["doc_name"],
                page=c.get("page"),
                chunk_index=c.get("chunk_index", 0),
                text=c["text"][:500],  # Truncate for display
                score=c["score"],
                section=c.get("section"),
            )
            for c in retrieved
        ]

        return ChatResponse(
            answer=result["answer"],
            citations=citations,
            has_llm=result["has_llm"],
            document_id=doc_id,
        )

    # === Search ===

    def search_documents(self, query: str, doc_id: Optional[str] = None,
                         top_k: int = 5) -> SearchResponse:
        """Search across documents for relevant passages (hybrid retrieval)."""
        results = self.retrieval.hybrid_search(
            query=query, top_k=top_k, doc_id=doc_id
        )

        citations = [
            CitationSource(
                document_id=c["doc_id"],
                document_name=c["doc_name"],
                page=c.get("page"),
                chunk_index=c.get("chunk_index", 0),
                text=c["text"][:500],
                score=c["score"],
                section=c.get("section"),
            )
            for c in results
        ]

        return SearchResponse(results=citations, total=len(citations))

    # === Exact Keyword Locator ===

    def keyword_search(self, query: str, doc_id: Optional[str] = None,
                       case_sensitive: bool = False,
                       whole_word: bool = False) -> Dict:
        """
        Find every literal occurrence of a keyword across the corpus,
        with precise location (page, chunk) and highlighted snippets.
        """
        return self.retrieval.keyword_search(
            query=query,
            doc_id=doc_id,
            case_sensitive=case_sensitive,
            whole_word=whole_word,
        )

    # === Summarization ===

    def summarize_document(self, doc_id: str) -> SummaryResponse:
        """Generate a summary of a document."""
        meta = self._get_metadata(doc_id)
        if not meta:
            return SummaryResponse(
                document_id=doc_id,
                document_name="Unknown",
                summary="Document not found.",
                has_llm=False,
            )

        # Get all chunks for the document
        chunks = self._get_document_chunks(doc_id)
        if not chunks:
            return SummaryResponse(
                document_id=doc_id,
                document_name=meta.get("filename", "Unknown"),
                summary="No content available.",
                has_llm=False,
            )

        result = self.llm.generate_summary(meta["filename"], chunks)

        return SummaryResponse(
            document_id=doc_id,
            document_name=meta["filename"],
            summary=result["summary"],
            key_points=result["key_points"],
            has_llm=result["has_llm"],
        )

    # === Information Extraction ===

    def extract_info(self, doc_id: str, fields: List[str]) -> ExtractResponse:
        """Extract specific fields from a document."""
        meta = self._get_metadata(doc_id)
        if not meta:
            return ExtractResponse(
                document_id=doc_id,
                document_name="Unknown",
                extracted_fields={},
                has_llm=False,
            )

        chunks = self._get_document_chunks(doc_id)
        if not chunks:
            return ExtractResponse(
                document_id=doc_id,
                document_name=meta.get("filename", "Unknown"),
                extracted_fields={},
                has_llm=False,
            )

        result = self.llm.extract_fields(meta["filename"], chunks, fields)

        return ExtractResponse(
            document_id=doc_id,
            document_name=meta["filename"],
            extracted_fields=result["extracted_fields"],
            has_llm=result["has_llm"],
        )

    # === Document Management ===

    def list_documents(self) -> List[DocumentInfo]:
        """List all indexed documents."""
        metas = self._load_all_metadata()
        docs = []
        for meta in metas:
            chunk_count = self.vector_store.get_document_chunk_count(meta["id"])
            docs.append(DocumentInfo(
                id=meta["id"],
                filename=meta.get("filename", "Unknown"),
                file_type=meta.get("file_type", ""),
                file_size=meta.get("file_size", 0),
                page_count=meta.get("page_count"),
                chunk_count=chunk_count,
                status=meta.get("status", "unknown"),
                uploaded_at=meta.get("uploaded_at", ""),
                processed_at=meta.get("processed_at"),
                error=meta.get("error"),
            ))
        return docs

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document and its chunks."""
        # Delete from vector store
        self.vector_store.delete_document(doc_id)

        # Delete from metadata
        metas = self._load_all_metadata()
        metas = [m for m in metas if m["id"] != doc_id]
        self._save_all_metadata(metas)

        logger.info(f"Deleted document {doc_id}")
        return True

    def get_document_info(self, doc_id: str) -> Optional[DocumentInfo]:
        """Get info about a single document."""
        meta = self._get_metadata(doc_id)
        if not meta:
            return None
        chunk_count = self.vector_store.get_document_chunk_count(doc_id)
        return DocumentInfo(
            id=meta["id"],
            filename=meta.get("filename", "Unknown"),
            file_type=meta.get("file_type", ""),
            file_size=meta.get("file_size", 0),
            page_count=meta.get("page_count"),
            chunk_count=chunk_count,
            status=meta.get("status", "unknown"),
            uploaded_at=meta.get("uploaded_at", ""),
            processed_at=meta.get("processed_at"),
            error=meta.get("error"),
        )

    def _get_document_chunks(self, doc_id: str) -> List[Dict]:
        """Get all chunks for a document from the vector store."""
        try:
            return self.vector_store.get_document_chunks(doc_id)
        except Exception as e:
            logger.error(f"Failed to get chunks for doc {doc_id}: {e}")
            return []

    # === Metadata Persistence ===

    def _load_all_metadata(self) -> List[Dict]:
        """Load all document metadata from JSON file."""
        if not settings.METADATA_FILE.exists():
            return []
        try:
            with open(settings.METADATA_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []

    def _save_all_metadata(self, metas: List[Dict]):
        """Save all document metadata to JSON file."""
        settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(settings.METADATA_FILE, "w", encoding="utf-8") as f:
            json.dump(metas, f, ensure_ascii=False, indent=2)

    def _save_metadata(self, doc_info: Dict):
        """Save or update a single document's metadata."""
        from datetime import datetime
        metas = self._load_all_metadata()

        # Add timestamps
        doc_info["uploaded_at"] = doc_info.get("uploaded_at", datetime.now().isoformat())
        doc_info["processed_at"] = datetime.now().isoformat()

        # Remove chunks from metadata (they're in vector store)
        meta_clean = {k: v for k, v in doc_info.items() if k != "chunks"}

        # Update or append
        found = False
        for i, m in enumerate(metas):
            if m["id"] == meta_clean["id"]:
                metas[i] = meta_clean
                found = True
                break
        if not found:
            metas.append(meta_clean)

        self._save_all_metadata(metas)

    def _get_metadata(self, doc_id: str) -> Optional[Dict]:
        """Get metadata for a single document."""
        metas = self._load_all_metadata()
        for m in metas:
            if m["id"] == doc_id:
                return m
        return None
