"""
Vector Store - Numpy-based vector storage and similarity search.
No external database dependencies (no C compilation required).
Uses cosine similarity for semantic search.
Persists data to disk as numpy arrays + JSON metadata.
"""
import json
import logging
import threading
from typing import List, Dict, Optional, Any
from pathlib import Path

import numpy as np

from app.config import settings

logger = logging.getLogger(__name__)

# Vector data files
VECTORS_FILE = settings.CHROMA_DIR / "vectors.npy"
CHUNKS_FILE = settings.CHROMA_DIR / "chunks.json"


class VectorStore:
    """Numpy-backed vector store with cosine similarity search."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._init_store()
        return cls._instance

    def _init_store(self):
        """Initialize the vector store, loading from disk if available."""
        self._vectors: np.ndarray = np.array([])
        self._chunks: List[Dict] = []
        self._load()

    def _load(self):
        """Load vectors and chunks from disk."""
        if VECTORS_FILE.exists() and CHUNKS_FILE.exists():
            try:
                self._vectors = np.load(str(VECTORS_FILE))
                with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
                    self._chunks = json.load(f)
                logger.info(f"Loaded {len(self._chunks)} chunks from disk")
            except Exception as e:
                logger.error(f"Failed to load vector store: {e}")
                self._vectors = np.array([])
                self._chunks = []
        else:
            logger.info("Vector store initialized (empty)")

    def _save(self):
        """Save vectors and chunks to disk."""
        settings.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        try:
            if len(self._vectors) > 0:
                np.save(str(VECTORS_FILE), self._vectors)
            else:
                # Remove file if empty
                if VECTORS_FILE.exists():
                    VECTORS_FILE.unlink()
            with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
                json.dump(self._chunks, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to save vector store: {e}")

    def add_chunks(self, doc_id: str, doc_name: str, chunks: List[Dict],
                   embeddings: List[List[float]]) -> int:
        """
        Add document chunks to the vector store.
        Returns number of chunks added.
        """
        with self._lock:
            if not chunks:
                return 0

            new_vectors = np.array(embeddings, dtype=np.float32)

            for i, (chunk, _) in enumerate(zip(chunks, embeddings)):
                self._chunks.append({
                    "id": f"{doc_id}_{i}",
                    "text": chunk["text"],
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "page": chunk.get("page") if chunk.get("page") is not None else -1,
                    "chunk_index": chunk.get("chunk_index", i),
                    "section": chunk.get("section") or "",
                    "char_start": chunk.get("char_start", 0),
                    "char_end": chunk.get("char_end", 0),
                })

            if len(self._vectors) == 0:
                self._vectors = new_vectors
            else:
                self._vectors = np.vstack([self._vectors, new_vectors])

            self._save()
            logger.info(f"Added {len(chunks)} chunks for doc '{doc_name}' (id={doc_id})")
            return len(chunks)

    def search(self, query_embedding: List[float], top_k: int = 5,
               doc_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Search for similar chunks using cosine similarity.
        Returns list of dicts with: text, doc_id, doc_name, page, chunk_index,
        section, score.
        """
        with self._lock:
            if len(self._vectors) == 0 or len(self._chunks) == 0:
                return []

            query_vec = np.array(query_embedding, dtype=np.float32)

            # Normalize vectors for cosine similarity
            norms = np.linalg.norm(self._vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1  # Avoid division by zero
            normalized_vectors = self._vectors / norms

            query_norm = np.linalg.norm(query_vec)
            if query_norm == 0:
                return []
            query_normalized = query_vec / query_norm

            # Compute cosine similarity
            similarities = np.dot(normalized_vectors, query_normalized)

            # Filter by doc_id if specified
            if doc_id:
                mask = np.array([c["doc_id"] == doc_id for c in self._chunks])
                if not mask.any():
                    return []
                # Set non-matching scores to -1
                similarities = np.where(mask, similarities, -1.0)

            # Get top-k indices
            top_k = min(top_k, len(similarities))
            top_indices = np.argsort(similarities)[::-1][:top_k]

            results = []
            for idx in top_indices:
                score = float(similarities[idx])
                if score < settings.RETRIEVAL_SCORE_THRESHOLD:
                    continue

                chunk = self._chunks[idx]
                results.append({
                    "id": chunk["id"],
                    "text": chunk["text"],
                    "doc_id": chunk["doc_id"],
                    "doc_name": chunk["doc_name"],
                    "page": chunk["page"] if chunk["page"] != -1 else None,
                    "chunk_index": chunk.get("chunk_index", 0),
                    "section": chunk.get("section") or None,
                    "score": score,
                })

            return results

    def delete_document(self, doc_id: str) -> int:
        """Delete all chunks for a document. Returns count deleted."""
        with self._lock:
            mask = np.array([c["doc_id"] == doc_id for c in self._chunks])
            count = int(mask.sum())

            if count == 0:
                return 0

            # Filter chunks and vectors
            keep_indices = np.where(~mask)[0]
            self._chunks = [self._chunks[i] for i in keep_indices]
            if len(self._vectors) > 0:
                self._vectors = self._vectors[keep_indices]

            self._save()
            logger.info(f"Deleted {count} chunks for doc_id={doc_id}")
            return count

    def get_document_chunk_count(self, doc_id: str) -> int:
        """Get the number of chunks for a document."""
        return sum(1 for c in self._chunks if c["doc_id"] == doc_id)

    def get_total_chunks(self) -> int:
        """Get total number of chunks in the store."""
        return len(self._chunks)

    def get_document_chunks(self, doc_id: str) -> List[Dict]:
        """Get all chunks for a document, sorted by chunk_index."""
        chunks = [c for c in self._chunks if c["doc_id"] == doc_id]
        chunks.sort(key=lambda x: x.get("chunk_index", 0))
        return chunks

    def get_all_chunks(self) -> List[Dict]:
        """Get all stored chunks (used by the lexical/BM25 index)."""
        return list(self._chunks)
