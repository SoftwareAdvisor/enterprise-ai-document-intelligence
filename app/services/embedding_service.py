"""
Embedding Service - Manages text embeddings for documents and queries.
Primary: sentence-transformers (requires local cache or internet to download model)
Fallback: HashingVectorizer + L2 normalize (works fully offline, no downloads)

Critical fix: without local model cache and with restricted network, loading
sentence-transformers can hang for minutes. We detect this case at startup and
fall back immediately to the offline embedder so the API stays responsive.
"""
import logging
import os
import threading
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from app.config import settings

logger = logging.getLogger(__name__)


def _sentence_transformers_cache_dir(model_name: str) -> Optional[Path]:
    """Return the directory sentence-transformers would use for `model_name`."""
    # sentence_transformers uses ~/.cache/torch/sentence_transformers/<model_name>
    base = Path.home() / ".cache" / "torch" / "sentence_transformers"
    if not base.exists():
        return None
    # Model name may contain slashes (e.g. 'BAAI/bge-large-en-v1.5')
    candidate = base / model_name.replace("/", "_")
    return candidate if candidate.exists() else None


class EmbeddingService:
    """Dual-mode embedding service with offline fallback and eager startup."""

    _instance = None
    _model = None
    _fallback = None
    _normalize = None
    _dimension = 384
    _mode = "uninitialized"  # neural | fallback
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def _try_load_neural(self, timeout: float = 15.0) -> bool:
        """
        Try to load sentence-transformers model. Returns True on success.
        Uses a thread with timeout so a blocked network download cannot hang
        the whole process.
        """
        model_name = settings.EMBEDDING_MODEL
        cache_dir = _sentence_transformers_cache_dir(model_name)

        if cache_dir is None:
            logger.warning(
                f"Neural embedding model '{model_name}' is NOT cached locally "
                f"(~/.cache/torch/sentence_transformers). Skipping network load; "
                f"using offline fallback embedder."
            )
            return False

        logger.info(f"Local neural embedding cache found: {cache_dir}")
        logger.info(f"Loading neural embedding model: {model_name} (timeout={timeout}s)")

        result = {"model": None, "dim": None, "error": None}

        def _load():
            try:
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer(model_name)
                result["model"] = model
                result["dim"] = model.get_sentence_embedding_dimension()
            except Exception as e:
                result["error"] = e

        t = threading.Thread(target=_load, daemon=True)
        t.start()
        t.join(timeout=timeout)

        if t.is_alive():
            logger.warning(
                f"Neural embedding model loading timed out after {timeout}s. "
                f"Using offline fallback embedder."
            )
            return False

        if result["error"]:
            logger.warning(
                f"Neural embedding model unavailable ({result['error']}). "
                f"Using offline fallback embedder."
            )
            return False

        self._model = result["model"]
        self._dimension = result["dim"]
        self._mode = "neural"
        logger.info(f"Neural model loaded. Dimension={self._dimension}")
        return True

    def _init_fallback(self):
        """Initialize the offline fallback embedder using HashingVectorizer."""
        if self._fallback is not None:
            return

        from sklearn.feature_extraction.text import HashingVectorizer
        from sklearn.preprocessing import normalize

        self._fallback = HashingVectorizer(
            n_features=self._dimension,
            ngram_range=(1, 2),       # Unigrams + bigrams
            alternate_sign=True,        # LSH-style hashing
            norm=None,
        )
        self._normalize = normalize
        self._mode = "fallback"
        logger.info(f"Offline fallback embedder initialized. Dimension={self._dimension}")

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts into vectors."""
        if self._model is not None:
            try:
                embeddings = self._model.encode(texts, show_progress_bar=False)
                return embeddings.tolist()
            except Exception as e:
                logger.warning(f"Neural embed failed ({e}), falling back to offline embedder.")

        # Fallback mode
        self._init_fallback()
        vectors = self._fallback.transform(texts)
        vectors = self._normalize(vectors, norm="l2")
        return vectors.toarray().tolist()

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query string."""
        if self._model is not None:
            try:
                embedding = self._model.encode([query], show_progress_bar=False)
                return embedding[0].tolist()
            except Exception as e:
                logger.warning(f"Neural embed failed ({e}), falling back to offline embedder.")

        # Fallback mode
        self._init_fallback()
        vector = self._fallback.transform([query])
        vector = self._normalize(vector, norm="l2")
        return vector.toarray()[0].tolist()

    def get_dimension(self) -> int:
        """Get the embedding dimension."""
        return self._dimension

    def is_neural(self) -> bool:
        """Check if using neural embeddings."""
        return self._model is not None

    def get_mode(self) -> str:
        """Return current embedding mode: 'neural' or 'fallback'."""
        return self._mode

    def ensure_loaded(self):
        """
        Ensure the embedding model is loaded. Call at startup.
        Tries neural model with timeout; falls back to offline embedder.
        """
        with self._lock:
            if self._model is not None or self._fallback is not None:
                return
            if not self._try_load_neural(timeout=15.0):
                self._init_fallback()

    def is_ready(self) -> bool:
        """Check if any embedding mode is loaded."""
        return self._model is not None or self._fallback is not None
