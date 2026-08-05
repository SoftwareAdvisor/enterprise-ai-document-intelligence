"""
Retrieval Service - Hybrid retrieval combining lexical (BM25) and semantic
(embedding) search, plus an exact keyword locator.

Why this exists:
  The semantic-only search (especially the offline HashingVectorizer fallback)
  is poor at short keyword queries such as "find every occurrence of X". BM25
  lexical retrieval is exact and reliable offline. We fuse both with
  Reciprocal Rank Fusion (RRF) so natural-language questions AND keyword
  queries both work well.

  `keyword_search` additionally provides PRECISE location: every literal
  occurrence of a term across the corpus, with page number, chunk, and a
  highlighted snippet.
"""
import math
import re
import logging
from typing import List, Dict, Optional, Tuple

from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)

# Tokenizer: ASCII words/numbers + CJK characters, plus CJK bigrams so that
# Chinese keyword queries still retrieve by overlapping characters.
_ASCII_RE = re.compile(r"[A-Za-z0-9]+")
_CJK_RE = re.compile(r"[一-鿿]")


def tokenize(text: str) -> List[str]:
    """Tokenize mixed English/Chinese text for BM25 indexing."""
    text = (text or "").lower()
    tokens: List[str] = []
    for m in _ASCII_RE.finditer(text):
        tok = m.group(0)
        # keep words >=2 chars and any number
        if len(tok) >= 2 or tok.isdigit():
            tokens.append(tok)
    # CJK: single chars + adjacent bigrams (improves Chinese recall)
    cjk = [m.group(0) for m in _CJK_RE.finditer(text)]
    if cjk:
        tokens.extend(cjk)
        for i in range(len(cjk) - 1):
            tokens.append(cjk[i] + cjk[i + 1])
    return tokens


class BM25Index:
    """Lightweight, dependency-free BM25 index over document chunks."""

    def __init__(self, chunks: List[Dict], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_freqs: List[Dict[str, int]] = []
        self.doc_len: List[int] = []
        self.df: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.avgdl = 0.0
        self._build()

    def _build(self):
        n = len(self.chunks)
        for c in self.chunks:
            toks = tokenize(c.get("text", ""))
            freq: Dict[str, int] = {}
            for t in toks:
                freq[t] = freq.get(t, 0) + 1
            self.doc_freqs.append(freq)
            self.doc_len.append(len(toks))
            for t in freq:
                self.df[t] = self.df.get(t, 0) + 1
        self.avgdl = (sum(self.doc_len) / n) if n else 0.0
        for t, df in self.df.items():
            # BM25 idf (smooth)
            self.idf[t] = math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 10,
               doc_id: Optional[str] = None) -> List[Dict]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        results = []
        for i, freq in enumerate(self.doc_freqs):
            c = self.chunks[i]
            if doc_id and c.get("doc_id") != doc_id:
                continue
            dl = self.doc_len[i]
            score = 0.0
            for t in q_tokens:
                tf = freq.get(t, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(t, 0.0)
                score += idf * (tf * (self.k1 + 1)) / (
                    tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                )
            if score > 0:
                results.append((i, score))
        if not results:
            return []
        results.sort(key=lambda x: -x[1])
        max_score = results[0][1]
        out = []
        for i, s in results[:top_k]:
            c = self.chunks[i]
            out.append({
                "id": c.get("id"),
                "text": c.get("text", ""),
                "doc_id": c.get("doc_id"),
                "doc_name": c.get("doc_name"),
                "page": c.get("page") if c.get("page") not in (None, -1) else None,
                "chunk_index": c.get("chunk_index", 0),
                "section": c.get("section") or None,
                "score": (s / max_score) if max_score else 0.0,  # normalized 0..1
                "raw_score": s,
            })
        return out


def _make_snippet(text: str, match_start: int, match_len: int,
                  window: int = 90) -> str:
    """Return a window of text around a match, with the match wrapped in [[ ]]."""
    begin = max(0, match_start - window)
    end = min(len(text), match_start + match_len + window)
    snippet = text[begin:end]
    # Offset of the match within the snippet
    rel_start = match_start - begin
    rel_end = rel_start + match_len
    # Wrap match with sentinel markers for frontend highlighting
    marked = snippet[:rel_start] + "\u0001" + snippet[rel_start:rel_end] + "\u0002" + snippet[rel_end:]
    # Trim leading/trailing whitespace and add ellipses
    if begin > 0:
        marked = "\u2026" + marked.lstrip()
    if end < len(text):
        marked = marked.rstrip() + "\u2026"
    return marked


class RetrievalService:
    """Hybrid retrieval (BM25 + embeddings) + exact keyword locator."""

    def __init__(self):
        self.embedder = EmbeddingService()
        self.vector_store = VectorStore()
        self._bm25: Optional[BM25Index] = None
        self._bm25_sig: Optional[Tuple[int, str]] = None

    # === BM25 lifecycle ===

    def _ensure_bm25(self) -> Optional[BM25Index]:
        chunks = self.vector_store.get_all_chunks()
        sig = (len(chunks), ",".join(sorted({c["doc_id"] for c in chunks})))
        if self._bm25 is None or self._bm25_sig != sig:
            if not chunks:
                self._bm25 = None
                self._bm25_sig = sig
                return None
            self._bm25 = BM25Index(chunks)
            self._bm25_sig = sig
            logger.info(f"BM25 index rebuilt with {len(chunks)} chunks")
        return self._bm25

    # === Hybrid search ===

    def hybrid_search(self, query: str, top_k: int = 5,
                      doc_id: Optional[str] = None) -> List[Dict]:
        """
        Fuse semantic embedding search and BM25 lexical search via RRF.
        Returns a ranked list of chunk dicts with a combined display score.
        """
        # Semantic
        semantic: List[Dict] = []
        try:
            q_emb = self.embedder.embed_query(query)
            semantic = self.vector_store.search(
                query_embedding=q_emb, top_k=max(top_k * 2, 10), doc_id=doc_id
            )
        except Exception as e:
            logger.warning(f"Semantic search failed, using lexical only: {e}")

        # Lexical
        bm25 = self._ensure_bm25()
        lexical: List[Dict] = []
        if bm25 is not None:
            lexical = bm25.search(query, top_k=max(top_k * 2, 10), doc_id=doc_id)

        if not semantic and not lexical:
            return []

        # If only one modality available, return it directly
        if not semantic:
            return lexical[:top_k]
        if not lexical:
            return semantic[:top_k]

        # RRF fusion
        K = 60
        rrf: Dict[str, float] = {}
        order: Dict[str, Dict] = {}
        for rank, item in enumerate(semantic):
            cid = item["id"]
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (K + rank + 1)
            if cid not in order:
                order[cid] = dict(item)
        for rank, item in enumerate(lexical):
            cid = item["id"]
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (K + rank + 1)
            if cid not in order:
                order[cid] = dict(item)

        # Combined display score = max of the two modalities' normalized scores
        sem_map = {i["id"]: i.get("score", 0.0) for i in semantic}
        lex_map = {i["id"]: i.get("score", 0.0) for i in lexical}
        merged = []
        for cid, score in rrf.items():
            item = order[cid]
            item["score"] = max(sem_map.get(cid, 0.0), lex_map.get(cid, 0.0))
            item["rrf_score"] = score
            merged.append(item)

        merged.sort(key=lambda x: -x["rrf_score"])
        return merged[:top_k]

    # === Exact keyword locator ===

    def keyword_search(self, query: str, doc_id: Optional[str] = None,
                       case_sensitive: bool = False, whole_word: bool = False,
                       limit: int = 200) -> Dict:
        """
        Find EVERY literal occurrence of `query` across the corpus.
        Returns precise locations: document, page, chunk, snippet with highlight.
        """
        q = query if case_sensitive else query.lower()
        if not q.strip():
            return {"query": query, "total_matches": 0,
                    "documents_searched": 0, "hits": []}

        chunks = self.vector_store.get_all_chunks()
        if doc_id:
            chunks = [c for c in chunks if c.get("doc_id") == doc_id]

        hits: List[Dict] = []
        total = 0
        doc_counter: Dict[str, int] = {}

        for c in chunks:
            raw = c.get("text", "")
            hay = raw if case_sensitive else raw.lower()
            start = 0
            while True:
                idx = hay.find(q, start)
                if idx == -1:
                    break
                # Whole-word boundary check for ASCII queries
                if whole_word and q.isascii() and re.fullmatch(r"[A-Za-z0-9]+", q):
                    before = hay[idx - 1] if idx > 0 else " "
                    after = hay[idx + len(q)] if idx + len(q) < len(hay) else " "
                    if before.isalnum() or after.isalnum():
                        start = idx + 1
                        continue
                total += 1
                doc_counter[c.get("doc_id")] = doc_counter.get(c.get("doc_id"), 0) + 1
                snippet = _make_snippet(raw, idx, len(q))
                hits.append({
                    "document_id": c.get("doc_id"),
                    "document_name": c.get("doc_name"),
                    "page": c.get("page") if c.get("page") not in (None, -1) else None,
                    "chunk_index": c.get("chunk_index", 0),
                    "occurrence": doc_counter[c.get("doc_id")],
                    "snippet": snippet,
                    "char_start": idx,
                    "char_end": idx + len(q),
                })
                start = idx + len(q)
                if len(hits) >= limit:
                    break
            if len(hits) >= limit:
                break

        # Sort by document name, then page, then position
        hits.sort(key=lambda h: (
            h["document_name"] or "",
            h["page"] or 0,
            h["chunk_index"],
            h["char_start"],
        ))

        return {
            "query": query,
            "total_matches": total,
            "documents_searched": len(doc_counter),
            "hits": hits,
        }
