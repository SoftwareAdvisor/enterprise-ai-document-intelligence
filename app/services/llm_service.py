"""
LLM Service - Handles LLM interactions for Q&A, summarization, and extraction.
Supports any OpenAI-compatible API. Includes fallback modes when no API key.
"""
import logging
import re
from typing import List, Dict, Optional

from app.config import settings

logger = logging.getLogger(__name__)


class LLMService:
    """LLM service for generating answers, summaries, and extractions."""

    def __init__(self):
        self.api_key = settings.LLM_API_KEY
        self.base_url = settings.LLM_BASE_URL
        self.model = settings.LLM_MODEL
        self.temperature = settings.LLM_TEMPERATURE
        self.max_tokens = settings.LLM_MAX_TOKENS
        self._client = None

    def _get_client(self):
        """Lazily initialize OpenAI client."""
        if self._client is not None:
            return self._client

        if not self.api_key:
            return None

        try:
            from openai import OpenAI
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
            )
            return self._client
        except Exception as e:
            logger.error(f"Failed to initialize LLM client: {e}")
            return None

    def is_available(self) -> bool:
        """Check if LLM is configured and available."""
        return bool(self.api_key)

    # === Q&A Generation ===

    def generate_answer(self, question: str, retrieved_chunks: List[Dict]) -> Dict:
        """
        Generate an answer to a question using retrieved context chunks.
        Returns: {"answer": str, "has_llm": bool}
        """
        if not self.is_available():
            return self._fallback_answer(question, retrieved_chunks)

        client = self._get_client()
        if client is None:
            return self._fallback_answer(question, retrieved_chunks)

        # Build context with citation markers
        context_parts = []
        for i, chunk in enumerate(retrieved_chunks):
            page_ref = f" (Page {chunk['page']})" if chunk.get("page") else ""
            section_ref = f" [Section {chunk['section']}]" if chunk.get("section") else ""
            context_parts.append(
                f"[Source {i + 1}]{page_ref}{section_ref}\n{chunk['text']}"
            )

        context = "\n\n---\n\n".join(context_parts)

        system_prompt = self._get_qa_system_prompt()
        user_prompt = self._get_qa_user_prompt(question, context)

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            answer = response.choices[0].message.content.strip()
            return {"answer": answer, "has_llm": True}

        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return self._fallback_answer(question, retrieved_chunks)

    def _get_qa_system_prompt(self) -> str:
        return (
            "You are an expert document analyst for an AI Document Intelligence Platform. "
            "Your task is to answer questions based ONLY on the provided document context.\n\n"
            "Rules:\n"
            "1. Answer the question using ONLY information from the provided sources.\n"
            "2. If the answer spans multiple sources, synthesize them into a coherent answer.\n"
            "3. ALWAYS cite your sources using the format: [Source N] or (Page X).\n"
            "4. If referring to a specific section, mention it: 'According to Section X...'\n"
            "5. If the provided context does not contain enough information to answer, "
            "say: 'The provided document context does not contain sufficient information to answer this question.'\n"
            "6. Be precise, factual, and professional. Quote relevant text when appropriate.\n"
            "7. Write in the same language as the question."
        )

    def _get_qa_user_prompt(self, question: str, context: str) -> str:
        return (
            f"Document Context:\n{context}\n\n"
            f"---\n\n"
            f"Question: {question}\n\n"
            f"Please answer the question based on the document context above. "
            f"Include citations to the sources you used."
        )

    @staticmethod
    def _is_chinese(text: str) -> bool:
        """Detect if text contains CJK characters."""
        import re
        return bool(re.search(r"[\u4e00-\u9fff]", text))

    def _fallback_answer(self, question: str, retrieved_chunks: List[Dict]) -> Dict:
        """
        Fallback when no LLM is available - return the most relevant chunks
        with a template answer. Uses Chinese wording when the question is Chinese.
        """
        is_cn = self._is_chinese(question)

        if not retrieved_chunks:
            msg = "未找到相关内容。" if is_cn else "No relevant content found for this question."
            return {"answer": msg, "has_llm": False}

        if is_cn:
            parts = ["已为您检索到以下最相关段落（当前为无 LLM 的检索模式，配置 LLM_API_KEY 后可生成 AI 总结回答）：\n"]
            for i, chunk in enumerate(retrieved_chunks):
                page_ref = f"（第 {chunk['page']} 页）" if chunk.get("page") else ""
                section_ref = f"【{chunk['section']}】" if chunk.get("section") else ""
                parts.append(f"---\n[来源 {i + 1}]{page_ref}{section_ref}\n{chunk['text']}\n")
            parts.append("\n---\n提示：在 .env 中配置 LLM_API_KEY 即可启用 AI 智能问答与引用。")
        else:
            parts = ["Here are the most relevant passages found for your question:\n"]
            for i, chunk in enumerate(retrieved_chunks):
                page_ref = f" (Page {chunk['page']})" if chunk.get("page") else ""
                section_ref = f" [Section {chunk['section']}]" if chunk.get("section") else ""
                parts.append(f"---\n[Source {i + 1}]{page_ref}{section_ref}\n{chunk['text']}\n")
            parts.append("\n---\n(Note: Configure an LLM API key for AI-generated answers with citations.)")

        answer = "\n".join(parts)
        return {"answer": answer, "has_llm": False}

    # === Summarization ===

    def generate_summary(self, doc_name: str, chunks: List[Dict]) -> Dict:
        """
        Generate a document summary.
        Returns: {"summary": str, "key_points": List[str], "has_llm": bool}
        """
        if not self.is_available():
            return self._fallback_summary(doc_name, chunks)

        client = self._get_client()
        if client is None:
            return self._fallback_summary(doc_name, chunks)

        # Combine chunks into a single text (truncated if too long)
        full_text = "\n\n".join([c["text"] for c in chunks[:20]])  # Limit to first 20 chunks
        if len(full_text) > 8000:
            full_text = full_text[:8000] + "...[truncated]"

        system_prompt = (
            "You are an expert document summarizer. Provide a concise summary of the document "
            "and extract 3-5 key points. Respond in JSON format with 'summary' and 'key_points' fields."
        )
        user_prompt = (
            f"Document: {doc_name}\n\n"
            f"Content:\n{full_text}\n\n"
            f"Provide a summary (200-300 words) and 3-5 key points.\n"
            f"Respond as JSON: {{\"summary\": \"...\", \"key_points\": [\"...\"]}}"
        )

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
                max_tokens=1000,
            )
            content = response.choices[0].message.content.strip()

            # Try to parse JSON
            import json
            try:
                result = json.loads(content)
                return {
                    "summary": result.get("summary", content),
                    "key_points": result.get("key_points", []),
                    "has_llm": True,
                }
            except json.JSONDecodeError:
                return {"summary": content, "key_points": [], "has_llm": True}

        except Exception as e:
            logger.error(f"LLM summary failed: {e}")
            return self._fallback_summary(doc_name, chunks)

    def _fallback_summary(self, doc_name: str, chunks: List[Dict]) -> Dict:
        """Simple extractive summary - first sentences of first chunks."""
        if not chunks:
            return {"summary": "No content available for summary.", "key_points": [], "has_llm": False}

        # Take first 2 sentences from each of the first 5 chunks
        import re
        sentences = []
        for chunk in chunks[:5]:
            chunk_sentences = re.split(r"(?<=[.!?])\s+", chunk["text"])
            sentences.extend(chunk_sentences[:2])

        summary = " ".join(sentences[:10])
        if len(summary) > 500:
            summary = summary[:500] + "..."

        return {
            "summary": summary,
            "key_points": [],
            "has_llm": False,
        }

    # === Information Extraction ===

    def extract_fields(self, doc_name: str, chunks: List[Dict],
                       fields: List[str]) -> Dict:
        """
        Extract specific fields from a document.
        Returns: {"extracted_fields": Dict[str, str], "has_llm": bool}
        """
        if not self.is_available():
            return {"extracted_fields": {}, "has_llm": False}

        client = self._get_client()
        if client is None:
            return {"extracted_fields": {}, "has_llm": False}

        # Retrieve relevant chunks
        full_text = "\n\n".join([c["text"] for c in chunks[:15]])
        if len(full_text) > 6000:
            full_text = full_text[:6000]

        fields_str = ", ".join(fields)
        system_prompt = (
            "You are an expert information extraction system. Extract the requested fields "
            "from the document. Respond in JSON format."
        )
        user_prompt = (
            f"Document: {doc_name}\n"
            f"Fields to extract: {fields_str}\n\n"
            f"Content:\n{full_text}\n\n"
            f"Extract each field. If a field is not found, use 'Not found'.\n"
            f"Respond as JSON: {{\"field_name\": \"value\", ...}}"
        )

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=1000,
            )
            content = response.choices[0].message.content.strip()

            import json
            try:
                result = json.loads(content)
                return {"extracted_fields": result, "has_llm": True}
            except json.JSONDecodeError:
                return {"extracted_fields": {f: "Parse error" for f in fields}, "has_llm": True}

        except Exception as e:
            logger.error(f"LLM extraction failed: {e}")
            return {"extracted_fields": {}, "has_llm": False}
