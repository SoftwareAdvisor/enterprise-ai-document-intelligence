"""
AI Document Intelligence Platform - Configuration
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# === Paths ===
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma"
METADATA_FILE = DATA_DIR / "metadata.json"

# Ensure directories exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# === LLM Configuration ===
# Supports any OpenAI-compatible API: OpenAI, Azure, Ollama, vLLM, etc.
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2000"))

# === Embedding Configuration ===
# Default: all-MiniLM-L6-v2 (384 dims, fast, good quality)
# Alternatives: all-mpnet-base-v2 (768 dims, better quality), BAAI/bge-large-en-v1.5
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# === RAG Configuration ===
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "5"))
RETRIEVAL_SCORE_THRESHOLD = float(os.getenv("RETRIEVAL_SCORE_THRESHOLD", "0.01"))

# === OCR Configuration ===
# Requires Tesseract OCR installed: https://github.com/UB-Mannheim/tesseract/wiki
OCR_ENABLED = os.getenv("OCR_ENABLED", "true").lower() == "true"
OCR_LANGUAGE = os.getenv("OCR_LANGUAGE", "eng")
# Path to tesseract executable (set if not in PATH)
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "")

# === Server Configuration ===
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))

# === App Info ===
APP_NAME = "AI Document Intelligence Platform"
APP_VERSION = "1.0.0"


class Settings:
    """Singleton-like settings container for easy import."""
    # Paths
    BASE_DIR = BASE_DIR
    DATA_DIR = DATA_DIR
    UPLOAD_DIR = UPLOAD_DIR
    CHROMA_DIR = CHROMA_DIR
    METADATA_FILE = METADATA_FILE

    # LLM
    LLM_API_KEY = LLM_API_KEY
    LLM_BASE_URL = LLM_BASE_URL
    LLM_MODEL = LLM_MODEL
    LLM_TEMPERATURE = LLM_TEMPERATURE
    LLM_MAX_TOKENS = LLM_MAX_TOKENS

    # Embedding
    EMBEDDING_MODEL = EMBEDDING_MODEL

    # RAG
    CHUNK_SIZE = CHUNK_SIZE
    CHUNK_OVERLAP = CHUNK_OVERLAP
    RETRIEVAL_TOP_K = RETRIEVAL_TOP_K
    RETRIEVAL_SCORE_THRESHOLD = RETRIEVAL_SCORE_THRESHOLD

    # OCR
    OCR_ENABLED = OCR_ENABLED
    OCR_LANGUAGE = OCR_LANGUAGE
    TESSERACT_CMD = TESSERACT_CMD

    # Server
    HOST = HOST
    PORT = PORT

    # App
    APP_NAME = APP_NAME
    APP_VERSION = APP_VERSION


settings = Settings()
