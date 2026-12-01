"""Settings for the whole app. API keys come from the .env file, never from the code."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

# chunking
CHUNK_SIZE = 1000       # characters per chunk
CHUNK_OVERLAP = 200
MAX_PAGES = 300
MAX_FILE_MB = 50
MIN_TEXT_CHARS = 100    # less text than this and we assume the pdf is a scan

# retrieval
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5               # how many chunks go to the AI per question
HISTORY_TURNS = 3       # how many earlier Q&A pairs the AI gets to see

DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
# tried in order when the main Gemini model is overloaded (503) or unavailable
DEFAULT_GEMINI_FALLBACKS = "gemini-2.5-flash,gemini-2.5-flash-lite"
GEMINI_RETRIES = 3          # extra tries per model on a temporary error
GEMINI_BACKOFF_SECONDS = 2  # wait 2s, 4s, 8s ... between tries
PLACEHOLDER_KEYS = {"", "paste_your_gemini_key_here", "paste_your_groq_key_here", "your_key_here"}


@dataclass(frozen=True)
class Settings:
    provider: str
    gemini_api_key: str
    groq_api_key: str
    gemini_model: str
    groq_model: str
    enable_ocr: bool
    embedding_backend: str
    min_relevance: float
    gemini_fallback_models: tuple = ()

    @property
    def active_model(self):
        return self.gemini_model if self.provider == "gemini" else self.groq_model

    @property
    def active_key(self):
        return self.gemini_api_key if self.provider == "gemini" else self.groq_api_key


def _read_float(name, default):
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def get_settings():
    # read the environment every time, so edits to .env (and tests) take effect
    return Settings(
        provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip(),
        groq_model=os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip(),
        enable_ocr=os.getenv("ENABLE_OCR", "false").strip().lower() in {"1", "true", "yes"},
        embedding_backend=os.getenv("EMBEDDING_BACKEND", "transformer").strip().lower(),
        min_relevance=_read_float("MIN_RELEVANCE", 0.10),
        gemini_fallback_models=tuple(
            m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", DEFAULT_GEMINI_FALLBACKS).split(",") if m.strip()
        ),
    )
