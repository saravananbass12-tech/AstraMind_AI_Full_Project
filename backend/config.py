import os
from pathlib import Path

from dotenv import load_dotenv


# ==========================================
# PROJECT DIRECTORY
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent


# ==========================================
# ENVIRONMENT CONFIGURATION
# ==========================================

ENV_PATH = BASE_DIR / ".env"

load_dotenv(ENV_PATH)


# ==========================================
# GOOGLE GEMINI CONFIGURATION
# ==========================================

GEMINI_API_KEY = os.getenv(
    "GEMINI_API_KEY",
    ""
)

# ✅ 404 எரரைத் தவிர்க்க, புதிய மாடலைப் பயன்படுத்தவும்
GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash"
)

GEMINI_EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL",
    "gemini-embedding-001"
)


# ==========================================
# DOCUMENT PROCESSING CONFIGURATION
# ==========================================

CHUNK_SIZE = int(
    os.getenv("CHUNK_SIZE", "1000")
)

CHUNK_OVERLAP = int(
    os.getenv("CHUNK_OVERLAP", "150")
)


# ==========================================
# VECTOR DATABASE
# ==========================================

VECTOR_PATH = (
    BASE_DIR
    / "database"
    / "local_vector_db"
    / "vectors.json"
)


# ==========================================
# CHAT HISTORY
# ==========================================

HISTORY_DIR = (
    BASE_DIR
    / "database"
    / "chat_history"
)


# ==========================================
# CREATE REQUIRED DIRECTORIES
# ==========================================

VECTOR_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

HISTORY_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# CONFIGURATION VALIDATION
# ==========================================

if CHUNK_SIZE <= 0:
    raise ValueError("CHUNK_SIZE must be greater than zero.")

if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError(
        "CHUNK_OVERLAP must be non-negative "
        "and smaller than CHUNK_SIZE."
    )
