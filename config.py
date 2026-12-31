import os
from pathlib import Path
from dotenv import load_dotenv


# --------------------------------
# 1. Project paths
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

EVALUATION_DIR = BASE_DIR / "evaluation"
RESULTS_DIR = BASE_DIR / "results"


# --------------------------------
# 2. Load environment variables
# --------------------------------

ENV_PATH = BASE_DIR / ".env"

if not ENV_PATH.exists():
    ENV_PATH = BASE_DIR.parent / ".env"

load_dotenv(ENV_PATH)

GEMINI_API_KEY = os.getenv("gemini_API_key")


# --------------------------------
# 3. Model configuration
# --------------------------------

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

GENERATION_MODEL = "gemini-3.5-flash-lite"

CHUNK_SIZE = 300

CHUNK_OVERLAP = 50

TOP_K = 5