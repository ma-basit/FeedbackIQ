from pathlib import Path
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
DB = DATA / "feedback.duckdb"
RAW = DATA / "raw"
DATASET = "dmytrobuhai/play_market_2025_1m_reviews_500_titles"
REVISION = "8b1de18dfe29fe6d678646adb9f0beba1e1ff585"
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}"
SOURCE_URL = f"https://huggingface.co/datasets/{DATASET}"
APP_IDS = (17, 55, 56, 140, 215)
START_DATE = "2024-01-01"
END_DATE = "2025-04-22"
DEFAULT_MODEL = "openai/gpt-oss-20b"

def llm_config():
    load_dotenv(ROOT / ".env", override=False)
    return os.getenv("GROQ_API_KEY", "").strip(), os.getenv("GROQ_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
