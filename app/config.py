from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"

    raw_pdfs_dir: Path = Path("data/raw_pdfs")
    eval_set_path: Path = Path("data/eval_set.json")

    chunk_size: int = 600
    chunk_overlap: int = 100
    top_k: int = 5
    confidence_threshold: float = 0.45
    qdrant_path: Path = Path("./qdrant_db")
    qdrant_collection: str = "clauseguard_rbi_chunks"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()