from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    openai_api_key: str = ""
    tavily_api_key: str = ""

    raw_pdfs_dir: Path = Path("data/raw_pdfs")
    eval_set_path: Path = Path("data/eval_set.json")

    chunk_size: int = 600
    chunk_overlap: int = 100
    top_k: int = 5
    confidence_threshold: float = 0.55

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()