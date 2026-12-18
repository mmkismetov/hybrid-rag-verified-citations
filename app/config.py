from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_url: str = "http://localhost:11434"
    qdrant_url: str = "http://localhost:6333"
    sqlite_path: str = "data/rag.db"
    embed_model: str = "nomic-embed-text"
    llm_model: str = "llama3.2:3b"
    collection_name: str = "rag_chunks"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
