"""
Single source of truth for config. Everything comes from environment
variables (with sane local defaults) so the same code runs unmodified in
docker-compose, CI, or a real deployment - just swap the .env.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Auth ---
    api_key: str = "dev-local-api-key"  # override in .env / real deployments

    # --- LLM ---
    anthropic_api_key: str = ""
    llm_model: str = "claude-sonnet-4-6"

    # --- Vector store ---
    chroma_persist_dir: str = "data/chroma_db"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    retrieval_k: int = 4

    # --- Postgres ---
    database_url: str = "postgresql://lexassist:lexassist@localhost:5432/lexassist"

    # --- Redis ---
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 3600

    # --- Confidence threshold for self-check node ---
    low_confidence_threshold: float = 0.55


settings = Settings()
