from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Insurance AI Assistant - Hybrid RAG"
    app_env: str = "development"
    log_level: str = "INFO"

    database_url: str = "postgresql+psycopg://insurance_user:insurance_pass@localhost:5432/insurance_rag"

    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dim: int = 384

    anthropic_base_url: str = "https://api.anthropic.com/v1"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-haiku-4-5"
    anthropic_version: str = "2023-06-01"
    llm_timeout_seconds: float = 60.0

    max_cosine_distance: float = 0.65
    top_k_chunks: int = 4


settings = Settings()
