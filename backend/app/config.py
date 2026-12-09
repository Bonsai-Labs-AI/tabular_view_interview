from typing import Optional

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str = ""
    database_url: str = "sqlite+aiosqlite:///./arbitrator.db"
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    rag_index_dir: str = "/data/rag_index"
    # LLM used by column proposal and every cell-worker agent call.
    agent_model: str = "gpt-6.1-terra"

    # LLM gateway (app.llm).
    openai_base_url: Optional[str] = None
    llm_timeout: float = 120.0
    llm_max_retries: int = 5
    llm_tpm_limit: int = 2_000_000

    # Cell execution (app.cells).
    lease_seconds: float = 60.0
    reaper_interval: float = 10.0
    max_attempts: int = 3
    pending_requeue_seconds: float = 600.0
    broker_visibility_timeout: int = 3600
    broker_socket_timeout: float = 5.0
    # Thread slots per worker process; docker-compose passes it to --concurrency.
    worker_slots: int = 4

    # Ignore unknown keys so stale entries in an existing .env (e.g. the
    # retired TAVILY_API_KEY) don't fail startup.
    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
